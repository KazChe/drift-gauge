"""Text encoders producing the embeddings OnTrack consumes.

OnTrack is encoder-agnostic (it takes NumPy arrays), but its thresholds are
calibrated to the encoder's geometry, and references and live events must use
the same encoder. Every encoder therefore carries a stable `name` that gets
stored alongside reference sets.

Two encoders are provided:

- HashingEncoder: deterministic character n-gram feature hashing. Zero
  dependencies, zero downloads, instant. Identical texts map to identical
  vectors and unrelated texts map to near-orthogonal ones, which is all that
  exact-repeat loop and stall detection need. It has no semantic notion of
  similarity, so paraphrase-level matching (and anything involving references)
  should use a sentence encoder instead.
- MiniLMEncoder: sentence-transformers all-MiniLM-L6-v2, the encoder the
  OnTrack paper used. Requires the `minilm` extra (pulls torch).
"""

from __future__ import annotations

import hashlib
from typing import Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Encoder(Protocol):
    """Maps text to a fixed-dimension vector. Must be deterministic."""

    name: str

    def encode(self, text: str) -> np.ndarray: ...


class HashingEncoder:
    """Signed feature hashing over character n-grams, L2-normalized.

    Deterministic across processes (uses blake2b, not Python's randomized
    hash). Results are cached per instance.
    """

    name = "hashing-char-ngram-v1"

    def __init__(self, dim: int = 256, ngram_range: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.ngram_range = ngram_range
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, text: str) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = np.zeros(self.dim)
        s = f"  {text.lower()}  "
        lo, hi = self.ngram_range
        for n in range(lo, hi + 1):
            for i in range(len(s) - n + 1):
                digest = hashlib.blake2b(s[i : i + n].encode(), digest_size=5).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        self._cache[text] = vec
        return vec


class MiniLMEncoder:
    """all-MiniLM-L6-v2 via sentence-transformers (the paper's encoder)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "MiniLMEncoder needs sentence-transformers; "
                "install with: uv sync --extra minilm"
            ) from exc
        self.name = model_name
        self._model = SentenceTransformer(model_name)
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, text: str) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self._model.encode([text], normalize_embeddings=True)[0]
        vec = np.asarray(vec, dtype=np.float64)
        self._cache[text] = vec
        return vec


def encode_optional(encoder: Encoder, text: Optional[str]) -> Optional[np.ndarray]:
    """Encode text, passing None through (OnTrack treats None as 'unknown')."""
    return None if text is None else encoder.encode(text)
