import numpy as np

from driftgauge import HashingEncoder


def test_deterministic_across_instances():
    a = HashingEncoder().encode("search({'query': 'Paris population'})")
    b = HashingEncoder().encode("search({'query': 'Paris population'})")
    assert np.array_equal(a, b)


def test_unit_norm():
    v = HashingEncoder().encode("some nontrivial text")
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-9


def test_identical_texts_are_identical_vectors():
    enc = HashingEncoder()
    assert np.array_equal(enc.encode("no results found."), enc.encode("no results found."))


def test_unrelated_texts_are_dissimilar():
    enc = HashingEncoder()
    u = enc.encode("result for 'Paris population': 2.1 million residents")
    v = enc.encode("no results found.")
    cos = float(np.dot(u, v))
    # Far below OnTrack's loop similarity thresholds (loop_cos=0.90)
    assert cos < 0.5


def test_empty_text_encodes_consistently():
    enc = HashingEncoder()
    assert np.array_equal(enc.encode(""), HashingEncoder().encode(""))
