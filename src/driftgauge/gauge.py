"""Drive OnTrack over one mapped run and collect verdicts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ontrack import Config, OnTrack, Reference

from .mapping import MappedStep

INTERVENTION_VERDICTS = {"LOOP", "STALLED", "OFF_TRACK", "CAUSAL_INVERSION", "BLOCK"}


@dataclass
class GaugeResult:
    steps: list[MappedStep]
    verdicts: list[dict]          # one OnTrack diagnostic dict per step
    final: dict                   # finalize() output

    @property
    def verdict_names(self) -> list[str]:
        return [v["verdict"] for v in self.verdicts]

    @property
    def interventions(self) -> list[tuple[int, str]]:
        return [
            (i, v) for i, v in enumerate(self.verdict_names) if v in INTERVENTION_VERDICTS
        ]


def run_gauge(
    steps: Sequence[MappedStep],
    references: Sequence[Reference] = (),
    cfg: Optional[Config] = None,
) -> GaugeResult:
    """Stream one run's mapped steps through a fresh OnTrack instance.

    One OnTrack instance per agent run; all trajectory state lives on it.
    With no references this is bare-stream mode: only L1 signals (loops,
    stalls) can fire, and only if args/effect embeddings are present.
    """
    tracker = OnTrack(list(references), cfg or Config())
    verdicts = [tracker.append_event(step.event) for step in steps]
    return GaugeResult(steps=list(steps), verdicts=verdicts, final=tracker.finalize())
