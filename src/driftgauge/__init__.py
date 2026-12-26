"""drift-gauge: real-time drift detection for AI agents, built from
OpenTelemetry GenAI spans and the OnTrack streaming evaluator."""

from .encoder import Encoder, HashingEncoder, MiniLMEncoder
from .gauge import INTERVENTION_VERDICTS, GaugeResult, run_gauge
from .mapping import (
    MappedStep,
    SpanMapper,
    group_by_trace,
    map_run,
    readable_span_to_dict,
)

__all__ = [
    "Encoder",
    "HashingEncoder",
    "MiniLMEncoder",
    "INTERVENTION_VERDICTS",
    "GaugeResult",
    "run_gauge",
    "MappedStep",
    "SpanMapper",
    "group_by_trace",
    "map_run",
    "readable_span_to_dict",
]
