# drift-gauge

Real-time drift detection for AI agents, built from OpenTelemetry GenAI spans
and execution graphs.

drift-gauge reads the OTel spans an agent already emits, turns each step into
an event, and streams those events into
[OnTrack](https://huggingface.co/cribl-ai/ONTRACK) (Cribl AI Research Lab,
arXiv:2610.12375), which compares the agent's live execution graph against
known-good runs using optimal transport and returns a verdict per step.

Status: milestone 1. A scripted Pydantic AI agent, instrumented with OTel,
mapped to OnTrack events in bare-stream mode: the good run stays `OK`, the
forced loop gets flagged `LOOP`.

## Quick start

```bash
uv sync --extra examples
uv run python examples/milestone1_scripted_agent.py both
```

Zero API cost: the agent's model is a scripted `FunctionModel`. The run dumps
its spans to `tests/data/*.json`, which the test suite replays:

```bash
uv run pytest
uv run python third_party/ontrack/test_ontrack.py   # vendored OnTrack suite
```

## Layout

- `src/driftgauge/` - span-to-event mapping, encoders, gauge driver
- `third_party/ontrack/` - vendored OnTrack (Apache 2.0, see its NOTICE)
- `examples/milestone1_scripted_agent.py` - end-to-end demo

## License

Apache 2.0. Vendored OnTrack is Apache 2.0, Cribl AI Research Lab.
