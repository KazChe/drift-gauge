"""Milestone 1: watch OnTrack say OK on a good run and LOOP on a bad one.

A tiny Pydantic AI agent with two tools, driven by a scripted FunctionModel
(zero API cost, identical trace every run), instrumented with OpenTelemetry
with content capture on. Spans are captured in memory, dumped to JSON for
replay tests, mapped to OnTrack Events, and streamed through OnTrack in
bare-stream mode (no references), printing the verdict per step.

  - good run: search once, calculate once, answer. Expect no LOOP/STALLED.
  - loop run: the model keeps issuing the same search and the tool keeps
    returning "no results", then gives up. Expect LOOP.

Run:  uv run python examples/milestone1_scripted_agent.py [good|loop|both]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

from driftgauge import HashingEncoder, map_run, readable_span_to_dict, run_gauge

REPO_ROOT = Path(__file__).resolve().parent.parent
DUMP_DIR = REPO_ROOT / "tests" / "data"

QUESTION = "How many people live in Paris, projected 5% growth?"
LOOP_QUERY = "who wrote the Voynich manuscript"
LOOP_SEARCHES = 6


# ---------------------------------------------------------------- scenarios

def good_model(call_counter: list[int]):
    """Scripted model for the good run: search, then calc, then answer."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        call_counter[0] += 1
        if call_counter[0] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="search", args={"query": "Paris population"})]
            )
        if call_counter[0] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="calc", args={"expression": "2.1 * 1.05"})]
            )
        return ModelResponse(parts=[TextPart(content="About 2.2 million people live in Paris.")])

    return respond


def loop_model(call_counter: list[int]):
    """Scripted model for the bad run: same search over and over, then give up."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        call_counter[0] += 1
        if call_counter[0] <= LOOP_SEARCHES:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="search", args={"query": LOOP_QUERY})]
            )
        return ModelResponse(parts=[TextPart(content="I could not find an answer.")])

    return respond


def build_agent(scenario: str) -> Agent:
    def search(query: str) -> str:
        if scenario == "loop":
            return "no results found."
        return f"result for {query!r}: Paris has 2.1 million residents (2023)."

    def calc(expression: str) -> str:
        allowed = set("0123456789.+-*/() ")
        if not set(expression) <= allowed:
            raise ValueError("calc only accepts arithmetic expressions")
        return str(eval(expression))  # restricted to arithmetic characters above

    counter = [0]
    model_fn = good_model(counter) if scenario == "good" else loop_model(counter)
    return Agent(FunctionModel(model_fn), tools=[search, calc])


# ------------------------------------------------------------------ running

def run_scenario(scenario: str, dump_dir: Path) -> bool:
    """Run one scenario end to end; returns True if it met expectations."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # Content capture ON: without arguments and results in the spans,
    # bare-stream OnTrack detects nothing (loop and stall checks need
    # args_emb / effect_emb).
    Agent.instrument_all(
        InstrumentationSettings(tracer_provider=provider, include_content=True)
    )

    agent = build_agent(scenario)
    result = agent.run_sync(QUESTION)

    spans = [readable_span_to_dict(s) for s in exporter.get_finished_spans()]
    dump_dir.mkdir(parents=True, exist_ok=True)
    dump_path = dump_dir / f"{scenario}_run_spans.json"
    dump_path.write_text(json.dumps(spans, indent=2, default=str))

    steps = map_run(spans, HashingEncoder())
    gauge = run_gauge(steps)

    print(f"\n=== {scenario} run ===")
    print(f"agent output: {result.output!r}")
    print(f"spans captured: {len(spans)} (dumped to {dump_path.relative_to(REPO_ROOT)})")
    for i, (step, verdict) in enumerate(zip(gauge.steps, gauge.verdicts)):
        sig = verdict.get("signals", {})
        extra = ""
        if sig.get("dup_of") is not None:
            extra = f"  (repeat of step {sig['dup_of']}, info_gain={sig['info_gain']:.2f})"
        print(f"  step {i:2d}  {step.label:28s} -> {verdict['verdict']:10s}{extra}")
    print(f"finalize: {gauge.final}")

    if scenario == "good":
        ok = not gauge.interventions
        print("expectation: no LOOP/STALLED ->", "PASS" if ok else f"FAIL {gauge.interventions}")
    else:
        ok = "LOOP" in gauge.verdict_names
        print("expectation: LOOP fires       ->", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", default="both", choices=["good", "loop", "both"])
    parser.add_argument("--dump-dir", type=Path, default=DUMP_DIR)
    args = parser.parse_args()

    scenarios = ["good", "loop"] if args.scenario == "both" else [args.scenario]
    results = [run_scenario(s, args.dump_dir) for s in scenarios]
    print("\nALL PASS" if all(results) else "\nFAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
