"""Map OpenTelemetry GenAI spans to OnTrack Events.

Attribute names below were verified against spans actually exported by
pydantic-ai 2.84.0 (InstrumentationSettings version 5, include_content=True);
see tests/data/*.json for captured examples. Other frameworks and semconv
versions may differ, so re-verify before pointing this at a new source.

The causal graph is built from tool-call IDs via produces/consumes, which is
where the OTAP paper says the method performs best:

- a model span that requests tool calls produces those call IDs
- the tool-execution span consumes its call ID and produces "result:<id>"
- the next model span consumes "result:<id>" for each tool response newly
  present in its input

That yields the exact chain model -> tool -> model -> ... without relying on
Event.parents indices.

Spans must be mapped in completion order (span end time): OnTrack resolves
produces/consumes against events already appended.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from ontrack import Event

from .encoder import Encoder, encode_optional

# Verified attribute names (pydantic-ai 2.84.0, instrumentation version 5)
ATTR_OPERATION = "gen_ai.operation.name"
ATTR_INPUT_MESSAGES = "gen_ai.input.messages"
ATTR_OUTPUT_MESSAGES = "gen_ai.output.messages"
ATTR_TOOL_NAME = "gen_ai.tool.name"
ATTR_TOOL_CALL_ID = "gen_ai.tool.call.id"
ATTR_TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"
ATTR_TOOL_RESULT = "gen_ai.tool.call.result"

MODEL_OPERATIONS = {"chat", "text_completion", "generate_content"}
TOOL_OPERATION = "execute_tool"

RESULT_ARTIFACT_PREFIX = "result:"


def readable_span_to_dict(span: Any) -> dict:
    """Serialize an OTel SDK ReadableSpan to the plain-dict form this module
    maps from (and that dumps cleanly to JSON for replay)."""
    ctx = span.context
    return {
        "name": span.name,
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
        "parent_span_id": format(span.parent.span_id, "016x") if span.parent else None,
        "start_time_unix_nano": span.start_time,
        "end_time_unix_nano": span.end_time,
        "status_code": span.status.status_code.name,
        "attributes": dict(span.attributes or {}),
    }


@dataclass
class MappedStep:
    """An OnTrack Event plus the human-readable label it came from."""

    label: str
    event: Event
    span: dict


class SpanMapper:
    """Maps one agent run's GenAI spans to OnTrack Events.

    One instance per run, mirroring the one-OnTrack-instance-per-run rule:
    it tracks which tool responses earlier model spans already consumed.
    Not thread-safe.
    """

    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        self._consumed_response_ids: set[str] = set()
        self._warned_no_content = False

    def map_span(self, span: dict) -> Optional[MappedStep]:
        """Map one span dict; returns None for spans that are not agent steps
        (e.g. the invoke_agent wrapper span)."""
        attrs = span.get("attributes", {})
        op = attrs.get(ATTR_OPERATION)
        if op == TOOL_OPERATION:
            return self._map_tool_span(span, attrs)
        if op in MODEL_OPERATIONS:
            return self._map_model_span(span, attrs)
        return None

    # ------------------------------------------------------------- tool spans

    def _map_tool_span(self, span: dict, attrs: dict) -> MappedStep:
        tool = attrs.get(ATTR_TOOL_NAME) or span["name"]
        call_id = attrs.get(ATTR_TOOL_CALL_ID)
        args = attrs.get(ATTR_TOOL_ARGUMENTS)
        result = attrs.get(ATTR_TOOL_RESULT)
        if args is None and result is None:
            self._warn_no_content()
        event = Event(
            step_id=span["span_id"],
            tool=tool,
            action_emb=self.encoder.encode(f"{tool}({args or ''})"),
            args_emb=encode_optional(self.encoder, args),
            effect_emb=encode_optional(self.encoder, result),
            consumes={call_id} if call_id else set(),
            produces={RESULT_ARTIFACT_PREFIX + call_id} if call_id else set(),
            is_error=span.get("status_code") == "ERROR",
        )
        return MappedStep(label=f"tool  {tool}", event=event, span=span)

    # ------------------------------------------------------------ model spans

    def _map_model_span(self, span: dict, attrs: dict) -> MappedStep:
        out_parts = _assistant_parts(attrs.get(ATTR_OUTPUT_MESSAGES))
        if not out_parts:
            self._warn_no_content()

        texts = [p.get("content", "") for p in out_parts if p.get("type") == "text"]
        tool_calls = [p for p in out_parts if p.get("type") == "tool_call"]

        # Call IDs are per-invocation noise; embed names and arguments only.
        call_renderings = [
            f"{p.get('name')}({json.dumps(p.get('arguments'), sort_keys=True, default=str)})"
            for p in tool_calls
        ]
        action_text = "\n".join(texts + call_renderings) or span["name"]
        args_text = "\n".join(call_renderings) if call_renderings else None

        produces = {p["id"] for p in tool_calls if p.get("id")}
        consumes = self._new_response_artifacts(attrs.get(ATTR_INPUT_MESSAGES))

        event = Event(
            step_id=span["span_id"],
            tool=None,  # internal reasoning per OnTrack convention
            action_emb=self.encoder.encode(action_text),
            args_emb=encode_optional(self.encoder, args_text),
            effect_emb=None,
            produces=produces,
            consumes=consumes,
            is_error=span.get("status_code") == "ERROR",
        )
        label = "model " + (
            ", ".join(f"-> {p.get('name')}" for p in tool_calls) if tool_calls else "final answer"
        )
        return MappedStep(label=label, event=event, span=span)

    def _new_response_artifacts(self, raw_input_messages: Optional[str]) -> set[str]:
        """Tool-response call IDs present in this span's input that no earlier
        model span of this run consumed, as result artifacts. Consuming only
        new responses keeps the graph a clean chain instead of linking every
        model span to all prior tools."""
        consumes: set[str] = set()
        for msg in _parse_messages(raw_input_messages):
            for part in msg.get("parts", []):
                if part.get("type") == "tool_call_response" and part.get("id"):
                    if part["id"] not in self._consumed_response_ids:
                        self._consumed_response_ids.add(part["id"])
                        consumes.add(RESULT_ARTIFACT_PREFIX + part["id"])
        return consumes

    def _warn_no_content(self) -> None:
        if self._warned_no_content:
            return
        self._warned_no_content = True
        warnings.warn(
            "GenAI spans carry no content (arguments/results/messages). "
            "Without content capture, OnTrack's loop and stall detection "
            "cannot fire. Enable it, e.g. InstrumentationSettings(include_content=True).",
            stacklevel=3,
        )


def _parse_messages(raw: Optional[str]) -> list[dict]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _assistant_parts(raw_output_messages: Optional[str]) -> list[dict]:
    parts: list[dict] = []
    for msg in _parse_messages(raw_output_messages):
        if msg.get("role") == "assistant":
            parts.extend(msg.get("parts", []))
    return parts


def map_run(spans: Iterable[dict], encoder: Encoder) -> list[MappedStep]:
    """Map one run's spans to Events in completion order.

    Filters out non-step spans. Spans are sorted by end time because OnTrack
    requires append order to match completion order.
    """
    ordered = sorted(spans, key=lambda s: s.get("end_time_unix_nano") or 0)
    mapper = SpanMapper(encoder)
    steps = []
    for span in ordered:
        step = mapper.map_span(span)
        if step is not None:
            steps.append(step)
    return steps


def group_by_trace(spans: Sequence[dict]) -> dict[str, list[dict]]:
    """Group span dicts into runs by trace ID."""
    runs: dict[str, list[dict]] = {}
    for span in spans:
        runs.setdefault(span["trace_id"], []).append(span)
    return runs
