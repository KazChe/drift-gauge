import warnings

import pytest

from driftgauge import HashingEncoder, SpanMapper, group_by_trace, map_run
from driftgauge.mapping import RESULT_ARTIFACT_PREFIX


@pytest.fixture
def encoder():
    return HashingEncoder()


def test_good_run_maps_five_steps(good_run_spans, encoder):
    steps = map_run(good_run_spans, encoder)
    # model, tool(search), model, tool(calc), model; invoke_agent is dropped
    assert len(steps) == 5
    assert [s.event.tool for s in steps] == [None, "search", None, "calc", None]


def test_steps_are_in_completion_order(good_run_spans, encoder):
    steps = map_run(good_run_spans, encoder)
    ends = [s.span["end_time_unix_nano"] for s in steps]
    assert ends == sorted(ends)


def test_produces_consumes_chain(good_run_spans, encoder):
    steps = map_run(good_run_spans, encoder)
    model1, tool1, model2, tool2, model3 = [s.event for s in steps]

    # the model span that requests a tool call produces that call ID
    assert len(model1.produces) == 1
    call1 = next(iter(model1.produces))
    # the tool span consumes the call ID and produces its result artifact
    assert tool1.consumes == {call1}
    assert tool1.produces == {RESULT_ARTIFACT_PREFIX + call1}
    # the next model span consumes exactly the new tool response
    assert model2.consumes == {RESULT_ARTIFACT_PREFIX + call1}

    call2 = next(iter(model2.produces))
    assert tool2.consumes == {call2}
    assert model3.consumes == {RESULT_ARTIFACT_PREFIX + call2}
    # the final answer produces nothing
    assert model3.produces == set()


def test_tool_spans_carry_content_embeddings(good_run_spans, encoder):
    steps = map_run(good_run_spans, encoder)
    for step in steps:
        if step.event.tool is not None:
            # args_emb enables loop detection, effect_emb enables stall detection
            assert step.event.args_emb is not None
            assert step.event.effect_emb is not None


def test_non_step_spans_are_dropped(good_run_spans, encoder):
    mapper = SpanMapper(encoder)
    wrapper = next(
        s for s in good_run_spans
        if s["attributes"].get("gen_ai.operation.name") == "invoke_agent"
    )
    assert mapper.map_span(wrapper) is None


def test_group_by_trace(good_run_spans, loop_run_spans):
    runs = group_by_trace(list(good_run_spans) + list(loop_run_spans))
    assert len(runs) == 2
    assert sorted(len(v) for v in runs.values()) == sorted(
        [len(good_run_spans), len(loop_run_spans)]
    )


def test_warns_once_without_content(encoder):
    bare = {
        "name": "execute_tool search",
        "span_id": "0" * 16,
        "trace_id": "0" * 32,
        "end_time_unix_nano": 1,
        "status_code": "UNSET",
        "attributes": {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "search",
        },
    }
    mapper = SpanMapper(encoder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mapper.map_span(bare)
        mapper.map_span({**bare, "span_id": "1" * 16})
    content_warnings = [w for w in caught if "content" in str(w.message)]
    assert len(content_warnings) == 1
