"""End-to-end replay: captured spans -> Events -> OnTrack verdicts.

This is the milestone 1 success criterion, runnable without pydantic-ai:
the good run raises no intervention verdicts, the forced-loop run raises LOOP.
"""

from ontrack import OnTrack

from driftgauge import HashingEncoder, map_run, run_gauge


def test_good_run_has_no_interventions(good_run_spans):
    gauge = run_gauge(map_run(good_run_spans, HashingEncoder()))
    assert gauge.interventions == []
    assert "LOOP" not in gauge.verdict_names
    assert "STALLED" not in gauge.verdict_names


def test_loop_run_fires_loop(loop_run_spans):
    gauge = run_gauge(map_run(loop_run_spans, HashingEncoder()))
    assert "LOOP" in gauge.verdict_names
    # the second identical tool execution is the earliest corroborated point:
    # model, tool, model, then LOOP on the repeated tool step
    assert gauge.verdict_names.index("LOOP") == 3


def test_causal_graph_is_a_chain(good_run_spans):
    """OnTrack infers parents from produces/consumes; the good run should
    come out as the exact chain model -> tool -> model -> tool -> model."""
    steps = map_run(good_run_spans, HashingEncoder())
    tracker = OnTrack([])
    for step in steps:
        tracker.append_event(step.event)
    assert tracker.parents == [[], [0], [1], [2], [3]]
