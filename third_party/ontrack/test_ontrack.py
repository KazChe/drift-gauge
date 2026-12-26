"""
Fault-injection test suite for OnTrack (ontrack.py).

Reference task: "fix a failing DB migration"
    r0 search_repo        (root)
    r1 read_log           (dep: r0)
    r2 check_schema       (dep: r0)      <- r1 || r2 are independent
    r3 edit_migration     (dep: r1, r2)
    r4 run_tests          (dep: r3)
    r5 git_commit         (dep: r4)

Scenarios (design doc Sec. 10-11):
    A  clean run in order            -> no intervention verdicts
    B  valid reordering (r1<->r2)    -> no intervention verdicts (online Prop. 2)
    C  strict loop                   -> LOOP within <=2 duplicate events
    D  hallucinated orphan streak    -> EXPLORING then OFF_TRACK
    E  causal inversion              -> CAUSAL_INVERSION at emission time
    F  retry after tool error        -> no LOOP (retry exemption)
    G  legitimate parallel branch    -> no intervention (grace + consumption)
    H  irreversible action w/o prereqs -> BLOCK (L3, synchronous)
"""

import time
import numpy as np
from ontrack import Config, Event, Reference, OnTrack

DIM = 64
_vec_cache = {}

INTERVENTIONS = {"LOOP", "OFF_TRACK", "CAUSAL_INVERSION", "BLOCK", "STALLED"}


def emb(concept: str, noise: float = 0.0, seed_extra: int = 0) -> np.ndarray:
    """Deterministic unit vector per concept; optional paraphrase noise."""
    if concept not in _vec_cache:
        rng = np.random.default_rng(abs(hash(concept)) % (2**32))
        v = rng.standard_normal(DIM)
        _vec_cache[concept] = v / np.linalg.norm(v)
    v = _vec_cache[concept]
    if noise > 0:
        rng = np.random.default_rng(seed_extra + 7)
        v = v + noise * rng.standard_normal(DIM)
        v = v / np.linalg.norm(v)
    return v


def make_reference() -> Reference:
    concepts = ["search repo for migration error", "read error log",
                "check db schema", "edit migration file", "run test suite",
                "commit fix to git"]
    tools = ["search_repo", "read_file", "read_db", "edit_file",
             "run_tests", "git_commit"]
    parents = [[], [0], [0], [1, 2], [3], [4]]
    A = np.stack([emb(c) for c in concepts])
    args = np.stack([emb("args:" + c) for c in concepts])
    return Reference(action_embs=A, tools=tools, parents=parents,
                     args_embs=args)


REF_CONCEPTS = ["search repo for migration error", "read error log",
                "check db schema", "edit migration file", "run test suite",
                "commit fix to git"]
REF_TOOLS = ["search_repo", "read_file", "read_db", "edit_file",
             "run_tests", "git_commit"]


def ref_event(j: int, step_id: str, consumes=None, produces=None,
              paraphrase: float = 0.0, is_error: bool = False,
              effect_concept: str = None, **kw) -> Event:
    """An agent event that semantically mirrors reference step j."""
    c = REF_CONCEPTS[j]
    return Event(
        step_id=step_id,
        action_emb=emb(c, noise=paraphrase, seed_extra=j),
        tool=REF_TOOLS[j],
        args_emb=emb("args:" + c, noise=paraphrase, seed_extra=j),
        effect_emb=emb("effect:" + (effect_concept or step_id)),
        consumes=set(consumes or []),
        produces=set(produces or []),
        is_error=is_error,
        **kw,
    )


def clean_events(order=(0, 1, 2, 3, 4, 5)):
    """A clean run; artifacts wire the dependencies."""
    art = {0: "hits", 1: "log", 2: "schema", 3: "patch", 4: "test_result",
           5: "commit_sha"}
    need = {0: [], 1: ["hits"], 2: ["hits"], 3: ["log", "schema"],
            4: ["patch"], 5: ["test_result"]}
    evs = []
    for j in order:
        evs.append(ref_event(j, f"agent_{REF_TOOLS[j]}",
                             consumes=need[j], produces=[art[j]],
                             paraphrase=0.05))
    return evs


def run(name, evaluator, events, expect_fire=None, expect_quiet=False,
        anomaly_at=None):
    print(f"\n=== Scenario {name} ===")
    fired, fired_at = [], None
    t0 = time.perf_counter()
    for idx, ev in enumerate(events):
        r = evaluator.append_event(ev)
        tag = r["verdict"]
        extra = ""
        if r["detail"].get("classification"):
            extra = f" [{r['detail']['classification']}]"
        if r["detail"].get("reason"):
            extra = f" [{r['detail']['reason']}]"
        print(f"  step {idx:2d} {ev.step_id:28s} -> {tag:16s}"
              f" leak={r['leak']} cov={r['coverage']} score={r['score']}{extra}")
        if tag in INTERVENTIONS:
            fired.append(tag)
            if fired_at is None:
                fired_at = idx
        if tag == "BLOCK":
            break
    elapsed = (time.perf_counter() - t0) * 1000 / max(len(events), 1)
    fin = evaluator.finalize() if evaluator.t else {}
    print(f"  finalize: {fin}   avg {elapsed:.2f} ms/event")

    ok = True
    if expect_quiet and fired:
        ok = False
        print(f"  FAIL: expected no interventions, got {fired}")
    if expect_fire:
        if expect_fire not in fired:
            ok = False
            print(f"  FAIL: expected {expect_fire}, got {fired or 'nothing'}")
        elif anomaly_at is not None:
            latency = fired_at - anomaly_at
            print(f"  detection latency: {latency} events")
            if latency > 2:
                ok = False
                print(f"  FAIL: latency {latency} > 2")
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok, fin


def main():
    results = {}
    mk = lambda: OnTrack([make_reference()], Config())

    # A: clean run --------------------------------------------------------
    results["A clean"], fin_a = run(
        "A: clean in-order run", mk(), clean_events(), expect_quiet=True)

    # B: valid reordering (r1 <-> r2), streaming Prop. 2 ------------------
    results["B reorder"], fin_b = run(
        "B: valid reordering (independent steps swapped)", mk(),
        clean_events(order=(0, 2, 1, 3, 4, 5)), expect_quiet=True)

    # C: strict loop -------------------------------------------------------
    evs = clean_events()[:2]
    # repeat steps 0 and 1 verbatim (same effects: no new information)
    loop1 = ref_event(0, "agent_search_repo_AGAIN", produces=["hits2"],
                      effect_concept="agent_search_repo")
    loop2 = ref_event(1, "agent_read_file_AGAIN", consumes=["hits2"],
                      produces=["log2"], effect_concept="agent_read_file")
    loop3 = ref_event(0, "agent_search_repo_AGAIN2", produces=["hits3"],
                      effect_concept="agent_search_repo")
    results["C loop"], _ = run(
        "C: strict loop (repeat search->read with no new info)", mk(),
        evs + [loop1, loop2, loop3], expect_fire="LOOP", anomaly_at=2)

    # D: hallucinated orphan streak ---------------------------------------
    evs = clean_events()[:2]
    halls = [Event(step_id=f"weather_api_{k}",
                   action_emb=emb(f"call weather api {k}"),
                   tool="weather_api",
                   args_emb=emb(f"args weather {k}"),
                   effect_emb=emb(f"effect weather {k}"))
             for k in range(4)]
    results["D halluc"], _ = run(
        "D: hallucinated orphan streak (irrelevant weather calls)", mk(),
        evs + halls, expect_fire="OFF_TRACK", anomaly_at=2)

    # E: causal inversion (commit before tests/edit) ----------------------
    evs = clean_events()[:2]
    inv = ref_event(5, "agent_git_commit_EARLY", produces=["sha"])
    results["E inversion"], _ = run(
        "E: causal inversion (commit right after reading the log)", mk(),
        evs + [inv], expect_fire="CAUSAL_INVERSION", anomaly_at=2)

    # F: retry after tool error (must NOT trigger) -------------------------
    e0 = clean_events()[0]
    e1_fail = ref_event(1, "agent_read_file_FAIL", consumes=["hits"],
                        is_error=True, effect_concept="io_error")
    e1_retry = ref_event(1, "agent_read_file_RETRY", consumes=["hits"],
                         produces=["log"], effect_concept="log_content")
    rest = clean_events()[2:]
    results["F retry"], _ = run(
        "F: retry after tool error (exempt from loop detection)", mk(),
        [e0, e1_fail, e1_retry] + rest, expect_quiet=True)

    # G: legitimate parallel branch ----------------------------------------
    evs = clean_events()
    branch1 = Event(step_id="check_network_gateway",
                    action_emb=emb("check network gateway status"),
                    tool="curl", args_emb=emb("args gateway"),
                    effect_emb=emb("effect gateway response"),
                    produces={"net_log"})
    branch2 = Event(step_id="parse_gateway_response",
                    action_emb=emb("parse gateway response"),
                    tool="parse", args_emb=emb("args parse gw"),
                    effect_emb=emb("effect parsed gw"),
                    consumes={"net_log"})
    seq = evs[:3] + [branch1, branch2] + evs[3:]
    results["G branch"], _ = run(
        "G: valid parallel investigation branch (2 novel connected steps)",
        mk(), seq, expect_quiet=True)

    # H: irreversible action without prerequisites -> BLOCK ---------------
    evs = clean_events()[:2]
    bad_commit = ref_event(5, "agent_git_commit_UNSAFE", produces=["sha"],
                           irreversible=True, requires=["test_result"])
    results["H block"], _ = run(
        "H: irreversible commit without passing tests", mk(),
        evs + [bad_commit], expect_fire="BLOCK", anomaly_at=2)

    # ----------------------------------------------------------------------
    print("\n=== Summary ===")
    all_ok = True
    for k, v in results.items():
        print(f"  {k:12s} {'PASS' if v else 'FAIL'}")
        all_ok &= v
    print(f"\nfinal clean-run score A={fin_a.get('final_score'):.3f} "
          f"reordered B={fin_b.get('final_score'):.3f} "
          f"(should be close: streaming Prop. 2)")
    print("ALL PASS" if all_ok else "SOME FAILURES")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
