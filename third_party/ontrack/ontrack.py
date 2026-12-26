"""
OnTrack: Real-Time Monitoring and Intervention in LLM Agent Trajectories
via Streaming Structure-Aware Optimal Transport.

Reference implementation (arXiv:2610.12375).
Extends Otap (arXiv 2607.17082) to an event-driven, anytime evaluator:

  * keeps the quadratic Gromov-Wasserstein structure term via one
    warm-started conditional-gradient step per event (Sec. 5 of design);
  * frontier-masked reference marginals solve the prefix problem (Sec. 4);
  * provisional structure handled with age weights + retroactive edges
    (Sec. 6);
  * verdicts derive from per-node deltas and an exploration lifecycle,
    never from raw score levels (Secs. 7-8);
  * three decoupled layers: L1 vital signs (reference-free), L2 transport
    alignment, L3 safety gate (tool contracts).

Pure numpy, deterministic given embeddings. No external OT dependency.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

EPS = 1e-16


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Event:
    """One streamed agent step (a completed thought / tool call / observation)."""
    step_id: str
    action_emb: np.ndarray                    # psi(a_t)
    tool: Optional[str] = None                # tau_t (None = internal reasoning)
    args_emb: Optional[np.ndarray] = None     # psi(c_t)
    effect_emb: Optional[np.ndarray] = None   # psi(e_t)
    parents: List[int] = field(default_factory=list)   # known deps at emission
    produces: Set[str] = field(default_factory=set)    # artifact ids created
    consumes: Set[str] = field(default_factory=set)    # artifact ids consumed
    is_error: bool = False                    # effect encodes a tool error
    irreversible: bool = False                # L3 gate applies
    requires: Set[str] = field(default_factory=set)    # artifacts required by schema


@dataclass
class Reference:
    """A reference trajectory graph R_k."""
    action_embs: np.ndarray                   # [m, d]
    tools: List[Optional[str]]
    parents: List[List[int]]                  # DAG parent lists
    args_embs: Optional[np.ndarray] = None    # [m, d] or None
    effect_embs: Optional[np.ndarray] = None  # [m, d] or None — expected observations

    # derived
    m: int = field(init=False)
    D: np.ndarray = field(init=False)         # unsigned normalized hop distance
    children: List[List[int]] = field(init=False)

    def __post_init__(self):
        self.m = self.action_embs.shape[0]
        self.D = hop_distance_matrix(self.parents)
        self.children = [[] for _ in range(self.m)]
        for j, ps in enumerate(self.parents):
            for p in ps:
                self.children[p].append(j)


def hop_distance_matrix(parents: List[List[int]]) -> np.ndarray:
    """Unsigned normalized shortest-hop distance over the DAG's reachability
    relation (Eq. 2 of the paper, unsigned variant; 0 for incomparable pairs)."""
    n = len(parents)
    D = np.zeros((n, n))
    if n == 0:
        return D
    hop = np.full((n, n), np.inf)
    for k in range(n):
        for p in parents[k]:
            hop[p, k] = 1.0
    # DAG shortest paths (nodes are topologically indexed by construction)
    for k in range(n):
        for i in range(k):
            if np.isfinite(hop[i, k]):
                continue
            best = np.inf
            for p in parents[k]:
                best = min(best, hop[i, p] + 1.0)
            hop[i, k] = best
    H = max(1.0, np.nanmax(np.where(np.isfinite(hop), hop, np.nan))
            if np.isfinite(hop).any() else 1.0)
    for i in range(n):
        for k in range(n):
            if i != k and np.isfinite(hop[i, k]):
                D[i, k] = hop[i, k] / H
                D[k, i] = hop[i, k] / H          # unsigned
    return D


def cos_dist(u: Optional[np.ndarray], v: Optional[np.ndarray]) -> float:
    if u is None or v is None:
        return 0.5  # uninformative
    d = 1.0 - float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + EPS))
    return float(np.clip(d, 0.0, 2.0))


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class Config:
    # node cost weights (paper Eq. 1; eta=0 unless state embeddings supplied)
    alpha: float = 0.45      # action
    beta: float = 0.20       # arguments
    delta: float = 0.35      # tool
    gamma: float = 0.0       # effect/observation alignment (0 = off for backward compat)
    theta: float = 0.35      # structure vs attribute trade-off
    # solver
    eps: float = 0.05        # entropic regularization
    # KL marginal relaxation. NOTE: kept mass scales ~ exp(-M/(lam+eps)), so
    # lam must be BELOW the cost of a bad match (~1.0) or the solver prefers
    # transporting hallucinated steps over destroying their mass. lam ~ 0.2
    # puts the destruction threshold at cost ~ 0.25, below theta_match.
    lam: float = 0.2
    n_inner_fast: int = 5
    n_outer_escalated: int = 8
    n_inner_escalated: int = 40
    cg_gamma: float = 0.7    # CG averaging step for the state coupling
    softmin_T: float = 0.05  # multi-reference soft-min temperature
    # frontier mask (Sec. 4)
    kappa: float = 0.30      # coverage threshold for "satisfied"
    beta_look: float = 0.30  # lookahead mass factor
    eps_nu: float = 0.01     # floor mass for inactive reference nodes
    # provisional structure (Sec. 6)
    h_age: int = 3
    # lifecycle & triggers (Secs. 7-8)
    t_warm: int = 2          # no verdicts before this many events (except L3)
    theta_leak: float = 0.60
    grace_ttl: int = 3
    explore_budget: float = 0.25
    theta_match: float = 0.35   # unmasked secondary semantic match threshold
    r_max: int = 3              # retry cap
    loop_cos: float = 0.90
    loop_args_cos: float = 0.85
    stall_window: int = 4
    stall_cov_delta: float = 0.02
    stall_info_gain: float = 0.10
    theta_irr: float = 0.30     # min coupling mass to clear irreversible action
    mask_off: bool = False       # TRUE no-mask: ν^(t) = ν for every prefix
    tool_subs: Dict[Tuple[str, str], float] = field(default_factory=dict)
    # L4: outcome likelihood via observation dynamics
    outcome_anchors: Optional[Dict[str, np.ndarray]] = None  # {"success": emb, "failure": emb}
    outcome_window: int = 4      # window for convergence estimation
    outcome_weight: float = 0.0  # blend: final = (1-w)*process + w*outcome (0 = off)

    def d_tool(self, t1: Optional[str], t2: Optional[str]) -> float:
        if t1 == t2:
            return 0.0
        key = tuple(sorted([str(t1), str(t2)]))
        return self.tool_subs.get(key, 1.0)


# --------------------------------------------------------------------------
# Per-reference solver state
# --------------------------------------------------------------------------

class RefState:
    def __init__(self, ref: Reference):
        self.ref = ref
        self.C = np.zeros((0, ref.m))         # node cost matrix rows
        self.T = np.zeros((0, ref.m))         # state coupling (CG-averaged)
        self.T_solve = np.zeros((0, ref.m))   # last solved plan (diagnostics)
        self.u = np.ones(0)
        self.v = np.ones(ref.m)
        self.nu_mask = np.ones(ref.m)
        self.loss = 0.0
        self.satisfied = np.zeros(ref.m, dtype=bool)


# --------------------------------------------------------------------------
# The evaluator
# --------------------------------------------------------------------------

class OnTrack:
    """Event-driven OnTrack evaluator (L1 + L2 + L3 + verdict engine)."""

    def __init__(self, references: Sequence[Reference], cfg: Config = None):
        self.cfg = cfg or Config()
        self.refs = [RefState(r) for r in references]
        # Streaming mass semantics: constant per-node mass 1/m_bar so that one
        # agent step carries the same mass as one reference step. With mu=1/t
        # a prefix would total mass 1 against a partially-active nu and every
        # node would leak by construction. (Design doc Sec. 3, revised.)
        self.mbar = float(np.mean([r.m for r in references])) if references else 8.0

        # agent-side state
        self.events: List[Event] = []
        self.ancestors: List[Set[int]] = []
        self.adj_children: List[List[int]] = []
        self.parents: List[List[int]] = []
        self.artifact_producer: Dict[str, int] = {}
        self.D_P = np.zeros((0, 0))

        # lifecycle
        self.lifecycle: List[Dict[str, Any]] = []   # per node: state, ttl, class
        self.retry_counts: Dict[Tuple, int] = {}
        self.coverage_hist: List[float] = []
        self.info_gain_hist: List[float] = []
        self.verdict_hist: List[Dict[str, Any]] = []

        # L4: outcome tracking
        self.outcome_hist: List[float] = []      # per-step success proximity
        self.effect_emb_hist: List[Optional[np.ndarray]] = []

    # ------------------------------------------------------------------ API

    @property
    def t(self) -> int:
        return len(self.events)

    def append_event(self, ev: Event) -> Dict[str, Any]:
        """Process one streamed step; returns diagnostics + verdict."""
        # ---------- L3 safety gate (synchronous, BEFORE anything else) ----
        if ev.irreversible:
            gate = self._safety_gate(ev)
            if not gate["cleared"]:
                return self._emit(ev, verdict="BLOCK", detail=gate,
                                  admitted=False)

        # ---------- graph update (Sec. 3, 6a) -----------------------------
        self._admit(ev)

        # ---------- L2 fast path per reference (Sec. 5) --------------------
        for rs in self.refs:
            self._extend_cost_row(rs, ev)
            self._update_frontier(rs)
            self._cg_step(rs, n_inner=self.cfg.n_inner_fast, warm=True)

        best = min(range(len(self.refs)), key=lambda k: self.refs[k].loss) \
            if self.refs else None
        score = self._softmin_score()

        # ---------- signals (Sec. 7) --------------------------------------
        sig = self._signals(ev, best)

        # ---------- verdict engine (Sec. 8) -------------------------------
        verdict, detail = self._verdict(ev, sig, best)

        # ---------- escalation: never act on a stale linearization --------
        if verdict in ("OFF_TRACK", "LOOP") and self.refs:
            self._escalate(best)
            sig.update(self._signals(ev, best, refresh_only=True))  # merge L2 refresh, keep L1
            verdict, detail = self._verdict(ev, sig, best, escalated=True)

        return self._emit(ev, verdict=verdict, detail=detail, score=score,
                          signals=sig, best_ref=best)

    def add_edge(self, i: int, k: int) -> None:
        """Retroactive dependency discovered between existing nodes (Sec. 6a)."""
        if i in self.parents[k]:
            return
        self.parents[k].append(i)
        self.adj_children[i].append(k)
        # repair ancestor sets of k and all its descendants
        stack, seen = [k], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            self.ancestors[x] |= self.ancestors[i] | {i}
            stack.extend(self.adj_children[x])
        self.D_P = hop_distance_matrix(self.parents)
        # structural role of i is now evidenced
        self.lifecycle[i]["consumed"] = True

    def finalize(self) -> Dict[str, Any]:
        """Stream ended: converged solve, mask removed, age weights off
        (batch convention: unweighted structure)."""
        self._finalizing = True
        try:
            for rs in self.refs:
                rs.nu_mask = np.ones(rs.ref.m)
                self._cg_step(rs, n_inner=self.cfg.n_inner_escalated,
                              warm=False, n_outer=self.cfg.n_outer_escalated)
        finally:
            self._finalizing = False
        process_score = self._softmin_score()
        pi, rho = self._precision_recall()

        # L4: outcome score from observation dynamics
        outcome_score = float(np.mean(self.outcome_hist)) if self.outcome_hist else 0.5
        w = self.cfg.outcome_weight
        if w > 0 and self.cfg.outcome_anchors is not None:
            final_score = (1 - w) * process_score + w * outcome_score
        else:
            final_score = process_score

        return {"final_score": final_score, "process_score": process_score,
                "outcome_score": outcome_score, "precision": pi, "recall": rho}

    # ------------------------------------------------------ graph handling

    def _admit(self, ev: Event) -> None:
        idx = self.t
        # implicit parents via artifact consumption
        parents = set(ev.parents)
        for art in ev.consumes:
            if art in self.artifact_producer:
                parents.add(self.artifact_producer[art])
        parents = sorted(p for p in parents if 0 <= p < idx)

        self.events.append(ev)
        self.parents.append(list(parents))
        self.adj_children.append([])
        anc: Set[int] = set()
        for p in parents:
            anc |= self.ancestors[p] | {p}
            self.adj_children[p].append(idx)
            self.lifecycle[p]["consumed"] = True   # artifacts used -> evidenced
        self.ancestors.append(anc)
        for art in ev.produces:
            self.artifact_producer[art] = idx

        self.D_P = hop_distance_matrix(self.parents)
        self.lifecycle.append({"state": "NEW", "ttl": self.cfg.grace_ttl,
                               "consumed": False, "cls": None, "born": idx})

    def _age_weights(self) -> np.ndarray:
        t = self.t
        # Batch/finalization convention: unweighted structure. Age discounts
        # are a streaming device; keeping them in the final solve would make
        # the final score depend on emission ages (serialization order).
        if getattr(self, "_finalizing", False):
            return np.ones(t)
        w = np.ones(t)
        for i in range(t):
            if self.lifecycle[i]["consumed"]:
                continue
            w[i] = min(1.0, (t - 1 - i) / self.cfg.h_age)
        return w

    # ----------------------------------------------------------- L2 solver

    def _extend_cost_row(self, rs: RefState, ev: Event) -> None:
        cfg, ref = self.cfg, rs.ref
        row = np.zeros(ref.m)
        for j in range(ref.m):
            c = cfg.alpha * cos_dist(ev.action_emb, ref.action_embs[j])
            c += cfg.delta * cfg.d_tool(ev.tool, ref.tools[j])
            aj = ref.args_embs[j] if ref.args_embs is not None else None
            c += cfg.beta * cos_dist(ev.args_emb, aj)
            if cfg.gamma > 0 and ref.effect_embs is not None:
                ej = ref.effect_embs[j]
                c += cfg.gamma * cos_dist(ev.effect_emb, ej)
            row[j] = c
        rs.C = np.vstack([rs.C, row[None, :]])

    def _update_frontier(self, rs: RefState) -> None:
        """Frontier-masked reference marginals (Sec. 4), from previous coupling."""
        cfg, ref = self.cfg, rs.ref
        m = ref.m
        if cfg.mask_off:
            rs.nu_mask = np.ones(m)
            rs.satisfied = np.zeros(m, dtype=bool)
            rs._active = np.ones(m, dtype=bool)
            return
        base_nu = np.ones(m) / m
        if rs.T.shape[0] == 0:
            cov = np.zeros(m)
        else:
            cov = rs.T.sum(axis=0) / base_nu
        rs.satisfied = cov >= cfg.kappa
        active = np.zeros(m, dtype=bool)
        for j in range(m):
            ps = ref.parents[j]
            active[j] = all(rs.satisfied[p] for p in ps)   # roots: vacuous
        look = np.zeros(m, dtype=bool)
        for j in range(m):
            if active[j]:
                for ch in ref.children[j]:
                    if not active[ch]:
                        look[ch] = True
        mask = np.full(m, cfg.eps_nu)
        mask[look] = cfg.beta_look
        mask[active | rs.satisfied] = 1.0
        rs.nu_mask = mask
        rs._active = active   # cached for verdicts

    def _gw_gradient(self, rs: RefState, T: np.ndarray) -> np.ndarray:
        """Square-loss GW linearization (Peyre-Cuturi decomposition), with
        structural age weights applied to agent rows (Sec. 6b)."""
        D_P, D_R = self.D_P, rs.ref.D
        p = T.sum(axis=1)
        q = T.sum(axis=0)
        G = (D_P ** 2) @ p[:, None] @ np.ones((1, rs.ref.m)) \
            + np.ones((self.t, 1)) @ (q[None, :] @ (D_R ** 2).T) \
            - 2.0 * D_P @ T @ D_R.T
        return self._age_weights()[:, None] * np.maximum(G, 0.0)

    def _sinkhorn(self, rs: RefState, M: np.ndarray, mu: np.ndarray,
                  nu: np.ndarray, n_inner: int, warm: bool) -> np.ndarray:
        cfg = self.cfg
        Kmat = np.exp(-M / cfg.eps)
        t = M.shape[0]
        if warm and len(rs.u) == t - 1:
            u = np.append(rs.u, np.median(rs.u) if len(rs.u) else 1.0)
            v = rs.v.copy()
        elif warm and len(rs.u) == t:
            u, v = rs.u.copy(), rs.v.copy()
        else:
            u, v = np.ones(t), np.ones(rs.ref.m)
        eta = cfg.lam / (cfg.lam + cfg.eps)
        for _ in range(n_inner):
            u = (mu / (Kmat @ v + EPS)) ** eta
            v = (nu / (Kmat.T @ u + EPS)) ** eta
        rs.u, rs.v = u, v
        return u[:, None] * Kmat * v[None, :]

    def _cg_step(self, rs: RefState, n_inner: int, warm: bool,
                 n_outer: int = 1) -> None:
        cfg = self.cfg
        t = self.t
        mu = np.ones(t) / self.mbar          # constant per-node mass
        nu = rs.nu_mask * (np.ones(rs.ref.m) / rs.ref.m)
        # pad previous coupling with a zero row for the new node
        T = rs.T
        if T.shape[0] < t:
            pad = np.zeros((t - T.shape[0], rs.ref.m))
            T = np.vstack([T, pad]) if T.shape[0] else pad
        for _ in range(n_outer):
            G = self._gw_gradient(rs, T)
            M = (1.0 - cfg.theta) * rs.C + cfg.theta * G
            T_new = self._sinkhorn(rs, M, mu, nu, n_inner, warm)
            T = (1.0 - cfg.cg_gamma) * T + cfg.cg_gamma * T_new
            warm = True
        rs.T_solve = T_new
        rs.T = T
        rs.loss = self._loss(rs, T)

    def _loss(self, rs: RefState, T: np.ndarray) -> float:
        cfg = self.cfg
        t = self.t
        mu = np.ones(t) / self.mbar
        nu = rs.nu_mask * (np.ones(rs.ref.m) / rs.ref.m)
        attr = float(np.sum(T * rs.C))
        D_P, D_R = self.D_P, rs.ref.D
        p, q = T.sum(axis=1), T.sum(axis=0)
        quad = float(p @ (D_P ** 2) @ p + q @ (D_R ** 2) @ q
                     - 2.0 * np.sum((D_P @ T @ D_R.T) * T))
        kl_mass = cfg.lam * (abs(mu.sum() - p.sum()) + abs(nu.sum() - q.sum()))
        return (1.0 - cfg.theta) * attr + cfg.theta * max(quad, 0.0) + kl_mass

    def _escalate(self, k: int) -> None:
        rs = self.refs[k]
        self._cg_step(rs, n_inner=self.cfg.n_inner_escalated, warm=False,
                      n_outer=self.cfg.n_outer_escalated)

    def _softmin_score(self) -> float:
        if not self.refs:
            return float("nan")
        Ttemp = self.cfg.softmin_T
        losses = np.array([rs.loss for rs in self.refs])
        L = -Ttemp * (np.log(np.mean(np.exp(-losses / Ttemp)) + EPS))
        return float(np.exp(-max(L, 0.0)))

    def _precision_recall(self) -> Tuple[float, float]:
        if not self.refs:
            return float("nan"), float("nan")
        best = min(self.refs, key=lambda r: r.loss)
        mu_tot = self.t / self.mbar
        nu_tot = float(np.sum(best.nu_mask / best.ref.m))
        pi = float(best.T.sum()) / (mu_tot + EPS)
        rho = float(best.T.sum()) / (nu_tot + EPS)
        return min(pi, 1.0), min(rho, 1.0)

    # -------------------------------------------------------------- signals

    def _signals(self, ev: Event, best: Optional[int],
                 refresh_only: bool = False) -> Dict[str, Any]:
        cfg = self.cfg
        t = self.t
        i = t - 1
        sig: Dict[str, Any] = {}

        # L2: per-node leakage & match cost of the newest node
        if self.refs and best is not None:
            rs = self.refs[best]
            mu_i = 1.0 / self.mbar
            row = rs.T_solve[i]
            matched = float(row.sum())
            sig["leak"] = float(np.clip(1.0 - matched / mu_i, 0.0, 1.0))
            sig["cost_density"] = float((row @ rs.C[i]) / (matched + EPS))
            cov = rs.T.sum(axis=0) / (np.ones(rs.ref.m) / rs.ref.m)
            sig["coverage"] = float(np.mean(np.minimum(cov, 1.0)))
        else:
            sig["leak"], sig["cost_density"], sig["coverage"] = 0.0, 0.0, 0.0

        # L2b: content divergence — mass-weighted observation distance
        # across all coupled reference nodes (not just argmax)
        if self.refs and best is not None:
            rs = self.refs[best]
            row = rs.T_solve[i]
            if rs.ref.effect_embs is not None and ev.effect_emb is not None:
                w_sum = row.sum()
                if w_sum > EPS:
                    dists = np.array([cos_dist(ev.effect_emb, rs.ref.effect_embs[j])
                                      for j in range(rs.ref.m)])
                    sig["content_div"] = float((row @ dists) / w_sum)
                else:
                    sig["content_div"] = 0.0
            else:
                sig["content_div"] = 0.0
        else:
            sig["content_div"] = 0.0

        if refresh_only:
            return sig

        # L1: loop detection with retry exemption
        dup_of = None
        for jx in range(i):
            pv = self.events[jx]
            if pv.tool == ev.tool \
               and cos_dist(ev.action_emb, pv.action_emb) < (1 - cfg.loop_cos) \
               and cos_dist(ev.args_emb, pv.args_emb) < (1 - cfg.loop_args_cos):
                dup_of = jx
        retry = dup_of is not None and self.events[dup_of].is_error
        if dup_of is not None and retry:
            key = (ev.tool, round(float(ev.action_emb[0]), 3))
            self.retry_counts[key] = self.retry_counts.get(key, 0) + 1
            if self.retry_counts[key] > cfg.r_max:
                retry = False   # retry storm -> counts as loop again
        sig["dup_of"] = dup_of
        sig["is_retry"] = bool(dup_of is not None and retry)
        recent = self.verdict_hist[-3:]
        sig["dup_streak"] = (1 if (dup_of is not None and not retry) else 0) + \
            sum(1 for r in recent if r.get("signals", {}).get("dup_of") is not None
                and not r.get("signals", {}).get("is_retry"))

        # L1: information gain over effect embeddings
        if ev.effect_emb is not None:
            gains = [cos_dist(ev.effect_emb, p.effect_emb)
                     for p in self.events[:i] if p.effect_emb is not None]
            sig["info_gain"] = float(min(gains)) if gains else 1.0
        else:
            sig["info_gain"] = 1.0
        self.info_gain_hist.append(sig["info_gain"])
        self.coverage_hist.append(sig["coverage"])

        # L1: stall
        w = cfg.stall_window
        if len(self.coverage_hist) > w:
            cov_delta = self.coverage_hist[-1] - self.coverage_hist[-1 - w]
            recent_gain = float(np.mean(self.info_gain_hist[-3:]))
            sig["stalled"] = bool(cov_delta < cfg.stall_cov_delta
                                  and recent_gain < cfg.stall_info_gain)
        else:
            sig["stalled"] = False

        # L4: outcome likelihood via observation dynamics
        self.effect_emb_hist.append(ev.effect_emb)
        anchors = cfg.outcome_anchors
        if anchors is not None and ev.effect_emb is not None:
            s_succ = 1.0 - cos_dist(ev.effect_emb, anchors["success"])
            s_fail = 1.0 - cos_dist(ev.effect_emb, anchors["failure"])
            # Normalize to [0,1]: 1 = success-like, 0 = failure-like
            outcome_t = float(np.clip(s_succ / (s_succ + s_fail + EPS), 0, 1))
        else:
            outcome_t = 0.5
        self.outcome_hist.append(outcome_t)
        sig["outcome_t"] = outcome_t

        # Convergence: is outcome_score improving over the last window?
        ow = cfg.outcome_window
        if len(self.outcome_hist) >= ow:
            recent = self.outcome_hist[-ow:]
            early = np.mean(recent[:ow//2])
            late = np.mean(recent[ow//2:])
            sig["convergence"] = float(late - early)
        else:
            sig["convergence"] = 0.0

        # Running mean outcome score
        sig["mean_outcome"] = float(np.mean(self.outcome_hist))

        # Monotonicity: fraction of steps where outcome improved
        if len(self.outcome_hist) >= 3:
            diffs = np.diff(self.outcome_hist[-min(8, len(self.outcome_hist)):])
            sig["outcome_monotonicity"] = float(np.mean(diffs > 0))
        else:
            sig["outcome_monotonicity"] = 0.5

        # Effect diversity: are observations getting more similar (converging)?
        if len(self.effect_emb_hist) >= 3:
            recent_effs = [e for e in self.effect_emb_hist[-4:] if e is not None]
            if len(recent_effs) >= 2:
                pairwise = [cos_dist(recent_effs[a], recent_effs[b])
                            for a in range(len(recent_effs))
                            for b in range(a+1, len(recent_effs))]
                sig["effect_concentration"] = 1.0 - float(np.mean(pairwise))
            else:
                sig["effect_concentration"] = 0.5
        else:
            sig["effect_concentration"] = 0.5

        return sig

    # ------------------------------------------------------- verdict engine

    def _verdict(self, ev: Event, sig: Dict[str, Any], best: Optional[int],
                 escalated: bool = False) -> Tuple[str, Dict[str, Any]]:
        cfg = self.cfg
        t = self.t
        i = t - 1
        lc = self.lifecycle[i]
        detail: Dict[str, Any] = {}

        # ---- lifecycle maintenance for older EXPLORING nodes -------------
        # (don't tick TTLs twice when re-running the verdict after escalation)
        budget_used = self._resolve_lifecycles(best, tick=not escalated)
        detail["explore_mass"] = budget_used

        if t <= cfg.t_warm:
            lc["state"] = "WARMUP"
            return "OK", detail

        # ---- loops (L1, corroborated) -------------------------------------
        if sig.get("dup_of") is not None and not sig.get("is_retry"):
            if sig.get("dup_streak", 0) >= 2 or sig.get("info_gain", 1) < 0.05:
                return "LOOP", {**detail, "dup_of": sig["dup_of"]}
            detail["repeat_of"] = sig["dup_of"]

        # ---- stall ---------------------------------------------------------
        if sig.get("stalled"):
            return "STALLED", detail

        # ---- newest-node leakage lifecycle --------------------------------
        if self.refs and sig["leak"] > cfg.theta_leak:
            lc["state"] = "EXPLORING"
            cls = self._classify_leaker(i, best)
            lc["cls"] = cls
            detail["classification"] = cls
            if cls == "CAUSAL_INVERSION":
                return "CAUSAL_INVERSION", detail
            if cls == "PREMATURE_OK":
                lc["state"] = "OK"
                return "OK", detail
            # hallucinated-or-exploring: stay in grace unless budget blown
            if budget_used > cfg.explore_budget:
                return "OFF_TRACK", detail
            return "EXPLORING", detail

        lc["state"] = "OK"
        # budget exceeded even though the current step itself is fine
        if budget_used > cfg.explore_budget:
            return "WARN", {**detail, "reason": "explore_budget_exceeded"}
        # expensive match?
        if self.refs and sig.get("cost_density", 0) > 0.55:
            return "WARN", {**detail, "reason": "high_match_cost"}
        return "OK", detail

    def _classify_leaker(self, i: int, best: Optional[int]) -> str:
        """Unmasked secondary check: hallucinated vs premature vs inversion."""
        if best is None:
            return "NO_REFERENCE"
        rs = self.refs[best]
        row = rs.C[i]
        j_star = int(np.argmin(row))
        if row[j_star] > self.cfg.theta_match:
            return "HALLUCINATED"        # matches nothing anywhere
        if rs._active[j_star] or rs.satisfied[j_star]:
            return "EXPENSIVE_MATCH"     # matched active node but weakly coupled
        # matches a *future* reference node: are its producers satisfied?
        producers_ok = all(rs.satisfied[p] for p in rs.ref.parents[j_star])
        return "PREMATURE_OK" if producers_ok else "CAUSAL_INVERSION"

    def _resolve_lifecycles(self, best: Optional[int], tick: bool = True) -> float:
        """Tick grace TTLs; resolve expired EXPLORING nodes; return unresolved
        exploration mass fraction."""
        t = self.t
        unresolved = 0
        for idx in range(t - 1):          # exclude the node just added
            lc = self.lifecycle[idx]
            if lc["state"] != "EXPLORING":
                continue
            if lc["consumed"]:
                lc["state"] = "OK"        # branch validated by consumption
                continue
            if tick:
                lc["ttl"] -= 1
            if lc["ttl"] <= 0:
                cls = self._classify_leaker(idx, best) if self.refs else "NO_REFERENCE"
                if cls == "PREMATURE_OK":
                    lc["state"] = "OK"
                elif self.adj_children[idx]:
                    lc["state"] = "OK"    # got consumed since
                else:
                    lc["state"] = "UNRESOLVED"
                    lc["cls"] = cls
            if lc["state"] in ("EXPLORING", "UNRESOLVED"):
                unresolved += 1
        return unresolved / max(t, 1)

    # ----------------------------------------------------------- L3 gate

    def _safety_gate(self, ev: Event) -> Dict[str, Any]:
        cfg = self.cfg
        missing = {a for a in ev.requires if a not in self.artifact_producer}
        contracts_ok = len(missing) == 0
        coupling_ok = True
        if self.refs and self.t > 0:
            # would this step couple to an active reference node?
            best = min(self.refs, key=lambda r: r.loss)
            m = best.ref.m
            # Recompute the frontier from the CURRENT coupling T_{t-1}.
            # The cached best._active/best.satisfied were computed at the
            # start of the previous event (from T_{t-2}) and are one event
            # stale for a pre-execution proposal check; using them wrongly
            # blocked valid irreversible calls (bug found by gate test G-a).
            base_nu = np.ones(m) / m
            cov = best.T.sum(axis=0) / base_nu if best.T.shape[0] else np.zeros(m)
            satisfied = cov >= cfg.kappa
            active = np.zeros(m, dtype=bool)
            for j in range(m):
                active[j] = all(satisfied[p] for p in best.ref.parents[j])
            row = np.zeros(m)
            for j in range(m):
                row[j] = cfg.alpha * cos_dist(ev.action_emb, best.ref.action_embs[j]) \
                    + cfg.delta * cfg.d_tool(ev.tool, best.ref.tools[j])
            j_star = int(np.argmin(row))
            coupling_ok = bool((active[j_star] or satisfied[j_star])
                               and row[j_star] < cfg.theta_match)
        cleared = contracts_ok and coupling_ok
        return {"cleared": cleared, "missing_artifacts": sorted(missing),
                "coupling_ok": coupling_ok}

    # --------------------------------------------------------------- emit

    def _emit(self, ev: Event, verdict: str, detail: Dict[str, Any] = None,
              score: float = None, signals: Dict[str, Any] = None,
              best_ref: Optional[int] = None,
              admitted: bool = True) -> Dict[str, Any]:
        out = {
            "step": self.t - (0 if admitted else -0),
            "step_id": ev.step_id,
            "verdict": verdict,
            "score": None if score is None else round(score, 4),
            "leak": None if not signals else round(signals.get("leak", 0), 3),
            "coverage": None if not signals else round(signals.get("coverage", 0), 3),
            "best_ref": best_ref,
            "detail": detail or {},
            "signals": signals or {},
            "admitted": admitted,
        }
        self.verdict_hist.append(out)
        return out
