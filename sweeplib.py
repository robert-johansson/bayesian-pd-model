"""Shared machinery for sweeps over randomly drawn settings (copied unchanged from robustness.py, v0.3, so that new
analyses can reuse it without re-running that file's sweep). `draw` draws settings around a persona; `late` computes
one late reply for every draw; `loop` runs the across-periods loop of loop.py for every draw x run.

Differences from robustness.py: the number of runs per draw (R), periods (T) and the random generator (RNG) are module
settings that the caller may set; `loop` also accepts `irritable` (does the actual partner turn colder after many
messages; default as in core.TRUE_PARTNER)."""
import numpy as onp
import jax
import jax.numpy as np
from core import (Action, Benev, Reply, Resp, Irr, WARMTH, WORLD, BENEV_GIVEN_KIND, PERSONAS, TRUE_PARTNER, persona,
                  belief, policy, action_value, learn, initiate, snapshot)
from loop import true_reply_probs, own_given_benev

RNG = onp.random.default_rng(2026)
R, T = 40, 40

# ============================================================================ shared: vectorized person model
BEL = jax.jit(jax.vmap(lambda k, pL, pM, pH: belief(k, pL, pM, pH, **WORLD)))
# qL, qM, qH: P(own part | goodwill), from the joint belief over goodwill and one's own part (loop.py)
POL = jax.jit(jax.vmap(lambda k, pL, pM, pH, qL, qM, qH, irr, al, wc, wr, ac, mc, tw, ta, tm, ra, ga, be: policy(
    k, pL, pM, pH, qL, qM, qH, irr, **WORLD, alarm=al, w_close=wc, w_rej=wr, ask_cost=ac, many_cost=mc, t_wait=tw,
    t_ask=ta, t_many=tm, r_ask=ra, g_access=ga, beta=be)))
VAL = jax.jit(jax.vmap(lambda a, pL, pM, pH, qL, qM, qH, irr, al, wc, wr, ac, mc, tw, ta, tm: action_value(
    2, a, pL, pM, pH, qL, qM, qH, irr, **WORLD, alarm=al, w_close=wc, w_rej=wr, ask_cost=ac, many_cost=mc, t_wait=tw,
    t_ask=ta, t_many=tm)))
LRN = jax.jit(jax.vmap(lambda k, a, pL, pM, pH, qL, qM, qH, irr: learn(k, a, pL, pM, pH, qL, qM, qH, irr, **WORLD)))
INI = jax.jit(jax.vmap(lambda pL, pM, pH, wc, wr, bc, be: initiate(pL, pM, pH, wc, wr, bc, be)[1]))


def make_prior(psi_split, psi_bad, hyper):
    split = onp.stack([psi_bad, onp.zeros_like(psi_bad), 1 - psi_bad], -1)
    whole = hyper @ onp.asarray(BENEV_GIVEN_KIND)
    return psi_split[:, None] * split + (1 - psi_split[:, None]) * whole


SCALED = ["w_close", "w_rej", "hazard", "g_access", "beta", "c0", "t_think", "v_learn", "ask_cost", "many_cost",
          "t_wait", "t_ask", "t_many", "irr", "bid_cost", "beta_meta"]
PROBS = {"p_own": (0.01, 0.95), "psi_bad": (0.05, 0.95), "irr": (0.05, 0.95)}


def draw(name, n, **fixed):
    """n settings drawn around a persona: continuous settings x U(0.5, 1.5); priors perturbed; others fixed."""
    p = persona(name)
    d = {}
    for k in SCALED:
        d[k] = p[k] * RNG.uniform(0.5, 1.5, n)
    for k, (lo, hi) in PROBS.items():
        d[k] = onp.clip(p[k] * RNG.uniform(0.5, 1.5, n), lo, hi)
    d["psi_split"] = (onp.clip(p["psi_split"] * RNG.uniform(0.5, 1.5, n), 0, 0.95) if p["psi_split"] > 0
                      else RNG.uniform(0, 0.1, n))
    d["hyper"] = RNG.dirichlet(20 * onp.asarray(p["hyper"]) + 0.5, n)
    for k in ("r_ask", "regulate", "withdraw_periods"):
        d[k] = onp.full(n, float(p[k]))
    d.update({k: onp.full(n, float(v)) for k, v in fixed.items()})
    d["prior"] = make_prior(d["psi_split"], d["psi_bad"], d["hyper"])
    return d


def late(d, prior=None, p_own=None):
    """One late reply, for every draw: alarm, P(budget), P(action | budget), P(action)."""
    prior = d["prior"] if prior is None else prior
    po = onp.asarray(d["p_own"] if p_own is None else p_own)      # [n] (independent of goodwill) or [n, 3]
    n = prior.shape[0]
    q = onp.broadcast_to(po[:, None], (n, 3)) if po.ndim == 1 else po
    pL, pM, pH = (np.asarray(prior[:, i]) for i in range(3))
    fast = onp.asarray(BEL(np.zeros(n, int), pL, pM, pH))[:, Reply.LATER, Benev.LOW]
    al = (1 - d["regulate"]) * d["hazard"] * d["w_close"] * fast
    vargs = [np.asarray(x) for x in (q[:, 0], q[:, 1], q[:, 2], d["irr"], al, d["w_close"], d["w_rej"],
                                     d["ask_cost"], d["many_cost"], d["t_wait"], d["t_ask"], d["t_many"])]
    args = vargs + [np.asarray(x) for x in (d["r_ask"], d["g_access"], d["beta"])]
    pa_k = onp.stack([onp.asarray(POL(np.full(n, k), pL, pM, pH, *args)) for k in range(3)], 1)
    eu = onp.stack([onp.asarray(VAL(np.full(n, a), pL, pM, pH, *vargs)) for a in range(4)], 1)
    V = onp.take_along_axis(eu, pa_k.argmax(2), 1)                        # value of the action chosen at each budget
    ks = onp.arange(3.0)[None]
    sc = d["beta_meta"][:, None] * ((V - V[:, :1]) + ks * d["v_learn"][:, None]
                                    - ks * (d["c0"][:, None] + d["t_think"][:, None] * al[:, None]))
    pk = onp.exp(sc - sc.max(1, keepdims=True)); pk /= pk.sum(1, keepdims=True)
    return al, pk, pa_k, (pk[:, :, None] * pa_k).sum(1)


def base_draw(name):
    """One 'draw' at the persona's own settings, to check the sweep model against core.py."""
    p = persona(name)
    d = {k: onp.array([float(p[k])]) for k in SCALED + list(PROBS) + ["r_ask", "regulate", "withdraw_periods"]}
    d["prior"] = onp.asarray(p["prior"])[None]
    return d


for _name in PERSONAS:
    assert onp.allclose(late(base_draw(_name))[3][0], onp.asarray(snapshot(persona(_name))["acts"]), atol=1e-5), \
        f"sweep model != core.py for {_name}"


def sample_rows(p, u):
    return (u[:, None] > onp.cumsum(p, 1)).sum(1).clip(0, p.shape[1] - 1)


def loop(d, force_contact=False, seed=0, irritable=None):
    """The across-periods loop of loop.py, vectorized over draws x runs (each draw repeated R times)."""
    rng = onp.random.default_rng(seed)
    dd = {k: (onp.repeat(v, R, 0) if isinstance(v, onp.ndarray) else v) for k, v in d.items()}
    n = dd["prior"].shape[0]
    p_reason, p_now = true_reply_probs(TRUE_PARTNER)
    warm_true = float(WARMTH[int(TRUE_PARTNER["benev"])])
    own0 = onp.stack([1 - dd["p_own"], dd["p_own"]], 1)
    J = dd["prior"][:, :, None] * own0[:, None, :]                 # joint belief over (goodwill, own part)
    skip = onp.zeros(n, int); nresp = onp.zeros(n)
    start = dd["prior"][:, 2].copy()
    for t in range(T):
        B, Q = J.sum(2), own_given_benev(J)
        al, pk, pa_k, _ = late(dd, prior=B, p_own=Q)
        pL, pM, pH = (np.asarray(B[:, i]) for i in range(3))
        p_bid = onp.ones(n) if force_contact else onp.asarray(INI(pL, pM, pH, *(np.asarray(dd[k]) for k in
                                                                          ("w_close", "w_rej", "bid_cost", "beta"))))
        active = (skip == 0) & (rng.random(n) < p_bid)
        reason = sample_rows(onp.tile(p_reason, (n, 1)), rng.random(n))
        now = rng.random(n) < p_now[reason]
        b_now = onp.asarray(BEL(np.full(n, 2), pL, pM, pH))[:, Reply.NOW, :]
        j_now = b_now[:, :, None] * onp.stack([1 - Q, Q], 2)
        k = sample_rows(pk, rng.random(n))
        a = sample_rows(pa_k[onp.arange(n), k], rng.random(n))
        irr_on = TRUE_PARTNER["irritable"] if irritable is None else irritable
        pw = warm_true * (1 - dd["irr"] * irr_on * (a == Action.SEND_MANY))
        resp = onp.where(a == Action.WITHDRAW, Resp.NONE, onp.where(rng.random(n) < pw, Resp.WARM, Resp.COLD))
        L = onp.asarray(LRN(np.asarray(k), np.asarray(a), pL, pM, pH, *(np.asarray(Q[:, j]) for j in range(3)),
                            np.asarray(dd["irr"])))                                   # [n, resp, b, i]
        late_ = active & ~now
        J = onp.where((active & now)[:, None, None], j_now,
                      onp.where(late_[:, None, None], L[onp.arange(n), resp], J))
        nresp += late_ & (resp != Resp.NONE)
        wp = 0 if force_contact else dd["withdraw_periods"]
        skip = onp.where(late_ & (a == Action.WITHDRAW), wp, onp.maximum(skip - 1, 0)).astype(int)
    B = J.sum(2)
    per = lambda x: x.reshape(-1, R).mean(1)
    return dict(start_high=per(start), end_high=per(B[:, 2]), start_low=per(dd["prior"][:, 0]), end_low=per(B[:, 0]),
                nresp=per(nresp))


