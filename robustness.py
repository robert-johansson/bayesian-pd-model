"""Robustness sweep: do the qualitative results hold across wide ranges of the hand-set settings?

For each result that the paper labels S (follows from the architecture), settings are drawn at random around the
persona or base values (continuous settings multiplied by a factor drawn uniformly from 0.5 to 1.5; probabilities
clipped; beliefs about people in general drawn from a Dirichlet around the base), the simulation is re-run, and the
share of draws in which the result still holds is reported. Where a result fails in some draws, the setting that best
separates success from failure is reported.

All memo models are called with settings passed as data (vmapped over draws), so each model is compiled once.
TFP, GPM and schema therapy use their closed-form likelihoods in numpy; each is cross-checked against the memo model
at the base settings before the sweep.

Run from this folder:  python robustness.py [--paper DIR]     (writes robustness.md and <DIR>/supplement/robustness.tex)
"""
import argparse
import time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as np
from jax.scipy.stats import binom
from memo import memo
from core import (Action, Benev, Reply, Resp, Irr, WARMTH, WORLD, BENEV_GIVEN_KIND, WARM_GIVEN_KIND, PERSONAS,
                  TRUE_PARTNER, persona, belief, policy, action_value, learn, initiate, own_prior, reply_utility, can_do,
                  snapshot)
from treatments import (Intent, Said, intent_prior, mbt, tfp, people, reparent, SPLIT_ACT, WHOLE_ACT)
from loop import true_reply_probs, own_given_benev

AP = argparse.ArgumentParser()
AP.add_argument("--paper", default=str(Path(__file__).with_name("out")))
AP.add_argument("--draws", type=int, default=200)
AP.add_argument("--runs", type=int, default=40)
ARGS = AP.parse_args()
RNG = onp.random.default_rng(2026)
S, R, T = ARGS.draws, ARGS.runs, 40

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


def loop(d, force_contact=False, seed=0):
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
        pw = warm_true * (1 - dd["irr"] * TRUE_PARTNER["irritable"] * (a == Action.SEND_MANY))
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


# ============================================================================ bookkeeping
ROWS = []

LABELS = {  # the sweep's own settings, in words (the persona settings keep their names from Table S2)
    "ah": "accuracy of a helpful therapist", "ai": "accuracy of an indifferent therapist",
    "ax": "accuracy of a hostile therapist",
    "sht": "P(a helpful therapist raises one's part | it is there)",
    "shf": "P(a helpful therapist raises one's part | it is not)",
    "si": "P(an indifferent therapist raises one's part)", "sx": "P(a hostile therapist raises one's part)",
    "split_both": "P(an act is both caring and limiting | split model)",
    "whole_both": "P(an act is both caring and limiting | whole model)",
    "whole_cold": "P(an act is limiting | whole model)",
    "see_yes": "P(a contradiction is seen, with confrontation)",
    "see_no": "P(a contradiction is seen, without confrontation)",
    "p0": "P(split) at the start", "leave_frame": "P(leaving, with a frame)",
    "leave_none": "P(leaving, without a frame)", "hyper": "P(people are harsh) at the start",
    "m_real": "P(the therapist is real, not paid to be nice)", "prof_warm": "P(the therapist meets a need)",
    "stakes": "stakes in GPM contacts", "warm": "share of warm people in GPM contacts",
    "p_help": "P(the therapist is helpful) at the start", "p_host": "P(the therapist is hostile) at the start",
}


def explain(holds, d, keys):
    """Which drawn setting best separates success from failure (point-biserial correlation)."""
    if holds.all() or (~holds).all():
        return ""
    best = []
    for k in keys:
        x = d[k] if d[k].ndim == 1 else d[k][:, 0]
        if onp.std(x) == 0: continue
        r = onp.corrcoef(x, holds.astype(float))[0, 1]
        best.append((abs(r), r, k))
    best.sort(reverse=True)
    return "; ".join(f"holds more often with {'higher' if r > 0 else 'lower'} {LABELS.get(k, k)} (r = {r:.2f})"
                     for _, r, k in best[:2])

def record(claim, where, holds, note):
    ROWS.append((claim, where, f"{100 * holds.mean():.0f}%", note))
    print(f"{100 * holds.mean():5.1f}%  {claim}   {note}")


# ============================================================================ 1. persistence (§3.3)
t0 = time.time()
KEYS = SCALED + ["p_own", "psi_split", "psi_bad", "hyper"]
dE, dM, dR = draw("Elin", S), draw("Mikael", S), draw("reference", S)
E, M, Rf = loop(dE), loop(dM), loop(dR)
E0 = loop(dict(dE, regulate=onp.ones(S)))                # the same Elins without alarm
Mf = loop(dM, force_contact=True)                         # the same Mikaels made to keep contact
h = E["end_low"] > E["start_low"]
record("Elin-like: belief in low goodwill grows over 40 periods", "§3.4, Fig. 3A", h, explain(h, dE, KEYS))
h = E0["end_high"] > E["end_high"]
record("Elin-like: without alarm, the same person ends closer to the truth", "§3.4 (gate 3)", h, explain(h, dE, KEYS))
h = M["end_low"] < M["start_low"]
record("Mikael-like: belief in low goodwill falls", "§3.4, Fig. 3A", h, explain(h, dM, KEYS))
h = Mf["end_high"] > M["end_high"]
record("Mikael-like: kept in contact, the same person learns faster", "§3.4 (gate 1)", h, explain(h, dM, KEYS))
h = Rf["end_high"] > Rf["start_high"]
record("Reference-like: moves toward the truth", "§3.4, Fig. 3A", h, explain(h, dR, KEYS))
h = Rf["end_high"] > 0.7
record("Reference-like: ends close to the truth (P(high) > 0.7)", "§3.4, Fig. 3A", h, explain(h, dR, KEYS))
print(f"   persistence sweep: {time.time() - t0:.0f} s")

# ============================================================================ 2. DBT, and DBT with MBT (§5.2, §5.3)
_, _, _, aE = late(dE)
_, _, _, aE_dbt = late(dict(dE, regulate=onp.full(S, 0.6), g_access=onp.minimum(dE["g_access"], 0.3)))
po_mbt = onp.full(S, 0.37)
_, _, _, aE_mbt = late(dE, p_own=po_mbt)
_, _, _, aE_both = late(dict(dE, regulate=onp.full(S, 0.6), g_access=onp.minimum(dE["g_access"], 0.3)), p_own=po_mbt)
sm = lambda x: x[:, Action.SEND_MANY]
h = sm(aE_dbt) <= 0.75 * sm(aE)
record("DBT reduces Elin-like flooding by at least a quarter", "§5.2", h, explain(h, dE, KEYS))
h = sm(aE_both) < onp.minimum(sm(aE_dbt), sm(aE_mbt))
record("DBT and MBT together reduce Elin-like flooding more than either alone (first late reply; uptake of her own part fixed at 0.37)", "§5.3", h, explain(h, dE, KEYS))
h = (sm(aE) - sm(aE_mbt)) < (sm(aE_dbt) - sm(aE_both))
record("Her own part changes Elin-like flooding more once alarm is down", "not used in the main text", h, explain(h, dE, KEYS))
_, _, _, aM = late(dM)
_, _, _, aM_dbt = late(dict(dM, regulate=onp.full(S, 0.6), g_access=onp.minimum(dM["g_access"], 0.3)))
h = onp.abs(aM_dbt[:, Action.WITHDRAW] - aM[:, Action.WITHDRAW]) < 0.05
record("DBT leaves Mikael-like withdrawal nearly unchanged (< 0.05)", "§5.2", h, explain(h, dM, KEYS))
_, _, _, aE_gpm = late(dict(dE, w_close=0.5 * dE["w_close"], w_rej=0.5 * dE["w_rej"]))
h = sm(aE_gpm) <= 0.75 * sm(aE)
record("GPM: with half as much riding on the partner, Elin-like flooding falls by at least a quarter", "§5.5", h,
       explain(h, dE, KEYS))

# ============================================================================ 3. MBT order effect (§5.3)
ACC_ = lambda i, ah, ai, ax: np.array([ah, ai, ax])[i]

@jax.jit
def say_p(s, i, irritable, sht, shf, si, sx):
    p = np.array([np.where(irritable == 1, sht, shf), si, sx])[i]
    return np.where(s == 1, p, 1.0 - p)

@jax.jit
def refl_p(n, k, i, ah, ai, ax):
    return binom.pmf(k, n, np.array([ah, ai, ax])[i])

@memo
def mbt_sweep[s: Said, i: Irr, t: Intent](p_help, p_host, p_own, n_refl, k_acc, ah, ai, ax, sht, shf, si, sx):
    me: thinks[
        therapist: given(intent in Intent, wpp=intent_prior(intent, p_help, p_host)),
        therapist: given(irritable in Irr, wpp=own_prior(irritable, p_own)),
        therapist: chooses(say in Said, wpp=say_p(say, intent, irritable, sht, shf, si, sx))
    ]
    me: observes_event(wpp=refl_p(n_refl, k_acc, therapist.intent, ah, ai, ax))
    me: observes [therapist.say] is s
    me: knows(i, t)
    return me[E[(therapist.irritable == i) * (therapist.intent == t)]]

base = mbt_sweep(0.4, 0.3, 0.05, 12, 10, 0.8, 0.3, 0.5, 0.9, 0.05, 0.3, 0.8)
assert onp.allclose(onp.asarray(base), onp.asarray(mbt(0.4, 0.3, 0.05, 12, 10)), atol=1e-6), "MBT sweep model != memo"
SM = 500
md = dict(p_help=RNG.uniform(0.2, 0.7, SM), p_host=RNG.uniform(0.05, 0.4, SM), p_own=RNG.uniform(0.02, 0.3, SM),
          ah=RNG.uniform(0.6, 0.95, SM), ai=RNG.uniform(0.2, 0.5, SM), ax=RNG.uniform(0.3, 0.7, SM),
          sht=RNG.uniform(0.6, 0.95, SM), shf=RNG.uniform(0.01, 0.2, SM), si=RNG.uniform(0.1, 0.5, SM),
          sx=RNG.uniform(0.3, 0.95, SM))
MB = jax.jit(jax.vmap(lambda ph, px, po, n, k, ah, ai, ax, sht, shf, si, sx:
                      mbt_sweep(ph, px, po, n, k, ah, ai, ax, sht, shf, si, sx)[Said.YOUR_PART]))
args = [np.asarray(md[k]) for k in ("p_help", "p_host", "p_own")]
rest = [np.asarray(md[k]) for k in ("ah", "ai", "ax", "sht", "shf", "si", "sx")]
first = onp.asarray(MB(*args, np.zeros(SM), np.zeros(SM), *rest))
trust = onp.asarray(MB(*args, np.full(SM, 12.0), np.full(SM, 10.0), *rest))
own_f, own_t = first[:, Irr.YES].sum(1), trust[:, Irr.YES].sum(1)
host_f, host_t = first[:, :, Intent.HOSTILE].sum(1), trust[:, :, Intent.HOSTILE].sum(1)
MK = list(md)
h = host_f > md["p_host"]
record("MBT: raising her own part before trust makes the therapist look more hostile", "§3.4 (gate 4), Fig. 4A", h,
       explain(h, md, MK))
h = own_t > own_f
record("MBT: after trust is built, her own part is taken up more", "§3.4 (gate 4), Fig. 4A", h, explain(h, md, MK))
h = host_t < host_f
record("MBT: after trust is built, the rupture is smaller", "§3.4 (gate 4)", h, explain(h, md, MK))

# ============================================================================ 4. TFP frame x confrontation (§5.4)
def post_split(p0, th_s, th_w, n):
    ls = (n * onp.log(th_s)).sum(-1); lw = (n * onp.log(th_w)).sum(-1)
    return 1 / (1 + (1 - p0) / p0 * onp.exp(lw - ls))

m0 = onp.asarray(tfp(0.6, 20.0, 8.0, 12.0))[0]
assert abs(post_split(0.6, onp.asarray(SPLIT_ACT), onp.asarray(WHOLE_ACT), onp.array([20.0, 8.0, 12.0])) - m0) < 1e-6
ST, RT = 300, 100
sb = RNG.uniform(0.02, 0.15, ST)
th_s = onp.stack([(1 - sb) / 2, (1 - sb) / 2, sb], 1)
wb, wc = RNG.uniform(0.15, 0.45, ST), RNG.uniform(0.1, 0.3, ST)
th_w = onp.stack([1 - wb - wc, wc, wb], 1)
td = dict(split_both=sb, whole_both=wb, whole_cold=wc, see_no=RNG.uniform(0.1, 0.5, ST),
          see_yes=RNG.uniform(0.6, 0.95, ST), p0=RNG.uniform(0.3, 0.9, ST), leave_frame=RNG.uniform(0.0, 0.05, ST),
          leave_none=RNG.uniform(0.1, 0.3, ST))

def tfp_course_vec(confront, frame, seed):
    rng = onp.random.default_rng(seed)
    rep = lambda x: onp.repeat(x, RT, 0)
    p0, ths, thw = rep(td["p0"]), rep(th_s), rep(th_w)
    see = rep(td["see_yes"] if confront else td["see_no"]); lv = rep(td["leave_frame"] if frame else td["leave_none"])
    n = onp.zeros((len(p0), 3)); inside = onp.ones(len(p0), bool); ps = p0.copy()
    for _ in range(40):
        act = sample_rows(thw, rng.random(len(p0)))
        perc = onp.where((act == 2) & (rng.random(len(p0)) > see), 1, act)
        n[onp.arange(len(p0)), perc] += inside
        ps = post_split(p0, ths, thw, n)
        inside &= ~((perc == 1) & (rng.random(len(p0)) < lv * ps))
    return ps.reshape(-1, RT).mean(1)

frame_only, both = tfp_course_vec(False, True, 1), tfp_course_vec(True, True, 1)
TK = list(td)
h = frame_only > td["p0"]
record("TFP: a frame without confrontation strengthens the split", "§5.4, Fig. 4C", h, explain(h, td, TK))
h = both < td["p0"]
record("TFP: frame and confrontation reduce the split", "§5.4, Fig. 4C", h, explain(h, td, TK))
h = both < frame_only
record("TFP: confrontation adds to the frame", "§5.4", h, explain(h, td, TK))

# ============================================================================ 5. GPM: low stakes (§5.5)
def people_post(h0, n, k):
    lg = onp.log(h0) + k[:, None] * onp.log(onp.asarray(WARM_GIVEN_KIND))[None] + \
         (n - k)[:, None] * onp.log(1 - onp.asarray(WARM_GIVEN_KIND))[None]
    lg -= lg.max(1, keepdims=True); p = onp.exp(lg); return p / p.sum(1, keepdims=True)

assert onp.allclose(people_post(onp.array([[0.55, 0.35, 0.10]]), onp.array([30.0]), onp.array([18.0]))[0],
                    onp.asarray(people(0.55, 0.35, 0.10, 30.0, 18.0)), atol=1e-6)
gd = draw("Mikael", S)
gd["stakes"] = RNG.uniform(0.2, 0.5, S); gd["warm"] = RNG.uniform(0.5, 0.7, S)

def gpm_vec(stakes, seed):
    rng = onp.random.default_rng(seed)
    rep = lambda x: onp.repeat(x, R, 0)
    h0 = rep(gd["hyper"]); H = h0.copy(); n = onp.zeros(len(H)); k = onp.zeros(len(H))
    for _ in range(12):
        prior = H @ onp.asarray(BENEV_GIVEN_KIND)
        pb = onp.asarray(INI(*(np.asarray(prior[:, i]) for i in range(3)), np.asarray(rep(stakes * gd["w_close"])),
                             np.asarray(rep(stakes * gd["w_rej"])), np.asarray(rep(gd["bid_cost"])),
                             np.asarray(rep(gd["beta"]))))
        eng = rng.binomial(8, pb); n += eng; k += rng.binomial(eng, rep(gd["warm"])); H = people_post(h0, n, k)
    return n.reshape(-1, R).mean(1), (h0[:, 0] - H[:, 0]).reshape(-1, R).mean(1)

eng_low, drop_low = gpm_vec(gd["stakes"], 2)
eng_full, drop_full = gpm_vec(onp.ones(S), 2)
GK = SCALED + ["hyper", "stakes", "warm"]
h = eng_low > eng_full
record("GPM: the same contacts are taken up more at low stakes", "§5.5", h, explain(h, gd, GK))
h = drop_low > drop_full
record("GPM: low stakes move the belief about people more", "§5.5", h, explain(h, gd, GK))

# ============================================================================ 6. schema therapy: the ceiling (§5.6)
def one_person_post(h0, m, pw, n, k):
    bk = onp.asarray(BENEV_GIVEN_KIND); wt = onp.asarray(WARMTH)
    lb = binom.logpmf(k[:, None], n[:, None], wt[None])                       # [S, b]
    lj = binom.logpmf(k, n, pw)                                               # [S]
    real = onp.log((bk[None] * onp.exp(lb - lb.max(1, keepdims=True))[:, None, :]).sum(2)) + lb.max(1)[:, None]
    lg = onp.log(h0) + onp.logaddexp(onp.log(m)[:, None] + real, onp.log(1 - m)[:, None] + lj[:, None])
    lg -= lg.max(1, keepdims=True); p = onp.exp(lg); return p / p.sum(1, keepdims=True)

h0b = onp.array([[0.55, 0.35, 0.10]])
assert onp.allclose(one_person_post(h0b, onp.array([0.9]), 0.9, onp.array([20.0]), onp.array([19.0]))[0],
                    onp.asarray(reparent(0.55, 0.35, 0.10, 0.9, 0.9, 20.0, 19.0)), atol=1e-5)
SS = 500
sd = dict(hyper=RNG.dirichlet([1, 1, 1], SS), m_real=RNG.uniform(0.5, 1.0, SS), prof_warm=RNG.uniform(0.7, 0.95, SS))
f = lambda n, frac=0.95, m=None: one_person_post(sd["hyper"], sd["m_real"] if m is None else m, sd["prof_warm"],
                                                 onp.full(SS, float(n)), onp.full(SS, round(frac * n)))
shift = lambda post: sd["hyper"][:, 0] - post[:, 0]
s20, s200, s2000 = shift(f(20)), shift(f(200)), shift(f(2000))
bound = sd["hyper"][:, 0] - sd["hyper"][:, 0] * onp.asarray(BENEV_GIVEN_KIND)[0, 2] / \
        (sd["hyper"] @ onp.asarray(BENEV_GIVEN_KIND)[:, 2])
SK = list(sd)
h = onp.abs(s200 - s20) < 0.02
record("Schema therapy: 200 sessions move the belief about people no more than 20 (within 0.02)", "§3.4 (gate 5)", h, explain(h, sd, SK))
h = s2000 <= bound + 1e-6
record("Schema therapy: no number of sessions moves it past one person's worth", "§3.4 (gate 5), Fig. 4B", h, explain(h, sd, SK))
h = (shift(f(20, m=onp.full(SS, 0.9))) > shift(f(20, m=onp.full(SS, 0.5)))) & \
    (shift(f(20, m=onp.full(SS, 0.5))) > shift(f(20, m=onp.full(SS, 0.1))))
record("Schema therapy: the move grows with how 'real' the therapist seems", "§3.4 (gate 4)", h, explain(h, sd, SK))

# ============================================================================ write
lines = ["# Robustness sweep (generated by robustness.py)", "",
         f"Each result is re-tested in randomly drawn settings ({S} draws x {R} runs for the loops; {SM} for MBT; "
         f"{ST} x {RT} for TFP; {SS} for schema therapy). Continuous settings are multiplied by a factor drawn "
         "uniformly from 0.5 to 1.5 around the persona values; beliefs about people in general are drawn from a "
         "Dirichlet around the persona's; the MBT, TFP and schema-therapy constants are drawn from the ranges in "
         "robustness.py. Each closed-form likelihood is checked against the memo model at the base settings.", "",
         "| Result | Where | Holds in | Where it fails |", "|---|---|---|---|"]
lines += [f"| {c} | {w} | {p} | {n or '—'} |" for c, w, p, n in ROWS]
lines += ["", f"_Run time {time.time() - t0:.0f} s._"]
Path(__file__).with_name("robustness.md").write_text("\n".join(lines) + "\n")
tex = ["% Generated by robustness.py (bayesian-pd-model). Do not edit by hand.",
       r"{\footnotesize\begin{xltabular}{\linewidth}{@{}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{2.2cm}"
       r"r>{\raggedright\arraybackslash}p{5.2cm}@{}}\toprule",
       r"\textbf{Result} & \textbf{Where} & \textbf{Holds in} & \textbf{Where it fails} \\ \midrule"]
esc = lambda s: (s.replace("%", r"\%").replace("_", r"\_").replace("§", r"\S ").replace("<", r"$<$")
                 .replace(">", r"$>$"))
tex += [f"{esc(c)} & {esc(w)} & {esc(p)} & {esc(n) if n else '---'} \\\\" for c, w, p, n in ROWS]
tex += [r"\bottomrule\end{xltabular}}"]
out = Path(ARGS.paper) / "supplement"; out.mkdir(parents=True, exist_ok=True)
(out / "robustness.tex").write_text("\n".join(tex) + "\n")
print(f"done in {time.time() - t0:.0f} s")
