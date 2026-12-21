"""The self side: showing oneself, and what a response then says about oneself (the rewritten paper's Section 4.2).

Every response from another person is evidence about two things at once: what they are like (their goodwill) and what
I am like (whether I am acceptable when seen as I am). The person holds one joint belief over both and updates it from
the same response. What the response can say about the self depends on what was shown:

  NONE   not reaching out: nothing to observe
  FRONT  reaching out behind a front (pleasing, competent, guarded): the response is to the front, so it is evidence
         about the other's goodwill and says nothing about the self
  OPEN   reaching out with the need shown: the response is to the person as they are, so it is evidence about both

A front halves what is gained and what is risked. If I believe I am unacceptable, a front is the sensible choice with
people of goodwill, and withdrawal with people of little goodwill; either way no evidence about the self arrives. This
is the sampling gate applied to the self.

One operation is illustrated: a therapist who sometimes sees the need behind the front, names it accurately, and meets
it. Being seen is something the person observes; it is not a belief set from outside. The illustration then asks what
carries over to a new relationship: the belief about oneself does (the self is the same in every relationship), while
one kind person is one observation of what people are like.

All values are hand-set to illustrate; a sweep tests the qualitative results across wide ranges.

Run from this folder:  python self_model.py      (writes self_model.md and out/self_data.tex)
"""
import time
from enum import IntEnum
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as np
from memo import memo
from core import Benev, Resp, WARMTH, benev_prior, prior_from_hyper, PERSONAS, persona

t0 = time.time()
OUT = Path(__file__).with_name("out"); OUT.mkdir(exist_ok=True)


class Worth(IntEnum):     # am I acceptable when seen as I am?
    LOW = 0
    HIGH = 1

class Show(IntEnum):
    NONE = 0
    FRONT = 1
    OPEN = 2


SELF = dict(a_low=0.3,    # if I am unacceptable, how much of a person's warmth survives their seeing me as I am
            front=0.5)    # the share of closeness, and of rejection, that reaches a person behind a front

@jax.jit
def worth_prior_given(s, b, sL, sM, sH):
    """The belief about oneself, held jointly with the belief about the other's goodwill: s_b = P(I am acceptable |
    their goodwill is b). Equal values mean the two beliefs are independent (as with a new person)."""
    q = np.array([sL, sM, sH])[b]
    return np.where(s == 1, q, 1.0 - q)

@jax.jit
def show_resp(resp, b, s, d, a_low):
    """How the other responds. To a front: by their goodwill alone. To the person as they are: by their goodwill and by
    whether the person is acceptable."""
    acc = np.where(s == 1, 1.0, a_low)
    pw = WARMTH[b] * np.where(d == 2, acc, 1.0)
    p = np.array([pw, 1.0 - pw, 0.0])[resp]
    return np.where(d == 0, 1.0 * (resp == 2), p)

@jax.jit
def show_payoff(d, resp, w_close, w_rej, front):
    return np.array([0.0, front, 1.0])[d] * np.array([w_close, -w_rej, 0.0])[resp]


@memo
def show[x: Show](pL, pM, pH, sL, sM, sH, a_low, w_close, w_rej, front, beta):
    """Do I reach out, and if so, do I show the need or a front? (expected utility, softmax)"""
    me: thinks[
        other: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH)),
        other: given(worth in Worth, wpp=worth_prior_given(worth, benev, sL, sM, sH))
    ]
    me: wants(u=show_payoff(d, other.resp, w_close, w_rej, front))
    me: chooses(d in Show, wpp=exp(beta * EU[u]))
    me: thinks[
        other: knows(d),
        other: chooses(resp in Resp, wpp=show_resp(resp, benev, worth, d, a_low))
    ]
    return Pr[me.d == x]


@memo
def learn_self[r: Resp, b: Benev, s: Worth](d, pL, pM, pH, sL, sM, sH, a_low):
    """After showing d and the other's response r: what do I believe, jointly, about their goodwill and about myself?"""
    me: thinks[
        other: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH)),
        other: given(worth in Worth, wpp=worth_prior_given(worth, benev, sL, sM, sH)),
        other: chooses(resp in Resp, wpp=show_resp(resp, benev, worth, d, a_low))
    ]
    me: observes [other.resp] is r
    me: knows(b, s)
    return me[Pr[other.benev == b and other.worth == s]]


SHOW = jax.jit(jax.vmap(lambda pL, pM, pH, sL, sM, sH, a_low, wc, wr, fr, be: show(pL, pM, pH, sL, sM, sH, a_low, wc,
                                                                                wr, fr, be)))
LEARN = jax.jit(jax.vmap(lambda d, pL, pM, pH, sL, sM, sH, a_low: learn_self(d, pL, pM, pH, sL, sM, sH, a_low)))


def worth_given_benev(J):
    B = J.sum(2)
    return onp.where(B > 0, J[:, :, 1] / onp.where(B > 0, B, 1.0), 0.5)


def course(prior, sigma, w_close, w_rej, beta, seen, a_low=SELF["a_low"], front=SELF["front"], T=40, N=400, seed=3,
           true_benev=Benev.HIGH, true_worth=1):
    """T meetings with one person (in truth: high goodwill; and the person is in truth acceptable). `seen`: the
    probability that, when the person shows a front, the other sees the need behind it, names it and responds to it
    (the person observes that they were seen). All arguments may be arrays over runs. Returns the mean beliefs."""
    rng = onp.random.default_rng(seed)
    bc = lambda x: onp.broadcast_to(onp.asarray(x, dtype=float), (N,))
    prior = onp.broadcast_to(onp.asarray(prior, dtype=float), (N, 3))
    sigma, w_close, w_rej, beta, seen, a_low, front = map(bc, (sigma, w_close, w_rej, beta, seen, a_low, front))
    J = prior[:, :, None] * onp.stack([1 - sigma, sigma], 1)[:, None, :]      # joint belief over (goodwill, worth)
    n_open = onp.zeros(N); n_seen = onp.zeros(N); first = None; trace = []
    acc_true = onp.where(true_worth == 1, 1.0, a_low)
    for t in range(T):
        B, Q = J.sum(2), worth_given_benev(J)
        args = [np.asarray(x) for x in (B[:, 0], B[:, 1], B[:, 2], Q[:, 0], Q[:, 1], Q[:, 2], a_low)]
        pd = onp.asarray(SHOW(*args, *(np.asarray(x) for x in (w_close, w_rej, front, beta))))
        if first is None: first = pd.mean(0)
        trace.append((t, B[:, 2].mean(), J[:, :, 1].sum(1).mean(), pd[:, 2].mean()))
        d = (rng.random(N)[:, None] > onp.cumsum(pd, 1)).sum(1).clip(0, 2)
        was_seen = (d == Show.FRONT) & (rng.random(N) < seen)            # the need behind the front is seen
        d_eff = onp.where(was_seen, Show.OPEN, d)                          # what the response is a response to
        pw = float(WARMTH[int(true_benev)]) * onp.where(d_eff == Show.OPEN, acc_true, 1.0)
        resp = onp.where(d_eff == Show.NONE, Resp.NONE, onp.where(rng.random(N) < pw, Resp.WARM, Resp.COLD))
        Lr = onp.asarray(LEARN(np.asarray(d_eff), *args))                 # [N, resp, b, s]
        J = onp.where((d_eff != Show.NONE)[:, None, None], Lr[onp.arange(N), resp], J)
        n_open += d == Show.OPEN; n_seen += was_seen
    B = J.sum(2)
    trace.append((T, B[:, 2].mean(), J[:, :, 1].sum(1).mean(), pd[:, 2].mean()))
    return dict(worth=J[:, :, 1].sum(1), high=B[:, 2], first=first, last=pd.mean(0), n_open=n_open, n_seen=n_seen,
                last_runs=pd, trace=trace)


def choice(prior, sigma, w_close, w_rej, beta=4.0):
    a = [np.asarray([float(x)]) for x in (*prior, sigma, sigma, sigma, SELF["a_low"], w_close, w_rej, SELF["front"], beta)]
    return onp.asarray(SHOW(*a))[0]


fm = lambda p: " / ".join(f"{float(x):.2f}" for x in p)
L = ["# The self side (generated by self_model.py; hand-set settings, not fitted)", "",
     "Settings: if the person is unacceptable, a share a_low = 0.3 of the other's warmth survives being seen; a front "
     "halves what is gained and what is risked. In truth the person is acceptable and the other has high goodwill.", ""]

# ---------------------------------------------------------------------------- 1. who withdraws, who fronts, who shows
L += ["## 1. Reaching out: not at all / behind a front / with the need shown", "",
      "Stakes as for Mikael (closeness 1.0, rejection 1.5). Rows: the belief about the other's goodwill.", "",
      "| Belief about the other (P(LOW / MID / HIGH)) | P(I am acceptable) = 0.2 | 0.5 | 0.8 |", "|---|---|---|---|"]
PRI = {"a stranger, people seen as harsh (Mikael)": onp.asarray(persona("Mikael")["prior"]),
       "a stranger, people seen as benign (reference)": onp.asarray(prior_from_hyper(PERSONAS["reference"]["hyper"])),
       "someone known to have high goodwill": onp.array([0.02, 0.08, 0.90])}
for lab, pr in PRI.items():
    L.append(f"| {lab} ({fm(pr)}) | " + " | ".join(fm(choice(pr, s, 1.0, 1.5)) for s in (0.2, 0.5, 0.8)) + " |")
print("\n".join(L[-5:]))

# ---------------------------------------------------------------------------- 2. what one response says about the self
L += ["", "## 2. What one response says about oneself", "",
      "Belief that one is acceptable after a single response, starting from 0.5, by what was shown and by what the "
      "person believed about the other's goodwill beforehand.", "",
      "| Belief about the other beforehand | front, warm | front, cold | shown, warm | shown, cold |", "|---|---|---|---|---|"]
SEEN = {"idealized (P(HIGH) = 0.9)": onp.array([0.02, 0.08, 0.90]), "uncertain (0.33 each)": onp.ones(3) / 3,
        "devalued (P(LOW) = 0.9)": onp.array([0.90, 0.08, 0.02])}
ONE = {}
for lab, pr in SEEN.items():
    row = []
    for d in (Show.FRONT, Show.OPEN):
        Lr = onp.asarray(LEARN(np.asarray([int(d)]), *(np.asarray([float(x)]) for x in (*pr, 0.5, 0.5, 0.5, SELF["a_low"]))))[0]
        for r in (Resp.WARM, Resp.COLD):
            row.append(float(Lr[r][:, 1].sum())); ONE[(lab, int(d), int(r))] = row[-1]
    L.append(f"| {lab} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
print("\n".join(L[-4:]))

# ---------------------------------------------------------------------------- 3. forty sessions
p = persona("Mikael")
SIG = 0.2
conds = [("the therapist responds to what is shown", 0.0), ("the therapist also sees and meets the need behind the front (3 times in 10 when a front is shown)", 0.3)]
L += ["", "## 3. Forty sessions with a therapist who has high goodwill (Mikael; P(I am acceptable) = 0.2 at the start)", "",
      "| Condition | P(not at all / front / shown), first session | P(therapist HIGH) end | P(I am acceptable) end | "
      "times shown by choice | times seen behind the front | P(not at all / front / shown), last session |",
      "|---|---|---|---|---|---|---|"]
C = {}
for lab, seen in conds:
    c = course(p["prior"], SIG, p["w_close"], p["w_rej"], p["beta"], seen)
    C[lab] = c
    L.append(f"| {lab} | {fm(c['first'])} | {c['high'].mean():.2f} | {c['worth'].mean():.2f} | {c['n_open'].mean():.1f} | "
             f"{c['n_seen'].mean():.1f} | {fm(c['last'])} |")
L += ["", "Share of runs in which the belief about oneself is still below 0.3 after 40 sessions: " +
      "; ".join(f"{lab}: {(C[lab]['worth'] < 0.3).mean():.2f}" for lab, _ in conds) +
      ". Share in which it is above 0.7: " + "; ".join(f"{lab}: {(C[lab]['worth'] > 0.7).mean():.2f}" for lab, _ in conds) + ".",
      "", "After 10 sessions: " + "; ".join(
          f"{lab}: P(therapist HIGH) {C[lab]['trace'][10][1]:.2f}, P(I am acceptable) {C[lab]['trace'][10][2]:.2f}" for lab, _ in conds) + "."]
print("\n".join(L[-4:]))
with open(OUT / "self_data.tex", "w") as f:
    f.write("% generated by self_model.py: per-session means, 400 runs (Mikael, P(I am acceptable) = 0.2 at the start)\n")
    for key, (lab, _) in zip(("shown", "seen"), conds):
        tr = C[lab]["trace"]
        f.write(f"\\def\\self{key}high{{" + " ".join(f"({t},{h:.3f})" for t, h, w, o in tr) + "}\n")
        f.write(f"\\def\\self{key}worth{{" + " ".join(f"({t},{w:.3f})" for t, h, w, o in tr) + "}\n")

# ---------------------------------------------------------------------------- 4. what carries over to a new person
L += ["", "## 4. What carries over to a new person (Mikael)", "",
      "The belief about oneself is carried whole: the self is the same in every relationship. The belief about people "
      "in general moves by at most one person's worth (treatments.reparent with the therapist probably real, 0.9, as in "
      "run_v4.py). That the belief about oneself carries over whole is an assumption of the model, not a result. "
      "Reaching out to a new person, at Mikael's stakes:", "",
      "| After | P(I am acceptable) | P(new person LOW / MID / HIGH) | P(not at all / front / shown) |", "|---|---|---|---|"]
from treatments import reparent
h1 = onp.asarray(reparent(*[float(x) for x in p["hyper"]], 0.9, 0.9, 20.0, 19.0))     # as in run_v4.py
new_prior = onp.asarray(prior_from_hyper(h1))
rowsN = [("no therapy", SIG, onp.asarray(p["prior"])),
         ("therapy, responding to what is shown", float(C[conds[0][0]]["worth"].mean()), new_prior),
         ("therapy, the need seen and met", float(C[conds[1][0]]["worth"].mean()), new_prior),
         ("the same change in the belief about oneself, but none in the belief about people", float(C[conds[1][0]]["worth"].mean()), onp.asarray(p["prior"])),
         ("the same change in the belief about people, but none in the belief about oneself", SIG, new_prior)]
NEW = {}
for lab, s, pr in rowsN:
    ch = choice(pr, s, p["w_close"], p["w_rej"], p["beta"]); NEW[lab] = ch
    L.append(f"| {lab} | {s:.2f} | {fm(pr)} | {fm(ch)} |")
print("\n".join(L[-4:]))

# ---------------------------------------------------------------------------- 5. sweep
S = 500
rng = onp.random.default_rng(2028)
sw = dict(sigma=rng.uniform(0.05, 0.35, S), a_low=rng.uniform(0.1, 0.6, S), front=rng.uniform(0.3, 0.8, S),
          w_close=p["w_close"] * rng.uniform(0.5, 1.5, S), w_rej=p["w_rej"] * rng.uniform(0.5, 1.5, S),
          beta=p["beta"] * rng.uniform(0.5, 1.5, S), seen=rng.uniform(0.15, 0.5, S))
hyp = rng.dirichlet(20 * onp.asarray(p["hyper"]) + 0.5, S)
from core import BENEV_GIVEN_KIND
pri = hyp @ onp.asarray(BENEV_GIVEN_KIND)
REP = 40
rep = lambda x: onp.repeat(x, REP, 0)
kw = dict(prior=rep(pri), sigma=rep(sw["sigma"]), w_close=rep(sw["w_close"]), w_rej=rep(sw["w_rej"]),
          beta=rep(sw["beta"]), a_low=rep(sw["a_low"]), front=rep(sw["front"]), N=S * REP)
c0 = course(seen=0.0, **kw); c1 = course(seen=rep(sw["seen"]), **kw)
per = lambda x: x.reshape(S, REP).mean(1)
w0, w1, g0 = per(c0["worth"]), per(c1["worth"]), per(c0["high"])
rows = []
def rec(claim, holds):
    rows.append((claim, f"{100 * holds.mean():.0f}%")); print(f"{100 * holds.mean():5.1f}%  {claim}")
rec("Responding to what is shown: the belief about the therapist rises (P(HIGH) by more than 0.2)", g0 - pri[:, 2] > 0.2)
rec("Responding to what is shown: the belief about oneself moves less than the belief about the therapist",
    (w0 - sw["sigma"]) < (g0 - pri[:, 2]))
rec("Responding to what is shown: the belief about oneself ends below 0.5", w0 < 0.5)
rec("The need seen and met: the belief about oneself ends higher than without", w1 > w0)
rec("The need seen and met: the belief about oneself ends above 0.5", w1 > 0.5)
rec("The need seen and met: the person shows the need by choice more often at the end than without",
    per(c1["last_runs"][:, 2]) > per(c0["last_runs"][:, 2]))
L += ["", "## 5. Sweep (500 draws x 40 runs: P(acceptable) at the start 0.05-0.35; a_low 0.1-0.6; front 0.3-0.8; "
      "stakes and beta x 0.5-1.5; P(seen) 0.15-0.5; belief about people drawn around Mikael's)", "",
      f"Median P(I am acceptable) after 40 sessions: {onp.median(w0):.2f} when the therapist responds to what is shown, "
      f"{onp.median(w1):.2f} when the need is also seen and met.", "", "| Result | Holds in |", "|---|---|"] + \
     [f"| {c} | {q} |" for c, q in rows]
L += ["", f"_Run time {time.time() - t0:.0f} s._"]
Path(__file__).with_name("self_model.md").write_text("\n".join(L) + "\n")
print(f"run time {time.time() - t0:.0f} s")
