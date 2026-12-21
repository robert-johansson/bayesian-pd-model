"""Formulation as inference: can a person's settings be told apart, and from what? (the rewritten paper's Section 6.1)

A formulation is an inference from what a person does and says to the settings that produce it. This script asks, within
the model, how far that inference can go, and what it needs. It is a check of the model's own logic (identifiability on
a grid of simulated people); it says nothing yet about real patients.

1. A population of simulated people: every combination of two levels of ten settings (1,024 people).
2. What can be observed of each. The RECORD is what the person does and says in ordinary episodes: whether they reach
   out, what they do after a late reply, and how they read it at the time. The PROBES ask what changes when one thing
   changes: the reading when calm, the reading when other explanations are offered, the action when calm, what is
   expected of a new person, whether one's own part is considered, and what happens when a helper raises one's own
   part before there is any rapport. memo gives the exact probability of every outcome for every simulated person.
3. Which gate matters. For each simulated person the across-periods loop is run as they are and with one gate opened
   (reading: thinking not cut short by alarm; sampling: kept in contact; evoking: own part known), as in gates.py.
   Only these three gates are in the loop, so the choice is among three. The gain in the belief
   that the partner has high goodwill (the truth) says which opening helps that person most.
4. An ideal observer (Bayes' rule over the 1,024 people, uniform prior) sees simulated observations and infers the
   settings, and from them the gate to open. We compare the record alone, twice as much record, and the record with
   the probes.

Run from this folder:  python formulation.py      (writes formulation.md and out/formulation_data.tex; about 2 min)
"""
import itertools
import time
from pathlib import Path
import numpy as onp
import jax
import jax.numpy as np
from core import persona, Benev, Reply, Action, BENEV_GIVEN_KIND
from treatments import mbt, Said, Irr, Intent
import sweeplib as SW

t0 = time.time()
OUT = Path(__file__).with_name("out"); OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------- 1. the simulated population
LEVELS = {   # name: (label, low/benign level, high level)
    "hazard":    ("how fast a loss is believed to come", 0.3, 1.0),
    "w_close":   ("how much rides on the relationship", 1.0, 2.0),
    "w_rej":     ("the cost of rejection", 0.8, 1.6),
    "hyper":     ("belief about people in general (benign, harsh)", (0.10, 0.40, 0.50), (0.55, 0.35, 0.10)),
    "psi_split": ("a split model of people", 0.0, 0.6),
    "p_own":     ("one's own part considered (often, rarely)", 0.5, 0.05),
    "g_access":  ("asking clearly lost under alarm", 0.0, 1.5),
    "v_learn":   ("the value of understanding (high, low)", 1.0, 0.3),
    "t_many":    ("many messages believed to bring an answer soonest", 0.6, 0.1),
    "trust":     ("trust in helpers (trusting, suspicious)", (0.7, 0.05), (0.4, 0.3)),
}
NAMES = list(LEVELS)
G = len(NAMES)
GRID = onp.array(list(itertools.product((0, 1), repeat=G)))          # [1024, 10], 0 = first level, 1 = second
NP = GRID.shape[0]

def build():
    ref = persona("reference")          # every setting not varied is held at the reference persona's value
    d = {k: onp.full(NP, float(ref[k])) for k in SW.SCALED + ["r_ask", "regulate", "withdraw_periods"]}
    d["psi_bad"] = onp.full(NP, 0.5)
    for j, name in enumerate(NAMES):
        lo, hi = LEVELS[name][1], LEVELS[name][2]
        col = onp.where(GRID[:, j][:, None] == 1, onp.atleast_1d(onp.asarray(hi, float))[None],
                        onp.atleast_1d(onp.asarray(lo, float))[None])
        d[name] = col[:, 0] if col.shape[1] == 1 else col
    d["prior"] = SW.make_prior(d["psi_split"], d["psi_bad"], d["hyper"])
    return d

D = build()

# ---------------------------------------------------------------------------- 2. what can be observed (exact)
def read_low(d, pk):
    """P(the person reads a late reply as low goodwill), mixing over how many explanations they consider."""
    n = d["prior"].shape[0]
    pL, pM, pH = (np.asarray(d["prior"][:, i]) for i in range(3))
    by_k = onp.stack([onp.asarray(SW.BEL(np.full(n, k), pL, pM, pH))[:, Reply.LATER, Benev.LOW] for k in range(3)], 1)
    return (pk * by_k).sum(1), by_k

al, pk, pa_k, acts = SW.late(D)
calm = dict(D, regulate=onp.ones(NP))
_, pk_c, _, acts_c = SW.late(calm)
pL, pM, pH = (np.asarray(D["prior"][:, i]) for i in range(3))
p_bid = onp.asarray(SW.INI(pL, pM, pH, *(np.asarray(D[k]) for k in ("w_close", "w_rej", "bid_cost", "beta"))))
read_now, by_k = read_low(D, pk)
read_calm, _ = read_low(D, pk_c)
read_prompt = by_k[:, 2]
MB = jax.jit(jax.vmap(lambda ph, px, po: mbt(ph, px, po, 0.0, 0.0)[Said.YOUR_PART]))      # [n, Irr, Intent]
joint = onp.asarray(MB(np.asarray(D["trust"][:, 0]), np.asarray(D["trust"][:, 1]), np.asarray(D["p_own"])))
hostile = joint[:, :, Intent.HOSTILE]
helper = onp.stack([joint[:, Irr.YES].sum(1) - hostile[:, Irr.YES], hostile[:, Irr.YES],
                    joint[:, Irr.NO].sum(1) - hostile[:, Irr.NO], hostile[:, Irr.NO]], 1)
bern = lambda p: onp.stack([p, 1 - p], 1)
from scipy.stats import norm
RATING_SD = 0.15          # noise in a report on a 0-10 scale: 1.5 scale points
EDGES = onp.concatenate([[-onp.inf], (onp.arange(1, 11) - 0.5) / 10, [onp.inf]])       # 11 response categories

def rated(values, weights=None):
    """A belief reported on a 0-10 scale with rating noise. `values` [NP] or [NP, m] with mixture `weights` [NP, m]
    (the belief the person holds depends on how many explanations they considered in that episode)."""
    v = onp.asarray(values); v = v[:, None] if v.ndim == 1 else v
    w = onp.ones_like(v) if weights is None else onp.asarray(weights)
    cdf = norm.cdf((EDGES[None, None, :] - v[:, :, None]) / RATING_SD)                  # [NP, m, 12]
    return (w[:, :, None] * onp.diff(cdf, axis=2)).sum(1)

def observations(graded):
    """Every kind of observation, with the exact probability of each outcome for each simulated person. Readings and
    one's own part are reported either as a yes or no (a draw from the belief) or on a 0-10 scale (graded)."""
    if graded:
        r_now, r_calm, r_prompt, r_own = rated(by_k, pk), rated(by_k, pk_c), rated(by_k[:, 2]), rated(D["p_own"])
    else:
        r_now, r_calm, r_prompt, r_own = bern(read_now), bern(read_calm), bern(read_prompt), bern(D["p_own"])
    obs = {   # name: (label, kind, outcome probabilities [NP, outcomes])
        "reach":   ("reaches out, or not", "record", bern(p_bid)),
        "act":     ("what they do after a late reply", "record", acts),
        "read":    ("how they read the late reply at the time", "record", r_now),
        "calm":    ("the reading when calm", "probe", r_calm),
        "prompt":  ("the reading when other explanations are offered", "probe", r_prompt),
        "actcalm": ("what they do when calm", "probe", acts_c),
        "expect":  ("what they expect of a new person", "probe", D["prior"]),
        "own":     ("whether their own part is considered", "probe", r_own),
        "helper":  ("a helper raises their own part before any rapport: taken up? seen as hostile?", "probe", helper),
    }
    for k, (_, _, P) in obs.items():
        assert onp.allclose(P.sum(1), 1, atol=1e-5), k
    return obs

OBS = observations(graded=True)
ONAMES = list(OBS)

# ---------------------------------------------------------------------------- 3. which gate matters, for each person
SW.R = 60
base = SW.loop(D, seed=11)
gain = onp.stack([SW.loop(dict(D, t_think=onp.zeros(NP)), seed=11)["end_high"] - base["end_high"],
                  SW.loop(D, force_contact=True, seed=11)["end_high"] - base["end_high"],
                  SW.loop(dict(D, p_own=onp.full(NP, 0.9)), seed=11)["end_high"] - base["end_high"]], 1)   # [NP, 3]
GATES = ["reading", "sampling", "evoking"]
best = gain.argmax(1)
clear = (onp.sort(gain, 1)[:, -1] - onp.sort(gain, 1)[:, -2] > 0.05) & (gain.max(1) > 0.05)
print(f"loops done: {time.time() - t0:.0f} s; gate that helps most: " +
      ", ".join(f"{g} {100 * (best == i).mean():.0f}%" for i, g in enumerate(GATES)) +
      f"; clear cases {100 * clear.mean():.0f}%")

# ---------------------------------------------------------------------------- 4. information in one observation
def mutual_information(P, x):
    """Bits of information one outcome carries about a binary setting x, the other settings unknown (uniform)."""
    h = lambda p: -(p * onp.log2(onp.clip(p, 1e-12, 1))).sum(-1)
    w1 = x.mean()
    return h(P.mean(0)) - ((1 - w1) * h(P[x == 0].mean(0)) + w1 * h(P[x == 1].mean(0)))

MI = onp.array([[mutual_information(OBS[o][2], GRID[:, j]) for j in range(G)] for o in ONAMES])      # [obs, setting]
MI_gate = onp.array([[mutual_information(OBS[o][2][clear], (best[clear] == i).astype(int)) for i in range(3)] for o in ONAMES])

# ---------------------------------------------------------------------------- 5. the ideal observer
rng = onp.random.default_rng(2029)
DESIGNS = {
    "the record (10 episodes of each kind)": dict(reach=10, act=10, read=10),
    "twice the record (20 of each)": dict(reach=20, act=20, read=20),
    "the record and the probes (3 answers each; the helper probe once)":
        dict(reach=10, act=10, read=10, calm=3, prompt=3, actcalm=3, expect=3, own=3, helper=1),
}
REPS = 20

def simulate_and_infer(design):
    ll = onp.zeros((NP * REPS, NP))
    for o, n in design.items():
        P = OBS[o][2]
        counts = onp.stack([rng.multinomial(n, P[i] / P[i].sum(), size=REPS) for i in range(NP)]).reshape(NP * REPS, -1)
        ll += counts @ onp.log(onp.clip(P, 1e-9, 1)).T
    post = onp.exp(ll - ll.max(1, keepdims=True)); post /= post.sum(1, keepdims=True)                 # [NP*REPS, NP]
    true = onp.repeat(onp.arange(NP), REPS)
    rec = onp.array([(post @ (GRID[:, j] == 1) * (GRID[true, j] == 1) + post @ (GRID[:, j] == 0) * (GRID[true, j] == 0)).mean()
                     for j in range(G)])                                       # mean posterior on the true level
    exp_gain = post @ gain                                                     # expected gain from opening each gate
    pick = exp_gain.argmax(1)
    got = gain[true, pick]
    return dict(rec=rec, exact=post[onp.arange(NP * REPS), true].mean(),
                gate_acc=(pick == best[true])[clear[true]].mean(),
                share=got.sum() / gain[true].max(1).sum(),
                regret=(gain[true].max(1) - got).mean())

RESULT = {name: simulate_and_infer(des) for name, des in DESIGNS.items()}
OBS_GRADED = OBS
OBS = observations(graded=False)                 # sensitivity: every report a yes or no
RESULT_YN = {name: simulate_and_infer(des) for name, des in DESIGNS.items()}
MI_YN = onp.array([[mutual_information(OBS[o][2], GRID[:, j]) for j in range(G)] for o in ONAMES])
OBS = OBS_GRADED
# reference points for the choice of gate: knowing nothing (the gate that is best on average), and knowing everything
avg_pick = gain.mean(0).argmax()
blind = dict(gate_acc=(best[clear] == avg_pick).mean(), share=gain[:, avg_pick].sum() / gain.max(1).sum())

# ---------------------------------------------------------------------------- output
L = ["# Formulation as inference (generated by formulation.py; a check of the model's own logic, not patient data)", "",
     f"A population of {NP} simulated people: every combination of two levels of ten settings.", "",
     "| Setting | Levels |", "|---|---|"] + [f"| {LEVELS[n][0]} (`{n}`) | {LEVELS[n][1]}; {LEVELS[n][2]} |" for n in NAMES]
L += ["", "## 1. Which gate matters most, across the population", "",
      "Gain in the belief that the partner has high goodwill after 40 periods (the truth) from opening one gate "
      f"(60 runs per person). Mean gain: " + ", ".join(f"{g} {gain[:, i].mean():+.2f}" for i, g in enumerate(GATES)) +
      ". The gate that helps most: " + ", ".join(f"{g} in {100 * (best == i).mean():.0f}%" for i, g in enumerate(GATES)) +
      f" of people; in {100 * clear.mean():.0f}% the best gate is clear (it gains more than 0.05, and at least 0.05 more than the next).", ""]
SHORT = {"reach": "reaches out", "act": "action", "read": "reading at the time", "calm": "reading when calm",
         "prompt": "reading when prompted", "actcalm": "action when calm", "expect": "expects of a new person",
         "own": "own part", "helper": "helper raises own part"}
L += ["## 2. What one observation says about each setting (bits; exact; the other settings unknown)", "",
      "Readings and one's own part are reported on a 0-10 scale with rating noise of 1.5 points; reaching out, actions, "
      "expectations of a new person and the helper probe are categorical. The first three columns are the record; the "
      "others are probes. A dot means less than 0.005 bits.", "",
      "| Setting | " + " | ".join(SHORT[o] for o in ONAMES) + " |", "|---|" + "---|" * len(ONAMES)]
for j, n in enumerate(NAMES):
    L.append(f"| {LEVELS[n][0]} | " + " | ".join(f"{MI[i, j]:.2f}" if MI[i, j] >= 0.005 else "·" for i in range(len(ONAMES))) + " |")
L += ["", "What one observation says about which gate helps most (bits; clear cases only):", "",
      "| Gate | " + " | ".join(SHORT[o] for o in ONAMES) + " |", "|---|" + "---|" * len(ONAMES)]
for g, gname in enumerate(GATES):
    L.append(f"| {gname} | " + " | ".join(f"{MI_gate[i, g]:.2f}" for i in range(len(ONAMES))) + " |")
L += ["", "## 3. An ideal observer infers the settings, and the gate to open", "",
      f"{REPS} simulated sets of observations per person. Recovery: the mean probability the observer gives to the true "
      "level of each setting (0.50 is chance, 1.00 is certainty).", "",
      "| Setting | " + " | ".join(DESIGNS) + " |", "|---|" + "---|" * len(DESIGNS)]
for j, n in enumerate(NAMES):
    L.append(f"| {LEVELS[n][0]} | " + " | ".join(f"{RESULT[d]['rec'][j]:.2f}" for d in DESIGNS) + " |")
L += ["", "| Choosing the gate to open | knowing nothing (the gate that is best on average) | " + " | ".join(DESIGNS) + " | knowing the settings |",
      "|---|---|" + "---|" * len(DESIGNS) + "---|",
      "| the best gate chosen (clear cases) | " + f"{blind['gate_acc']:.2f} | " + " | ".join(f"{RESULT[d]['gate_acc']:.2f}" for d in DESIGNS) + " | 1.00 |",
      "| share of the achievable gain obtained | " + f"{blind['share']:.2f} | " + " | ".join(f"{RESULT[d]['share']:.2f}" for d in DESIGNS) + " | 1.00 |"]
L += ["", "## 4. Sensitivity: every report a yes or no", "",
      "The same analysis when readings and one's own part are reported as a yes or no (one draw from the belief) "
      "instead of on a 0-10 scale. Recovery of each setting:", "",
      "| Setting | " + " | ".join(DESIGNS) + " |", "|---|" + "---|" * len(DESIGNS)]
for j, n in enumerate(NAMES):
    L.append(f"| {LEVELS[n][0]} | " + " | ".join(f"{RESULT_YN[d]['rec'][j]:.2f}" for d in DESIGNS) + " |")
L += ["", "| Choosing the gate to open | " + " | ".join(DESIGNS) + " |", "|---|" + "---|" * len(DESIGNS),
      "| the best gate chosen (clear cases) | " + " | ".join(f"{RESULT_YN[d]['gate_acc']:.2f}" for d in DESIGNS) + " |",
      "| share of the achievable gain obtained | " + " | ".join(f"{RESULT_YN[d]['share']:.2f}" for d in DESIGNS) + " |"]
L += ["", f"_Run time {time.time() - t0:.0f} s._"]
Path(__file__).with_name("formulation.md").write_text("\n".join(L) + "\n")
ROWS = ["w_close", "w_rej", "hazard", "hyper", "psi_split", "v_learn", "g_access", "t_many", "p_own", "trust"]   # figure order
with open(OUT / "formulation_data.tex", "w") as f:
    f.write("% generated by formulation.py: recovery of each setting (rows in the order " + ", ".join(ROWS) + ")\n")
    for dname, key in zip(DESIGNS, ("record", "double", "probes")):
        f.write(f"% {dname}\n\\def\\form{key}rec{{" + " ".join(
            f"({RESULT[dname]['rec'][NAMES.index(n)]:.3f},{i + 1})" for i, n in enumerate(ROWS)) + "}\n")
        f.write(f"\\def\\form{key}gate{{{100 * RESULT[dname]['gate_acc']:.0f}}}\n")
    f.write(f"\\def\\formblindgate{{{100 * blind['gate_acc']:.0f}}}\n")
print("\n".join(L[-28:]))
