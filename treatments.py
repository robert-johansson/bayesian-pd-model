"""v4 treatments: each acts on the same person (core.py) only through what they observe, what they can do, and the
state they think in (the paper's Section 5). One operation per treatment in v0:

  DBT  the products of skills training: an action on one's own state that brings the alarm down (distress
       tolerance), and asking clearly kept reachable under alarm (coaching for generalisation).        S5, S6
  MBT  trust first, then the relationship: accurate reflections are evidence about the therapist's intent; that
       intent decides how much "could your messages be putting him off?" counts.                       S2 -> S7
  TFP  the frame keeps sessions (and data) coming; confrontation (Blüml 2025, p. 322: putting side by side what the
       record keeps apart) lets moments when the therapist is both
       caring and limiting be perceived as both. Together they favour a whole model of a person over a
       split one that switches between all-good and all-bad.                                          S1 (structure)
  GPM  a life with more low-stakes contact: low stakes make reaching out worth it, so data about people in
       general flow, and the belief about people in general moves.                                    S7 -> S1
  SFT  limited reparenting: a needs-meeting relationship is strong evidence about this person; how much it says
       about people in general depends on whether the person counts the therapist as a real instance
       of "people who matter" or as "paid to be nice".                                                  S1 (+ S2)

DBT needs no code of its own: it enters core.py as settings, `regulate` and `g_access`. This bends the rule
(they stand for the products of skills training; the training and the choice to regulate are not modelled in v0).
One chosen procedure per treatment, not the whole treatment. All values are hand-set to illustrate.
"""
import numpy as onp
import jax
import jax.numpy as np
from jax.scipy.stats import binom, multinomial
from memo import memo
from enum import IntEnum
from core import (Irr, Kind, Benev, WARMTH, BENEV_GIVEN_KIND, WARM_GIVEN_KIND, own_prior, prior_from_hyper)


# ============================================================================ DBT
def dbt(p):
    """Skills in use: the person brings 60% of the alarm down (TIPP, distress tolerance) and asking clearly stays
    reachable when alarmed (coaching). Nothing about beliefs is touched."""
    return dict(regulate=0.6, g_access=min(p["g_access"], 0.3))


# ============================================================================ MBT
class Intent(IntEnum):    # why is the therapist telling me this?
    HELPFUL = 0
    INDIFFERENT = 1
    HOSTILE = 2

class Said(IntEnum):
    NOTHING = 0
    YOUR_PART = 1         # "could your many messages be putting him off?"

ACCURACY = np.array([0.8, 0.3, 0.5])   # P(the therapist's reflection of my state is accurate | intent)

@jax.jit
def intent_prior(i, p_help, p_host):
    return np.array([p_help, 1.0 - p_help - p_host, p_host])[i]

@jax.jit
def say_model(s, i, irritable):
    """A helpful therapist raises my part mainly when it is there; an indifferent one at random; a hostile one
    blames me regardless."""
    p_say = np.array([np.where(irritable == 1, 0.9, 0.05), 0.3, 0.8])[i]
    return np.where(s == 1, p_say, 1.0 - p_say)

@jax.jit
def reflections(n, k, i):
    return binom.pmf(k, n, ACCURACY[i])

@memo
def mbt[s: Said, i: Irr, t: Intent](p_help, p_host, p_own, n_refl, k_acc):
    """After n_refl reflections (k_acc accurate) and then what the therapist said: what do I believe about my own
    part (i) and about why the therapist speaks (t)? Joint posterior."""
    me: thinks[
        therapist: given(intent in Intent, wpp=intent_prior(intent, p_help, p_host)),
        therapist: given(irritable in Irr, wpp=own_prior(irritable, p_own)),
        therapist: chooses(say in Said, wpp=say_model(say, intent, irritable))
    ]
    me: observes_event(wpp=reflections(n_refl, k_acc, therapist.intent))
    me: observes [therapist.say] is s
    me: knows(i, t)
    return me[E[(therapist.irritable == i) * (therapist.intent == t)]]

def mbt_readout(p_help, p_host, p_own, n_refl, k_acc):
    """Trust after the reflections; then P(my part) and P(therapist hostile) once the therapist raises my part."""
    trust = mbt_trust(p_help, p_host, n_refl, k_acc)
    after = mbt(p_help, p_host, p_own, n_refl, k_acc)[Said.YOUR_PART]
    return dict(helpful_before=float(trust[Intent.HELPFUL]), hostile_before=float(trust[Intent.HOSTILE]),
                own_after=float(after[Irr.YES].sum()), hostile_after=float(after[:, Intent.HOSTILE].sum()),
                helpful_after=float(after[:, Intent.HELPFUL].sum()))

@memo
def mbt_trust[t: Intent](p_help, p_host, n_refl, k_acc):
    """Before anything is said: what do I believe about why the therapist speaks, after the reflections?"""
    me: thinks[
        therapist: given(intent in Intent, wpp=intent_prior(intent, p_help, p_host))
    ]
    me: observes_event(wpp=reflections(n_refl, k_acc, therapist.intent))
    me: knows(t)
    return me[Pr[therapist.intent == t]]


# ============================================================================ TFP
class Struct(IntEnum):    # how is a person put together, in my model?
    SPLIT = 0             # all-good or all-bad at any one time, switching between the two
    WHOLE = 1             # one person who can be caring and limiting at once

class Act(IntEnum):       # a session, as I perceive it
    WARM = 0
    COLD = 1
    BOTH = 2              # caring and limiting at once (e.g., holding the frame with evident care)

SPLIT_ACT = np.array([0.475, 0.475, 0.05])   # a switching all-good / all-bad person: per-session act probabilities
WHOLE_ACT = np.array([0.50, 0.20, 0.30])     # a whole person, mostly caring, sometimes limiting, often both
TRUE_THERAPIST = WHOLE_ACT

@jax.jit
def struct_prior(s, p_split):
    return np.where(s == 0, p_split, 1.0 - p_split)

@jax.jit
def sessions_lik(s, nW, nC, nB):
    """Likelihood of the perceived counts under a structure (sessions independent given the structure)."""
    probs = np.where(s == 0, SPLIT_ACT, WHOLE_ACT)
    return np.exp(nW * np.log(probs[0]) + nC * np.log(probs[1]) + nB * np.log(probs[2]))

@memo
def tfp[s: Struct](p_split, nW, nC, nB):
    """After sessions perceived as warm, cold or both: is a person split or whole?"""
    me: thinks[
        therapist: given(struct in Struct, wpp=struct_prior(struct, p_split))
    ]
    me: observes_event(wpp=sessions_lik(therapist.struct, nW, nC, nB))
    me: knows(s)
    return me[Pr[therapist.struct == s]]

def tfp_course(p_split, confront, frame, T=40, N=400, seed=1):
    """A course of sessions with a whole therapist. `confront`: moments that are both are perceived as both
    (with clarification and confrontation, 80%; without, 30%, the rest perceived as cold). `frame`: without a contract, a session
    perceived as cold ends treatment with probability 0.15 * P(SPLIT) (devaluation); with it, 0.02."""
    rng = onp.random.default_rng(seed)
    see_both = 0.8 if confront else 0.3
    f = jax.jit(jax.vmap(lambda a, b, c: tfp(p_split, a, b, c)[Struct.SPLIT]))
    n = onp.zeros((N, 3))
    in_tx = onp.ones(N, bool)
    p_split_now = onp.full(N, p_split)
    for t in range(T):
        act = onp.array([rng.choice(3, p=onp.asarray(TRUE_THERAPIST)) for _ in range(N)])
        perceived = onp.where((act == Act.BOTH) & (rng.random(N) > see_both), Act.COLD, act)
        n[onp.arange(N), perceived] += in_tx
        p_split_now = onp.asarray(f(np.asarray(n[:, 0]), np.asarray(n[:, 1]), np.asarray(n[:, 2])))
        leave_p = (0.02 if frame else 0.15) * p_split_now
        in_tx &= ~((perceived == Act.COLD) & (rng.random(N) < leave_p))
    return dict(p_split=p_split_now.mean(), retained=in_tx.mean(), sessions=n.sum(1).mean())


# ============================================================================ GPM and SFT: people in general
class Member(IntEnum):    # is the therapist a real instance of "people who matter"?
    JOB = 0               # "paid to be nice"
    REAL = 1

@jax.jit
def kind_prior(g, hH, hM, hK):
    return np.array([hH, hM, hK])[g]

@jax.jit
def many_people(n, k, g):
    """k warm responses from n contacts with different people: each a fresh draw from the population."""
    return binom.pmf(k, n, WARM_GIVEN_KIND[g])

@memo
def people[g: Kind](hH, hM, hK, n, k):
    """After contacts with many people: what are people in general like?"""
    me: thinks[
        world: given(kind in Kind, wpp=kind_prior(kind, hH, hM, hK))
    ]
    me: observes_event(wpp=many_people(n, k, world.kind))
    me: knows(g)
    return me[Pr[world.kind == g]]

@jax.jit
def benev_given_kind(b, g):
    return BENEV_GIVEN_KIND[g, b]

@jax.jit
def member_prior(m, m_real):
    return np.where(m == 1, m_real, 1.0 - m_real)

@jax.jit
def one_person(n, k, member, b, prof_warm):
    """k warm responses from n sessions with ONE person: their goodwill is drawn once. If they are 'paid to be
    nice', their warmth says nothing about their goodwill or about people."""
    return np.where(member == 1, binom.pmf(k, n, WARMTH[b]), binom.pmf(k, n, prof_warm))

@memo
def reparent[g: Kind](hH, hM, hK, m_real, prof_warm, n, k):
    """After n sessions in which k expressed needs were met: what are people in general like?"""
    me: thinks[
        world: given(kind in Kind, wpp=kind_prior(kind, hH, hM, hK)),
        world: given(member in Member, wpp=member_prior(member, m_real)),
        world: given(benev in Benev, wpp=benev_given_kind(benev, kind))
    ]
    me: observes_event(wpp=one_person(n, k, world.member, world.benev, prof_warm))
    me: knows(g)
    return me[Pr[world.kind == g]]

@memo
def reparent_this[b: Benev](hH, hM, hK, m_real, prof_warm, n, k):
    """...and what is this therapist like?"""
    me: thinks[
        world: given(kind in Kind, wpp=kind_prior(kind, hH, hM, hK)),
        world: given(member in Member, wpp=member_prior(member, m_real)),
        world: given(benev in Benev, wpp=benev_given_kind(benev, kind))
    ]
    me: observes_event(wpp=one_person(n, k, world.member, world.benev, prof_warm))
    me: knows(b)
    return me[Pr[world.benev == b]]

def gpm_course(p, contacts, stakes, weeks=12, true_warm=0.6, N=400, seed=2):
    """Weeks of contact with different people. In each contact the person reaches out with the probability
    core.initiate gives for that contact's stakes (stakes scale both closeness and rejection). Engaged contacts
    give a warm or cold response; the belief about people in general is updated from the totals."""
    from core import initiate
    rng = onp.random.default_rng(seed)
    h0 = onp.asarray(p["hyper"])
    ini = jax.jit(jax.vmap(lambda pL, pM, pH: initiate(pL, pM, pH, stakes * p["w_close"], stakes * p["w_rej"],
                                                       p["bid_cost"], p["beta"])[1]))
    upd = jax.jit(jax.vmap(lambda n, k: people(*h0, n, k)))
    H = onp.tile(h0, (N, 1))
    n = onp.zeros(N)
    k = onp.zeros(N)
    for w in range(weeks):
        prior = H @ onp.asarray(BENEV_GIVEN_KIND)
        p_bid = onp.asarray(ini(*(np.asarray(prior[:, i]) for i in range(3))))
        engaged = rng.binomial(contacts, p_bid)
        n += engaged
        k += rng.binomial(engaged, true_warm)
        H = onp.asarray(upd(np.asarray(n), np.asarray(k)))
    return dict(hyper=H.mean(0), engaged=n.mean(), prior=(H @ onp.asarray(BENEV_GIVEN_KIND)).mean(0))
