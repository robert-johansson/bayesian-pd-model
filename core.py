"""The person: one Bayesian decision-theory model (the paper's Section 3; Supplementary Material, the episode model).

The person ("me") has an intact, adult theory of mind. They infer a partner's goodwill from behaviour (inverse
planning), choose actions by expected utility (softmax), and decide how much to think under time pressure
(resource rationality). No Moors/GDT layer: everything is priors, likelihoods, utilities and computation. Alarm is
not a separate primitive: it is the felt cost of delay (stakes x threat x how fast a loss is believed to come), paid
while waiting and while thinking.

The seven slots (where people differ, and where treatments act):
  S1 priors about others      benev_prior (this partner); hyper_* (people in general)        -> TFP, GPM, SFT
  S2 why others say things    intent priors for communicators (treatments.py, MBT)            -> MBT
  S3 goals                    w_close, w_rej                                                   -> (SFT: needs)
  S4 own feelings as evidence not in v0 (see the note)                                         -> (ISTDP, SFT)
  S5 thinking under pressure  value of thinking (derived for the decision, + value of understanding) vs cost -> DBT, MBT
  S6 repertoire and access    r_ask (learned?), g_access (lost under alarm?)                   -> DBT
  S7 the environment          how the partner actually responds, incl. to one's own actions    -> DBT, GPM

The rule for treatments (treatments.py): they act only through what the person OBSERVES, what they CAN DO and
the STATE they think in; never by setting beliefs or parameters directly. This is our convention: treatments are
applied between runs, in Python. memo checks the corresponding rule ("no mind control") only within one program, so it
would become a language-level guarantee only if therapist and patient were agents in one memo program.

Episode (the paper's Section 3.3): the person messages a partner; the reply comes late. Across periods, the person learns about
this partner from the reply timing and from how the partner responds to what the person then does.

All parameter values are illustrative (hand-set), not fitted. Status: v0.3, 2026-12-21 (v0.2: derived value of
thinking; alarm as the cost of delay. v0.3: the belief about the partner's goodwill and the belief about one's own part
are held as one joint belief, P(goodwill, own part), and carried forward whole between periods).
"""
import jax
import jax.numpy as np
from jax.scipy.stats import binom
from memo import memo
from enum import IntEnum


# ============================================================================ domains
class Benev(IntEnum):     # the partner's goodwill toward me
    LOW = 0
    MID = 1
    HIGH = 2

class Reason(IntEnum):    # why the partner might be late
    FREE = 0              # saw it and could reply (the default explanation)
    BUSY = 1              # a circumstance
    UNSEEN = 2            # a fact about the partner's mind: they don't know there is a message

class Reply(IntEnum):
    NOW = 0
    LATER = 1

class Budget(IntEnum):    # S5: which explanations I consider, in order of accessibility
    DEFAULT_ONLY = 0
    ADD_BUSY = 1
    ADD_UNSEEN = 2

class Irr(IntEnum):       # does my sending many messages make this partner cold? (my own part)
    NO = 0
    YES = 1

class Action(IntEnum):
    WAIT = 0              # bear it until the reply comes
    ASK_ONCE = 1          # one clear, calm question (a skill: may be unlearned or lost under alarm)
    SEND_MANY = 2         # many messages: believed to bring an answer soonest
    WITHDRAW = 3          # pull back: no rejection, no closeness, no answer sooner, and no data for a while

class Kind(IntEnum):      # S1, one level up: what people in general are like (an overhypothesis)
    HARSH = 0
    MIXED = 1
    KIND = 2

class Bid(IntEnum):       # do I reach out at all this period?
    NO = 0
    YES = 1

class Resp(IntEnum):      # how the partner responds to what I do
    WARM = 0
    COLD = 1
    NONE = 2              # nothing to observe (I withdrew)


# ============================================================================ the world as the person represents it
WARMTH = np.array([0.2, 0.6, 0.9])          # P(warm response | goodwill), before any irritation
BENEV_GIVEN_KIND = np.array([[0.60, 0.30, 0.10],    # HARSH: most people have little goodwill
                             [0.25, 0.50, 0.25],    # MIXED
                             [0.10, 0.30, 0.60]])   # KIND
WARM_GIVEN_KIND = BENEV_GIVEN_KIND @ WARMTH       # P(a stranger responds warmly | kind): 0.39, 0.575, 0.74

def prior_from_hyper(h):
    """A new person's goodwill, given my belief about people in general: sum_g P(g) P(benev | g)."""
    return np.asarray(h) @ BENEV_GIVEN_KIND

@jax.jit
def benev_prior(b, pL, pM, pH):
    return np.array([pL, pM, pH])[b]

@jax.jit
def reason_prior(r, k, p_busy, p_unseen):
    """Prior over the partner's situation, restricted to the explanations within budget k (memo normalises)."""
    full = np.array([1.0 - p_busy - p_unseen, p_busy, p_unseen])
    return full[r] * (r <= k)

@jax.jit
def own_prior(i, p_own):
    return np.where(i == 1, p_own, 1.0 - p_own)

@jax.jit
def own_prior_given(i, b, qL, qM, qH):
    """The belief about one's own part, held jointly with the belief about goodwill: q_b = P(my many messages make
    this partner cold | their goodwill is b). Equal q's mean the two beliefs are independent (as at the start)."""
    q = np.array([qL, qM, qH])[b]
    return np.where(i == 1, q, 1.0 - q)

@jax.jit
def reply_utility(reply, b, r, benefit, cost_free, cost_busy):
    """The partner replies now if their goodwill times the benefit to me exceeds the cost to them."""
    rho = np.array([0.0, 0.5, 1.0])[b]
    cost = np.array([cost_free, cost_busy, 0.0])[r]
    return np.where(reply == 0, rho * benefit - cost, 0.0)

@jax.jit
def can_do(reply, r):
    """An unseen message cannot be answered now."""
    return np.where((r == 2) & (reply == 0), 0.0, 1.0)

@jax.jit
def resp_model(resp, b, act, irritable, irr):
    """How the partner responds to my action. Many messages make an irritable partner colder (S7)."""
    pw = WARMTH[b] * (1.0 - irr * irritable * (act == 2))
    p = np.array([pw, 1.0 - pw, 0.0])[resp]
    return np.where(act == 3, 1.0 * (resp == 2), p)

@jax.jit
def payoff(act, resp, alarm, w_close, w_rej, ask_cost, many_cost, t_wait, t_ask, t_many):
    """S3: closeness if warm, the pain of rejection if cold; minus the cost of delay until the matter is resolved
    (alarm, the felt cost of delay per unit of time, times how long each action is believed to take to bring an
    answer: asking once is quicker than waiting, many messages quickest; withdrawing brings no answer sooner than
    waiting, and still cares, so it bears the same delay: what it buys is no exposure to rejection), and minus the
    effort of asking or of sending many messages."""
    out = np.array([w_close, -w_rej, 0.0])[resp]
    delay = alarm * np.array([t_wait, t_ask, t_many, t_wait])[act]
    effort = np.array([0.0, ask_cost, many_cost, 0.0])[act]
    return out - delay - effort

@jax.jit
def avail(act, alarm, r_ask, g_access):
    """S6: asking clearly must be in the repertoire (r_ask) and reachable under alarm (g_access)."""
    return np.array([1.0, r_ask * np.exp(-g_access * alarm), 1.0, 1.0])[act]


@jax.jit
def bid_resp(resp, b, bid):
    """If I reach out, the partner responds warmly or coldly; if I don't, there is nothing to observe."""
    p = np.array([WARMTH[b], 1.0 - WARMTH[b], 0.0])[resp]
    return np.where(bid == 0, 1.0 * (resp == 2), p)

@jax.jit
def bid_payoff(bid, resp, w_close, w_rej, bid_cost):
    return np.array([w_close, -w_rej, 0.0])[resp] - bid_cost * bid


# ============================================================================ the person: inference, choice, learning
@memo
def initiate[x: Bid](pL, pM, pH, w_close, w_rej, bid_cost, beta):
    """Do I reach out at all? Not reaching out is safe, and it also yields no evidence (the hot stove)."""
    me: thinks[
        partner: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH))
    ]
    me: wants(u=bid_payoff(bid, partner.resp, w_close, w_rej, bid_cost))
    me: chooses(bid in Bid, wpp=exp(beta * EU[u]))
    me: thinks[
        partner: knows(bid),
        partner: chooses(resp in Resp, wpp=bid_resp(resp, benev, bid))
    ]
    return Pr[me.bid == x]


@memo
def belief[rep: Reply, b: Benev](k, pL, pM, pH, p_busy, p_unseen, beta_o, benefit, cost_free, cost_busy):
    """After the reply comes now or late, how much goodwill do I think the partner has (explanations within k)?"""
    me: thinks[
        partner: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH)),
        partner: given(reason in Reason, wpp=reason_prior(reason, k, p_busy, p_unseen)),
        partner: chooses(reply in Reply, wpp=can_do(reply, reason)
                         * exp(beta_o * reply_utility(reply, benev, reason, benefit, cost_free, cost_busy)))
    ]
    me: observes [partner.reply] is rep
    me: knows(b)
    return me[Pr[partner.benev == b]]


@memo
def policy[a: Action](k, pL, pM, pH, qL, qM, qH, irr, p_busy, p_unseen, beta_o, benefit, cost_free, cost_busy,
                                 alarm, w_close, w_rej, ask_cost, many_cost, t_wait, t_ask, t_many, r_ask, g_access, beta):
    """The reply is late. With explanations within k, which action do I choose? (expected utility, softmax)"""
    me: thinks[
        partner: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH)),
        partner: given(reason in Reason, wpp=reason_prior(reason, k, p_busy, p_unseen)),
        partner: given(irritable in Irr, wpp=own_prior_given(irritable, benev, qL, qM, qH)),
        partner: chooses(reply in Reply, wpp=can_do(reply, reason)
                         * exp(beta_o * reply_utility(reply, benev, reason, benefit, cost_free, cost_busy)))
    ]
    me: observes_that [partner.reply == {Reply.LATER}]
    me: wants(u=payoff(act, partner.resp, alarm, w_close, w_rej, ask_cost, many_cost, t_wait, t_ask, t_many))
    me: chooses(act in Action, wpp=avail(act, alarm, r_ask, g_access) * exp(beta * EU[u]))
    me: thinks[
        partner: knows(act),
        partner: chooses(resp in Resp, wpp=resp_model(resp, benev, act, irritable, irr))
    ]
    return Pr[me.act == a]


@memo
def action_value(k, a, pL, pM, pH, qL, qM, qH, irr, p_busy, p_unseen, beta_o, benefit, cost_free, cost_busy,
                 alarm, w_close, w_rej, ask_cost, many_cost, t_wait, t_ask, t_many):
    """The expected value of action a after a late reply, with explanations within k, by the person's own beliefs.
    With k = 2 (every explanation) this is what the person would conclude if they thought it through; it is used to
    derive the value of thinking (budget_from_value)."""
    me: thinks[
        partner: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH)),
        partner: given(reason in Reason, wpp=reason_prior(reason, k, p_busy, p_unseen)),
        partner: given(irritable in Irr, wpp=own_prior_given(irritable, benev, qL, qM, qH)),
        partner: chooses(reply in Reply, wpp=can_do(reply, reason)
                         * exp(beta_o * reply_utility(reply, benev, reason, benefit, cost_free, cost_busy))),
        partner: chooses(resp in Resp, wpp=resp_model(resp, benev, a, irritable, irr))
    ]
    me: observes_that [partner.reply == {Reply.LATER}]
    return me[E[payoff(a, partner.resp, alarm, w_close, w_rej, ask_cost, many_cost, t_wait, t_ask, t_many)]]


@memo
def learn[r: Resp, b: Benev, i: Irr](k, a, pL, pM, pH, qL, qM, qH, irr, p_busy, p_unseen, beta_o, benefit,
                                     cost_free, cost_busy):
    """After a late reply, my action a and the partner's response r: what do I now believe, jointly, about their
    goodwill and about my own part (whether my many messages make them cold)? The two are inferred from the same
    response, so they are not independent afterwards: a cold reply to many messages is explained by low goodwill, by
    my own part, or by both. The joint belief is carried forward whole (loop.py)."""
    me: thinks[
        partner: given(benev in Benev, wpp=benev_prior(benev, pL, pM, pH)),
        partner: given(reason in Reason, wpp=reason_prior(reason, k, p_busy, p_unseen)),
        partner: given(irritable in Irr, wpp=own_prior_given(irritable, benev, qL, qM, qH)),
        partner: chooses(reply in Reply, wpp=can_do(reply, reason)
                         * exp(beta_o * reply_utility(reply, benev, reason, benefit, cost_free, cost_busy))),
        partner: chooses(resp in Resp, wpp=resp_model(resp, benev, a, irritable, irr))
    ]
    me: observes_that [partner.reply == {Reply.LATER}]
    me: observes [partner.resp] is r
    me: knows(b, i)
    return me[Pr[partner.benev == b and partner.irritable == i]]


# ============================================================================ thinking under pressure (S5)
def alarm_level(p_low_fast, w_close, hazard, regulate):
    """Alarm = the felt cost of delay per unit of time: what is at stake (w_close), times how likely the quick reading
    says it is being lost (p_low_fast: the default explanation only), times how fast the person believes such a loss
    happens if nothing is done (hazard, a belief). `regulate` is the share of it the person can bear with their own
    skills (DBT distress tolerance); 0 if they have none."""
    return (1.0 - regulate) * hazard * w_close * p_low_fast

def budget_from_value(pa_k, eu_full, alarm, v_learn, c0, t_think, beta_meta):
    """Resource-rational budget (rational metareasoning; Russell & Wefald 1991; Griffiths, Chater & Tenenbaum 2024,
    ch. 13). The value of considering k explanations has two parts.

    1. What it changes in the present decision (DERIVED): the value, by the person's own full beliefs, of the action
       they would then choose (the mode of P(a | k)): V(k) = EU_full(a*_k). The gain V(k) - V(0) is zero when further
       thought would not change the action, and positive when it would change it for the better.
    2. What a fuller reading is worth for later episodes (a SETTING, v_learn per explanation): the stored reading
       shapes later decisions, but deriving that value exactly is intractable, so it is approximated by a constant.
       With v_learn = 0 the person values thinking only for the present decision (a myopic metareasoner).

    Each further explanation costs c0 + t_think * alarm: effort, plus the cost of delay over the time it takes (the
    opportunity cost of thinking).
        pa_k:    [n, 3, 4] P(action | budget k)        eu_full: [n, 4] expected value of each action, all explanations
    """
    mode = np.argmax(pa_k, axis=2)                                         # [n, 3]
    V = np.take_along_axis(eu_full, mode, axis=1)                          # [n, 3]
    k = np.arange(3.0)[None, :]
    score = beta_meta * ((V - V[:, :1]) + k * v_learn - k * (c0 + t_think * alarm[:, None]))
    return jax.nn.softmax(score, axis=1)


# ============================================================================ parameters
WORLD = dict(p_busy=0.3, p_unseen=0.2, beta_o=3.0, benefit=1.0, cost_free=0.1, cost_busy=1.0)

def make_prior(psi_split, psi_bad, hyper):
    """S1 for a new partner: with weight psi_split a split model (all-bad with prob psi_bad, else all-good; credit:
    Story et al. 2024), otherwise a whole, graded model drawn from my belief about people in general (hyper).
    TFP acts on psi_split; GPM and SFT act on hyper."""
    split = np.array([psi_bad, 0.0, 1.0 - psi_bad])
    return psi_split * split + (1.0 - psi_split) * prior_from_hyper(hyper)

BASE = dict(hazard=0.5, v_learn=1.0, c0=0.4, t_think=0.75, beta_meta=4.0,
            ask_cost=0.05, many_cost=0.4, t_wait=1.0, t_ask=0.6, t_many=0.5, beta=4.0, irr=0.6,
            r_ask=1.0, g_access=0.0, regulate=0.0, withdraw_periods=3, bid_cost=0.05)

# Fictional composites, as in the paper's Box 2. Same machinery; different settings. `trust` = prior on a helper's intent
# (helpful, hostile), used by MBT.
PERSONAS = {
    # Alarm-driven: much at stake; believes that a loss, once threatened, comes fast (hazard); has learned that many
    # messages bring an answer soonest (t_many); asking clearly is in the repertoire but hard to reach when alarmed;
    # she has rarely considered that her messages put him off; a split model of people; suspicious of helpers.
    "Elin": dict(psi_split=0.6, psi_bad=0.5, hyper=np.array([0.20, 0.50, 0.30]), p_own=0.05, trust=(0.4, 0.3),
                 w_close=2.0, w_rej=1.0, hazard=1.0, t_many=0.1, g_access=1.5),
    # Calm withdrawal: rejection weighs heavily; believes losses come slowly, so little alarm; does not expect many
    # messages to bring an answer sooner; pulling back is the safe bet; a harsh belief about people in general,
    # without splitting.
    "Mikael": dict(psi_split=0.0, psi_bad=0.5, hyper=np.array([0.55, 0.35, 0.10]), p_own=0.2, trust=(0.5, 0.15),
                   w_close=1.0, w_rej=1.5, hazard=0.4, t_many=0.6, g_access=0.0),
    # Reference: a mostly whole model of people, a benign belief about people in general, moderate stakes.
    "reference": dict(psi_split=0.1, psi_bad=0.3, hyper=np.array([0.0, 0.4, 0.6]), p_own=0.2, trust=(0.7, 0.05),
                      w_close=1.0, w_rej=0.8, hazard=0.5, t_many=0.5, g_access=0.0),
}

def persona(name, **override):
    """Settings for a persona, with overrides; the prior about a new partner is derived from psi_split and hyper."""
    p = dict(BASE)
    p.update(PERSONAS[name])
    p.update(override)
    if "prior" not in override:
        p["prior"] = make_prior(p["psi_split"], p["psi_bad"], p["hyper"])
    return p

# The actual partner (S7): high goodwill, often busy, and put off by many messages.
TRUE_PARTNER = dict(benev=Benev.HIGH, irritable=1, p_busy=0.35, p_unseen=0.25)


# ============================================================================ one late reply, all runs at once
POLICY_KEYS = ("w_close", "w_rej", "ask_cost", "many_cost", "t_wait", "t_ask", "t_many", "r_ask", "g_access", "beta")

def make_step(p):
    """Vectorised (over runs) functions for persona settings p: fast appraisal, alarm, budget, action, learning."""
    fixed = {key: p[key] for key in POLICY_KEYS}
    bel = jax.jit(jax.vmap(lambda k, pL, pM, pH: belief(k, pL, pM, pH, **WORLD)))
    pol_ = jax.jit(jax.vmap(lambda k, pL, pM, pH, qL, qM, qH, al: policy(k, pL, pM, pH, qL, qM, qH, p["irr"], **WORLD,
                                                                         alarm=al, **fixed)))
    lrn_ = jax.jit(jax.vmap(lambda k, a, pL, pM, pH, qL, qM, qH: learn(k, a, pL, pM, pH, qL, qM, qH, p["irr"],
                                                                         **WORLD)))
    ini = jax.jit(jax.vmap(lambda pL, pM, pH: initiate(pL, pM, pH, p["w_close"], p["w_rej"], p["bid_cost"],
                                                        p["beta"])[Bid.YES]))
    vkw = {key: p[key] for key in ("w_close", "w_rej", "ask_cost", "many_cost", "t_wait", "t_ask", "t_many")}
    val_ = jax.jit(jax.vmap(lambda a, pL, pM, pH, qL, qM, qH, al: action_value(2, a, pL, pM, pH, qL, qM, qH, p["irr"],
                                                                                **WORLD, alarm=al, **vkw)))
    # q: the belief about one's own part, either one value per run (independent of goodwill, as at the start) or
    # [n, 3], P(own part | goodwill) from the joint belief carried by loop.py.
    q3 = lambda q, n: np.broadcast_to(np.asarray(q)[:, None], (n, 3)) if np.ndim(q) == 1 else np.asarray(q)
    pol = lambda k, pL, pM, pH, q, al: pol_(k, pL, pM, pH, *q3(q, pL.shape[0]).T, al)
    lrn = lambda k, a, pL, pM, pH, q: lrn_(k, a, pL, pM, pH, *q3(q, pL.shape[0]).T)       # [n, resp, b, i]
    val = lambda a, pL, pM, pH, q, al: val_(a, pL, pM, pH, *q3(q, pL.shape[0]).T, al)

    def late(pL, pM, pH, q):
        """The reply is late: alarm, P(budget) and P(action | budget), for every run."""
        n = pL.shape[0]
        fast = bel(np.zeros(n, int), pL, pM, pH)[:, Reply.LATER, Benev.LOW]
        al = alarm_level(fast, p["w_close"], p["hazard"], p["regulate"])
        pa_k = np.stack([pol(np.full(n, k), pL, pM, pH, q, al) for k in range(3)], axis=1)   # [n, k, a]
        eu = np.stack([val(np.full(n, a), pL, pM, pH, q, al) for a in range(4)], axis=1)       # [n, a]
        pk = budget_from_value(pa_k, eu, al, p["v_learn"], p["c0"], p["t_think"], p["beta_meta"])
        return al, pk, pa_k

    return dict(bel=bel, pol=pol, lrn=lrn, ini=ini, val=val, late=late)


def snapshot(p, prior=None, p_own=None):
    """One late reply for one person: alarm, P(budget), P(action) mixed over budgets."""
    prior = p["prior"] if prior is None else prior
    po = p["p_own"] if p_own is None else p_own
    f = make_step(p)
    one = lambda x: np.array([float(x)])
    al, pk, pa_k = f["late"](one(prior[0]), one(prior[1]), one(prior[2]), one(po))
    mix = (pk[0][:, None] * pa_k[0]).sum(0)
    return dict(alarm=float(al[0]), budget=pk[0], acts=mix)

def fmt_acts(acts):
    return " ".join(f"{Action(i).name}={float(x):.2f}" for i, x in enumerate(acts))
