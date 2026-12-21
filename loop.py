"""v4 loop: the same person across many periods with one partner (why the pattern persists).

Each period the person first decides whether to reach out at all (core.initiate); if they do, they message the
partner. The partner (TRUE_PARTNER in core.py: high goodwill, often busy, put
off by many messages) replies now or late. A prompt reply is evidence of goodwill. A late reply sets off the episode
in core.py: fast appraisal -> alarm -> budget -> action -> the partner's actual response -> learning. Withdrawing
means no contact, and so no data, for a few periods (the "hot stove": avoidance stops the sampling that could
correct the belief).

memo computes every within-episode quantity exactly; this file only carries beliefs from one period to the next
(a hand-written filter). The belief is joint, over the partner's goodwill and one's own part (whether one's many
messages make them cold), and it is carried forward whole: a cold reply to many messages raises both, and the link
between them is kept.
"""
import numpy as onp
import jax.numpy as np
from core import (Action, Benev, Reply, Resp, WARMTH, WORLD, TRUE_PARTNER, make_step, reply_utility, can_do)


def true_reply_probs(truth):
    """P(reason) and P(reply now | reason) for the actual partner (same reply model the person uses)."""
    p_reason = onp.array([1 - truth["p_busy"] - truth["p_unseen"], truth["p_busy"], truth["p_unseen"]])
    p_now = []
    for r in range(3):
        u_now = float(reply_utility(0, int(truth["benev"]), r, WORLD["benefit"], WORLD["cost_free"], WORLD["cost_busy"]))
        w_now = float(can_do(0, r)) * onp.exp(WORLD["beta_o"] * u_now)
        p_now.append(w_now / (w_now + 1.0))
    return p_reason, onp.array(p_now)


def own_given_benev(J):
    """P(own part = YES | goodwill) from the joint belief J [n, 3, 2]. A goodwill level with zero probability stays at
    zero, so its conditional is never used; it is set to 0.5 only to avoid dividing by zero."""
    B = J.sum(2)
    return onp.where(B > 0, J[:, :, 1] / onp.where(B > 0, B, 1.0), 0.5)


def run_loop(p, T=40, N=200, seed=0, truth=TRUE_PARTNER, force_contact=False):
    """Simulate N runs of T periods for persona settings p. Returns per-period means and end-of-run summaries.
    `force_contact` (a counterfactual, used by gates.py): the person is in contact every period, whatever they would
    have chosen, and withdrawing does not interrupt contact. The random stream is the same either way."""
    f = make_step(p)
    rng = onp.random.default_rng(seed)
    p_reason, p_now = true_reply_probs(truth)
    irr_true = p["irr"] * truth["irritable"]
    warm_true = float(WARMTH[int(truth["benev"])])

    prior = onp.asarray(p["prior"], dtype=float)
    own0 = onp.array([1.0 - float(p["p_own"]), float(p["p_own"])])
    J = onp.tile(prior[:, None] * own0[None, :], (N, 1, 1))   # joint belief over (goodwill, own part), per run
    skip = onp.zeros(N, dtype=int)                    # periods left without contact after withdrawing
    n_resp = onp.zeros(N)                             # responses observed (warm or cold)
    n_contact = onp.zeros(N)
    trace = []

    for t in range(T):
        B = J.sum(2)                                  # belief over the partner's goodwill
        Q = own_given_benev(J)                        # P(my many messages make them cold | goodwill)
        pL, pM, pH = (np.asarray(B[:, i]) for i in range(3))
        al, pk, pa_k = f["late"](pL, pM, pH, np.asarray(Q))
        pk, pa_k, al = onp.asarray(pk), onp.asarray(pa_k), onp.asarray(al)
        mix = (pk[:, :, None] * pa_k).sum(1)          # P(action | a late reply now), per run
        trace.append(dict(t=t, p_low=B[:, 0].mean(), p_high=B[:, 2].mean(), p_own=J[:, :, 1].sum(1).mean(),
                          alarm=al.mean(),
                          send_many=mix[:, Action.SEND_MANY].mean(), withdraw=mix[:, Action.WITHDRAW].mean(),
                          ask=mix[:, Action.ASK_ONCE].mean()))

        p_bid = onp.asarray(f["ini"](pL, pM, pH))
        trace[-1]["bid"] = p_bid.mean()
        active = (skip == 0) & (rng.random(N) < (1.0 if force_contact else p_bid))
        reason = onp.array([rng.choice(3, p=p_reason) for _ in range(N)])
        now = rng.random(N) < p_now[reason]

        # a prompt reply: calm updating (full budget). Reply timing does not depend on one's own part, so the
        # belief about it, given goodwill, is unchanged.
        b_now = onp.asarray(f["bel"](np.full(N, 2), pL, pM, pH))[:, Reply.NOW, :]
        j_now = b_now[:, :, None] * onp.stack([1.0 - Q, Q], axis=2)

        # a late reply: budget, action, the partner's actual response, learning
        k = onp.array([rng.choice(3, p=pk[n] / pk[n].sum()) for n in range(N)])
        a = onp.array([rng.choice(4, p=pa_k[n, k[n]] / pa_k[n, k[n]].sum()) for n in range(N)])
        p_warm = warm_true * (1.0 - irr_true * (a == Action.SEND_MANY))
        resp = onp.where(a == Action.WITHDRAW, Resp.NONE,
                         onp.where(rng.random(N) < p_warm, Resp.WARM, Resp.COLD))
        L = onp.asarray(f["lrn"](np.asarray(k), np.asarray(a), pL, pM, pH, np.asarray(Q)))   # [N, resp, b, i]
        j_late = L[onp.arange(N), resp]

        late = active & ~now
        J = onp.where((active & now)[:, None, None], j_now, onp.where(late[:, None, None], j_late, J))
        n_resp += late & (resp != Resp.NONE)
        n_contact += active
        skip = onp.where(late & (a == Action.WITHDRAW), 0 if force_contact else p["withdraw_periods"],
                         onp.maximum(skip - 1, 0))

    B = J.sum(2)
    end = dict(p_low=B[:, 0].mean(), p_high=B[:, 2].mean(), p_own=J[:, :, 1].sum(1).mean(), n_resp=n_resp.mean(),
               n_contact=n_contact.mean(), send_many=trace[-1]["send_many"], withdraw=trace[-1]["withdraw"],
               bid=trace[-1]["bid"])
    return trace, end
