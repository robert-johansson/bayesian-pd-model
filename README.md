# bayesian-pd-model

A Bayesian cognitive-science model of personality disorder, in the tradition of Tenenbaum, Griffiths and colleagues,
written in the probabilistic programming language [memo](https://github.com/kach/memo). This repository contains the
code behind:

> Johansson, R. *Personality disorder as self-confirming social learning: a Bayesian cognitive-science model for
> dimensional case formulation and treatment.* Manuscript in preparation for *Frontiers in Psychiatry*.

**This branch (`v0.4-rewrite`) is a working copy for the rewritten manuscript.** The model itself is unchanged from
release v0.3 (`run_v4.py` and `robustness.py` reproduce `results.md` and `robustness.md` number for number). The branch
adds four analyses and the figure data for the rewritten paper; see "Added for the rewritten manuscript" below.

## What the model is

The person is modelled as an ordinary Bayesian social learner with an intact theory of mind. The architecture has these
parts, and everyone has all of them (the manuscript groups them into four components):

1. a layered model of others and of oneself (people in general, particular people, particular moments);
2. inverse planning of what others do, and trust as an inference about why they say what they say;
3. goals shared by everyone, with stakes that differ between people;
4. resource-rational thinking: alarm is the felt cost of delay, and under alarm fewer explanations are considered;
5. a repertoire of actions, chosen by expected value.

Learning closes the loop: what the person does decides what they observe next. Personality disorder is modelled as what
such a learner becomes after learning from a harsh or inconsistent social world, when its own way of acting limits what
it can learn next. People differ in the settings of the architecture, not in having it.

The five treatments named in the Research Topic (DBT, MBT, TFP, GPM and schema therapy) are each represented by one
procedure that changes what the person observes, can do, or the state in which they think. Three rival models each
remove one ingredient (a deficit proxy, an "affect storm" model, and a model without trust).

**All settings are set by hand.** The results illustrate what the model can produce; they are not estimates from
patients. `robustness.py` shows which results hold across wide ranges of the settings and which depend on them.

## Files

| File | Contents |
|---|---|
| `core.py` | The person: domains, helper functions, the memo models (`belief`, `initiate`, `policy`, `action_value`, `learn`; `learn` returns the joint belief over goodwill and one's own part), personas |
| `loop.py` | Learning across periods with one partner |
| `treatments.py` | The treatment operations: DBT (settings), MBT, TFP, GPM, schema therapy |
| `run_v4.py` | Computes every result and writes `results.md` |
| `results.md` | All results (generated) |
| `figures_v4_data.py` | Re-runs the simulations, checks every plotted number against `results.md`, writes the data for Figures 3 and 4 |
| `export_supplement.py` | Writes the parameter tables, results tables and code listings used in the Supplementary Material |
| `robustness.py` | Re-tests each result across randomly drawn settings and reports how often it holds (`robustness.md`) |
| `robustness.md` | The robustness results (generated) |

## Added for the rewritten manuscript

The rewritten manuscript organizes the model around five gates that evidence must pass to revise a belief: sampling,
evoking, reading, trusting and generalizing.

| File | Contents |
|---|---|
| `gates.py` | Opens one gate at a time in the across-periods loop (no alarm; kept in contact; own part known), for each persona and across randomly drawn settings (`gates.md`) |
| `understanding.py` | Varies the value placed on understanding beyond the decision at hand, `v_learn` (`understanding.md`) |
| `self_model.py` | The self side: a belief about oneself held jointly with the belief about the other person; reaching out behind a front or with the need shown; a therapist who sees the need behind the front (`self_model.md`) |
| `formulation.py` | Identifiability on a grid of 1,024 simulated people: what an ideal observer can infer from a record of ordinary episodes and from probes (`formulation.md`) |
| `sweeplib.py` | The vectorized person model and loop used by the sweeps, copied from `robustness.py` so that new analyses can reuse it |
| `paper_data.py` | Re-runs the simulations behind the figures, checks every plotted number against the result files, and writes `figures/figure_data.tex` in the manuscript folder |

`loop.run_loop` has one new optional argument, `force_contact` (the counterfactual "kept in contact"); with the default
the random stream and all results are unchanged.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_v4.py                           # the episode model, the loop, the treatment operations -> results.md
python gates.py                            # one gate opened at a time -> gates.md
python understanding.py                    # the value of understanding -> understanding.md
python self_model.py                       # the self side -> self_model.md
python formulation.py                      # identifiability -> formulation.md
python robustness.py --paper PAPER         # robustness sweep -> robustness.md, PAPER/supplement/robustness.tex
python export_supplement.py --paper PAPER  # tables and listings for the Supplementary Material
python paper_data.py --paper PAPER         # figure data, checked against the result files
```

`PAPER` is the manuscript folder. Tested with Python 3.14, memo-lang 1.3.3 and JAX 0.12.1 on CPU (the scripts also use
SciPy, for the rating model in `formulation.py`). memo computes every within-episode quantity by exact enumeration;
random seeds are fixed, so the results are reproducible. The whole pipeline takes a few minutes on a laptop.

## Licence and citation

MIT licence (see `LICENSE`). If you use the code, please cite the paper above, or the repository (`CITATION.cff`).
