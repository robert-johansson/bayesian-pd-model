# bayesian-pd-model

A Bayesian cognitive-science model of personality disorder, in the tradition of Tenenbaum, Griffiths and colleagues,
written in the probabilistic programming language [memo](https://github.com/kach/memo). This repository contains the
code behind:

> Johansson, R. *What works for whom, and why? A Bayesian cognitive-science model of personality disorder for services
> implementing ICD-11.* Manuscript in preparation for *Frontiers in Psychiatry*.

## What the model is

The person is modelled as an ordinary Bayesian social learner with an intact theory of mind. The architecture has five
parts, and everyone has all five:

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

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_v4.py                         # all results -> results.md (under a minute on a laptop)
python figures_v4_data.py --paper out    # data for Figures 3 and 4, checked against results.md
python export_supplement.py --paper out  # tables and listings for the Supplementary Material
python robustness.py --paper out         # robustness sweep -> robustness.md (seconds on a laptop)
```

Tested with Python 3.14, memo-lang 1.3.3 and JAX 0.12.1 on CPU. memo computes every within-episode quantity by exact
enumeration; random seeds are fixed, so the results are reproducible.

## Licence and citation

MIT licence (see `LICENSE`). If you use the code, please cite the paper above, or the repository (`CITATION.cff`).
