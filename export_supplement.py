"""Export the parts of the Supplementary Material that must match the code exactly.

Writes into <paper>/supplement/:
  listings/*.py     source of the memo models and helper functions, cut from core.py and treatments.py by name
  params.tex        parameter tables, built from the values in core.py and treatments.py
  results.tex       results.md converted to LaTeX (headings, paragraphs, tables)
Run from this folder:  python export_supplement.py [--paper DIR]   (after run_v4.py; default DIR: ./out)
"""
import ast
import re
from pathlib import Path
import numpy as onp
import core
import treatments
import run_v4

HERE = Path(__file__).resolve().parent
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--paper", default=str(HERE / "out"),
                 help="manuscript folder; tables and listings are written to its supplement/ subfolder")
OUT = Path(_ap.parse_args().paper) / "supplement"
(OUT / "listings").mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ listings
def cut(path, names):
    """Return the source of top-level definitions (with decorators) in `names` order."""
    src = path.read_text()
    lines = src.splitlines()
    tree = ast.parse(src)
    found = {}
    for node in tree.body:
        name = getattr(node, "name", None)
        if name is None and isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            found[name] = "\n".join(lines[start - 1:node.end_lineno])
    missing = [n for n in names if n not in found]
    assert not missing, f"not found in {path.name}: {missing}"
    return "\n\n".join(found[n] for n in names) + "\n"

GROUPS = {
    "core_domains.py": (HERE / "core.py", ["Benev", "Reason", "Reply", "Budget", "Irr", "Action", "Kind", "Bid",
                                           "Resp", "WARMTH", "BENEV_GIVEN_KIND", "WARM_GIVEN_KIND"]),
    "core_helpers.py": (HERE / "core.py", ["benev_prior", "reason_prior", "own_prior", "own_prior_given",
                                           "reply_utility", "can_do",
                                           "resp_model", "payoff", "avail", "bid_resp", "bid_payoff",
                                           "alarm_level", "budget_from_value", "prior_from_hyper",
                                           "make_prior"]),
    "core_memo.py": (HERE / "core.py", ["belief", "initiate", "policy", "action_value", "learn"]),
    "treat_dbt_mbt.py": (HERE / "treatments.py", ["dbt", "Intent", "Said", "ACCURACY", "intent_prior", "say_model",
                                                 "reflections", "mbt", "mbt_trust"]),
    "treat_tfp.py": (HERE / "treatments.py", ["Struct", "Act", "SPLIT_ACT", "WHOLE_ACT", "struct_prior",
                                             "sessions_lik", "tfp", "tfp_course"]),
    "treat_gpm_st.py": (HERE / "treatments.py", ["Member", "kind_prior", "many_people", "people", "benev_given_kind",
                                                "member_prior", "one_person", "reparent", "reparent_this",
                                                "gpm_course"]),
    "loop.py": (HERE / "loop.py", ["true_reply_probs", "own_given_benev", "run_loop"]),
    "self_model.py": (HERE / "self_model.py", ["Worth", "Show", "SELF", "worth_prior_given", "show_resp", "show_payoff",
                                               "show", "learn_self"]),
}
for fname, (path, names) in GROUPS.items():
    (OUT / "listings" / fname).write_text(cut(path, names))


# ------------------------------------------------------------------ parameter tables
def tex(s):
    return str(s).replace("_", r"\_")

def fmt(v):
    if isinstance(v, (list, tuple, onp.ndarray)) or hasattr(v, "shape"):
        return "(" + ", ".join(f"{float(x):.3g}" for x in onp.asarray(v).ravel()) + ")"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)

MEANING = {
    "p_busy": "prior that the partner is busy (as the person models it)",
    "p_unseen": "prior that the partner has not seen the message",
    "beta_o": "precision of the partner's reply choice",
    "benefit": "benefit to the person of a prompt reply",
    "cost_free": "partner's cost of replying when free",
    "cost_busy": "partner's cost of replying when busy",
    "hazard": "belief about how fast a threatened loss comes if nothing is done",
    "v_learn": "value, for later, of understanding: per explanation considered",
    "c0": "effort of considering one more explanation", "t_think": "time one more explanation takes",
    "beta_meta": "precision of the choice of how much to think", "ask_cost": "effort of asking once",
    "t_wait": "time until an answer when waiting (or withdrawing)", "t_ask": "time until an answer after asking once",
    "t_many": "time until an answer after many messages (as the person believes)",
    "many_cost": "effort of sending many messages",
    "beta": "precision of the person's action choice", "irr": "how much many messages make an irritable partner colder",
    "r_ask": "asking once is in the repertoire (1) or not (0)",
    "g_access": "how fast asking goes out of reach as alarm rises",
    "regulate": "share of alarm brought down by the person's own skills (DBT)",
    "withdraw_periods": "periods without contact after withdrawing", "bid_cost": "cost of reaching out",
    "psi_split": "weight on a split model of a person", "psi_bad": "within the split model, P(all-bad)",
    "hyper": "belief about people in general: P(harsh, mixed, kind)",
    "p_own": "prior that one's own many messages make the partner cold",
    "trust": "prior on a helper's intent: (P(helpful), P(hostile))",
    "w_close": "value of a warm response (closeness)", "w_rej": "cost of a cold response (rejection)",
    "prior": "derived prior over the partner's goodwill (LOW, MID, HIGH)",
}

rows = []
rows.append(r"\subsection*{Shared world settings (as the person models them)}")
rows.append(r"{\small\begin{xltabular}{\linewidth}{@{}ll>{\raggedright\arraybackslash}X@{}}\toprule Parameter & Value & Meaning \\ \midrule")
for k, v in core.WORLD.items():
    rows.append(f"\\texttt{{{tex(k)}}} & {fmt(v)} & {MEANING.get(k, '')} \\\\")
rows.append(r"\bottomrule\end{xltabular}}")
rows.append(r"\subsection*{Defaults shared by all personas}")
rows.append(r"{\small\begin{xltabular}{\linewidth}{@{}ll>{\raggedright\arraybackslash}X@{}}\toprule Parameter & Value & Meaning \\ \midrule")
for k, v in core.BASE.items():
    rows.append(f"\\texttt{{{tex(k)}}} & {fmt(v)} & {MEANING.get(k, '')} \\\\")
rows.append(r"\bottomrule\end{xltabular}}")
rows.append(r"\subsection*{Persona settings (fictional composites; set by hand)}")
names = list(core.PERSONAS)
rows.append(r"{\small\begin{xltabular}{\linewidth}{@{}l" + "l" * len(names) + r">{\raggedright\arraybackslash}X@{}}\toprule Parameter & "
            + " & ".join(names) + r" & Meaning \\ \midrule")
keys = []
for n in names:
    for k in core.PERSONAS[n]:
        if k not in keys:
            keys.append(k)
keys.append("prior")
for k in keys:
    vals = [fmt(core.persona(n)[k]) for n in names]
    rows.append(f"\\texttt{{{tex(k)}}} & " + " & ".join(vals) + f" & {MEANING.get(k, '')} \\\\")
rows.append(r"\bottomrule\end{xltabular}}")
rows.append(r"\subsection*{The actual partner, and simulation settings}")
tp = core.TRUE_PARTNER
rows.append(r"{\small\begin{xltabular}{\linewidth}{@{}l>{\raggedright\arraybackslash}X@{}}\toprule Setting & Value \\ \midrule")
rows.append(f"Partner's goodwill & HIGH (weight on the person's welfare $\\rho=1$) \\\\")
rows.append(f"Partner irritable & yes (warm-response probability multiplied by $1-{core.BASE['irr']}$ after many messages) \\\\")
rows.append(f"Partner's situation & P(busy) = {tp['p_busy']}, P(not seen) = {tp['p_unseen']} \\\\")
rows.append(f"Periods, runs & $T={run_v4.T}$ periods, $N={run_v4.N}$ runs per condition (seed 0) \\\\")
rows.append(r"\bottomrule\end{xltabular}}")
rows.append(r"\subsection*{Constants of the treatment models}")
rows.append(r"{\small\begin{xltabular}{\linewidth}{@{}>{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}X@{}}\toprule Constant & Value \\ \midrule")
rows.append(f"Warmth by goodwill $w(b)$ & {fmt(core.WARMTH)} for LOW, MID, HIGH \\\\")
rows.append(f"$P(b\\mid g)$ & harsh {fmt(core.BENEV_GIVEN_KIND[0])}; mixed {fmt(core.BENEV_GIVEN_KIND[1])}; "
            f"kind {fmt(core.BENEV_GIVEN_KIND[2])} \\\\")
rows.append(f"$\\omega_g$, a stranger's warmth by kind & {fmt(core.WARM_GIVEN_KIND)} \\\\")
rows.append(f"MBT: accuracy of reflections by intent & {fmt(treatments.ACCURACY)} (helpful, indifferent, hostile) \\\\")
rows.append(r"MBT: P(raises your part $\mid$ intent) & helpful 0.9 if true, 0.05 if not; indifferent 0.3; hostile 0.8 \\")
rows.append(f"TFP: per-session (warm, cold, both) & split {fmt(treatments.SPLIT_ACT)}; whole {fmt(treatments.WHOLE_ACT)} \\\\")
rows.append(r"TFP: course & 40 sessions, 400 runs (seed 1); a moment that is both is perceived as both with probability "
            r"0.8 with confrontation, 0.3 without (otherwise as cold); a session perceived as cold ends treatment with "
            r"probability $0.02\times$P(split) with a frame, $0.15\times$P(split) without \\")
rows.append(r"GPM: course & 12 weeks, 400 runs (seed 2); stakes multiply $w_{\text{close}}$ and $w_{\text{rej}}$ in the "
            r"choice to reach out; people respond warmly with probability 0.6 \\")
rows.append(r"Schema therapy: reparenting & a therapist who is ``paid to be nice'' responds warmly with probability 0.9 "
            r"whatever the kind of people; 20 or 200 sessions with 19 or 190 needs met \\")
rows.append(r"DBT & \texttt{regulate} = 0.6; \texttt{g\_access} lowered to at most 0.3 \\")
rows.append(r"\bottomrule\end{xltabular}}")
(OUT / "params.tex").write_text("% Generated by export_supplement.py (bayesian-pd-model). Do not edit by hand.\n"
                                + "\n".join(rows) + "\n")


# ------------------------------------------------------------------ results.md -> LaTeX
def esc(s):
    s = s.replace("\\|", r"$\mid$")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    for a, b in [("→", r"$\to$"), ("×", r"$\times$"), ("≤", r"$\le$"), ("β", r"$\beta$"), ("—", "---"),
                 ("·", r"$\cdot$"), ("->", r"$\to$"), ("<", r"$<$"), (">", r"$>$")]:
        s = s.replace(a, b)
    s = re.sub(r"`([^`]+)`", r"\\texttt{\1}", s)
    s = re.sub(r"_([^_]+)_", r"\\emph{\1}", s) if s.startswith("_") else s
    return s

def md_to_tex(md_name, tex_name):
    md = (HERE / md_name).read_text().splitlines()
    out = [f"% Generated by export_supplement.py (bayesian-pd-model) from {md_name}. Do not edit by hand."]
    i = 0
    while i < len(md):
        line = md[i]
        if line.startswith("# "):
            i += 1; continue
        if line.startswith("## "):
            out.append(r"\subsection*{" + esc(line[3:]) + "}")
        elif line.startswith("### "):
            out.append(r"\subsubsection*{" + esc(line[4:]) + "}")
        elif line.startswith("|"):
            table = []
            while i < len(md) and md[i].startswith("|"):
                table.append(md[i]); i += 1
            cells = lambda r: [c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]
            header = cells(table[0])
            body = [cells(r) for r in table[2:]]
            n = len(header)
            wide = n >= 7
            first = "1.7cm" if wide else "3.2cm"
            if n >= 9: first = "3.6cm"
            spec = r"@{}>{\raggedright\arraybackslash}p{" + first + "}" + r">{\raggedright\arraybackslash}X" * (n - 1) + "@{}"
            size = r"\footnotesize\setlength{\tabcolsep}{3pt}" if wide else r"\footnotesize"
            out.append("{" + size + r"\begin{xltabular}{\linewidth}{" + spec + r"}\toprule")
            out.append(" & ".join(r"\textbf{" + esc(h).replace(r"\_", r"\_\allowbreak{}") + "}" for h in header)
                       + r" \\ \midrule")
            for r in body:
                out.append(" & ".join(esc(c) for c in r) + r" \\")
            out.append(r"\bottomrule\end{xltabular}}")
            continue
        elif line.strip():
            out.append(esc(line.strip("_")) + "\n")
        i += 1
    (OUT / tex_name).write_text("\n".join(out) + "\n")

md_to_tex("results.md", "results.tex")
for _name in ("gates", "understanding", "self_model", "formulation", "generalizing"):
    if (HERE / f"{_name}.md").exists():
        md_to_tex(f"{_name}.md", f"{_name}.tex")
print("written:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
