"""
Appendix Table A1 -- the full numbers behind Figure 1.

Figure 1 plots means over the four dimensions; this table gives every cell, in three
blocks (judge vs expert panel, judge vs crowd panel, system-level signal), with the
human reference rows appended to each block so the judge can be read against them.

Writes tables/table_a1.tex (booktabs) and prints the same content.
"""
import json, os
import numpy as np, pandas as pd

DIMS = ["coherence", "consistency", "fluency", "relevance"]
LBL = {"coherence": "Coh.", "consistency": "Cons.", "fluency": "Flu.", "relevance": "Rel."}
SRC = "data/raw/summeval/model_annotations.aligned.paired.jsonl"

E, T, SYS = {}, {}, []
for line in open(SRC):
    r = json.loads(line)
    SYS.append(r["model_id"])
    for d in DIMS:
        E.setdefault(d, []).append([a[d] for a in r["expert_annotations"]])
        T.setdefault(d, []).append([a[d] for a in r["turker_annotations"]])
SYS = pd.Series(SYS)

def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])

def loo(a):
    a = np.asarray(a, float)
    return float(np.mean([corr(a[:, i], np.delete(a, i, axis=1).mean(1))
                          for i in range(a.shape[1])]))

def eta2(y, g):
    y = pd.Series(y)
    return float(np.var(y.groupby(g).transform("mean")) / np.var(y))

lad = pd.read_csv("results/judge/scale_ladder.csv").sort_values(["params_b", "dimension"])
sizes = sorted(lad.params_b.unique())

def block(col):
    out = []
    for p in sizes:
        g = lad[lad.params_b == p].set_index("dimension")[col]
        vals = [g[d] for d in DIMS]
        out.append((f"{p:g}B", vals + [float(np.mean(vals))]))
    return out

human_exp = [loo(E[d]) for d in DIMS]
human_crd = [loo(T[d]) for d in DIMS]
eta_exp = [eta2(np.asarray(E[d], float).mean(1), SYS) for d in DIMS]
eta_crd = [eta2(np.asarray(T[d], float).mean(1), SYS) for d in DIMS]

BLOCKS = [
    ("Judge vs.\\ expert panel ($r$)", block("r_expert"),
     [("one expert, vs.\\ rest of panel", human_exp)]),
    ("Judge vs.\\ crowd panel ($r$)", block("r_crowd"),
     [("one crowdworker, vs.\\ rest of panel", human_crd)]),
    ("System-level signal ($\\eta^2$)", block("eta2_system"),
     [("expert panel mean", eta_exp), ("crowd panel mean", eta_crd)]),
]

def fmt(v):
    return " & ".join(f"{x:.3f}" for x in (v + [float(np.mean(v))] if len(v) == 4 else v))

tex = [r"\begin{table}[t]",
       r"  \caption{CAP}", r"  \label{tab:a1}", r"  \centering", r"  \small",
       r"  \begin{tabular}{lccccc}", r"    \toprule",
       r"    & " + " & ".join(LBL[d] for d in DIMS) + r" & Mean \\", r"    \midrule"]
for i, (name, rows, refs) in enumerate(BLOCKS):
    if i:
        tex.append(r"    \midrule")
    tex.append(rf"    \multicolumn{{6}}{{l}}{{\textit{{{name}}}}} \\")
    for label, vals in rows:
        tex.append(f"    \\quad {label} & " + " & ".join(f"{v:.3f}" for v in vals) + r" \\")
    for label, vals in refs:
        tex.append(rf"    \quad \textit{{{label}}} & " + fmt(vals) + r" \\")
tex += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]

cap = (r"Full per-dimension values behind Figure~\ref{fig:ladder}, which plots the "
       r"Mean column of the first two blocks. Rows are the six Qwen2.5-Instruct judges; "
       r"columns are SummEval's four dimensions (coherence, consistency, fluency, relevance) "
       r"and their mean, over all 1{,}600 summaries. The first block is Pearson $r$ between the "
       r"judge and the 3-expert panel's mean rating; the second is the same judge against the "
       r"5-crowdworker panel's mean. The third is $\eta^2$, the share of score variance "
       r"explained by which of the 16 summarisation systems produced the summary. Italic rows "
       r"give the human references: one rater against the mean of the rest of their own panel "
       r"(leave-one-out) in the first two blocks, and each panel's own $\eta^2$ in the third. "
       r"Judge--expert agreement rises from 0.133 to 0.550 across the ladder while judge--crowd "
       r"agreement stays between 0.019 and 0.053; judge $\eta^2$ rises from 0.055 to 0.395 "
       r"against 0.006--0.012 for the crowd panel.")
os.makedirs("tables", exist_ok=True)
open("tables/table_a1.tex", "w").write("\n".join(tex).replace("CAP", cap) + "\n")

for name, rows, refs in BLOCKS:
    print(f"\n{name}")
    print(f"{'':<34}" + "".join(f"{LBL[d]:>9}" for d in DIMS) + f"{'Mean':>9}")
    for label, vals in rows:
        print(f"  {label:<32}" + "".join(f"{v:>9.3f}" for v in vals))
    for label, vals in refs:
        v = vals + [float(np.mean(vals))]
        print(f"  {label:<32}" + "".join(f"{x:>9.3f}" for x in v))
print("\n-> tables/table_a1.tex")
