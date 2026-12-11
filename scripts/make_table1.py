"""
Table 1 -- the control table. Four columns, one job: rule out every alternative reading
of the judge/crowd gap, per dimension.

  judge -> expert   the judge does real work on one panel
  judge -> crowd    ...and none on the other
  expert -> crowd   a 3-expert human panel fails identically, so it is not judge weakness
  crowd  -> crowd   crowdworkers predict each other, so it is not annotator noise

Uses the LARGEST judge in the ladder: if the strongest model we ran still cannot recover
the crowd labels, "too weak" is not available as an explanation.

Writes tables/table1.tex (booktabs) and prints the numbers plus the eta^2 line for prose.
"""
import json, os, sys
import numpy as np, pandas as pd

DIMS = ["coherence", "consistency", "fluency", "relevance"]
SRC = "data/raw/summeval/model_annotations.aligned.paired.jsonl"
SCORES = sys.argv[1] if len(sys.argv) > 1 else "results/judge/summeval_scores_Qwen25-32B.csv"

E, T, SYS, IDS = {}, {}, [], []
for line in open(SRC):
    r = json.loads(line)
    IDS.append(f"summeval:{r['id']}:{r['model_id']}")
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

j = pd.read_csv(SCORES)
judge_name = j.judge.iloc[0]
w = j.pivot_table(index="item_id", columns="dimension", values="r2_ev").reindex(IDS)

rows = []
for d in DIMS:
    e, t = np.asarray(E[d], float), np.asarray(T[d], float)
    v = w[d].values
    rows.append(dict(dimension=d,
                     j_exp=corr(v, e.mean(1)), j_crd=corr(v, t.mean(1)),
                     e_crd=corr(e.mean(1), t.mean(1)), c_crd=loo(t),
                     eta_j=eta2(v, SYS), eta_e=eta2(e.mean(1), SYS),
                     eta_c=eta2(t.mean(1), SYS)))
df = pd.DataFrame(rows)

tex = [r"\begin{table}[t]",
       "  \\caption{Pearson correlation between each pair of raters, per SummEval dimension, over all 1{,}600 summaries. The judge is Qwen2.5-32B-Instruct, the largest in Figure~\\ref{fig:ladder}. Columns 1--2 score the judge against each human panel's mean rating: first the 3-expert panel, then the 5-crowdworker panel. Columns 3--4 replace the judge with a human: column 3 is the expert panel's mean against the crowd panel's mean; column 4 is one crowdworker against the mean of the remaining four (leave-one-out). Judge--expert agreement runs 0.433--0.605 and judge--crowd 0.025--0.073, while expert--crowd runs 0.006--0.072 and crowd--crowd 0.613--0.628.}",
       r"  \label{tab:controls}",
       r"  \centering",
       r"  \small",
       r"  \begin{tabular}{lcccc}",
       r"    \toprule",
       r"    & \multicolumn{2}{c}{judge scored against} & \multicolumn{2}{c}{human scored against} \\",
       r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
       r"    Dimension & experts & crowd & crowd (by experts) & crowd (by crowd) \\",
       r"    \midrule"]
for r_ in rows:
    tex.append(f"    {r_['dimension'].capitalize()} & {r_['j_exp']:.3f} & {r_['j_crd']:.3f} "
               f"& {r_['e_crd']:.3f} & {r_['c_crd']:.3f} \\\\")
tex += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
os.makedirs("tables", exist_ok=True)
open("tables/table1.tex", "w").write("\n".join(tex) + "\n")

print(f"judge: {judge_name}\n")
print(df[["dimension", "j_exp", "j_crd", "e_crd", "c_crd"]].round(3).to_string(index=False))
print("\nfor prose -- system-level signal (eta^2):")
print(df[["dimension", "eta_j", "eta_e", "eta_c"]].round(3).to_string(index=False))
print(f"\n  judge {df.eta_j.min():.3f}-{df.eta_j.max():.3f} | "
      f"expert {df.eta_e.min():.3f}-{df.eta_e.max():.3f} | "
      f"crowd {df.eta_c.min():.3f}-{df.eta_c.max():.3f}")
print("\n-> tables/table1.tex")
