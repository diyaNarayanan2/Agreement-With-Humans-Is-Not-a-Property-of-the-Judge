"""
The control that decides the framing: how well does a HUMAN predict each pool,
compared with how well the judge does?

If the judge tracks the crowd as poorly as an expert panel does, the finding is not
"the judge is bad" -- it is "these crowd labels are not predictable from the content
by anyone." That is a claim about the label source, not the judge.
"""
import json, sys
import numpy as np, pandas as pd

SRC = "data/raw/summeval/model_annotations.aligned.paired.jsonl"
DIMS = ["coherence", "consistency", "fluency", "relevance"]

E, T, IDS = {}, {}, []
for line in open(SRC):
    r = json.loads(line)
    IDS.append(f"summeval:{r['id']}:{r['model_id']}")
    for d in DIMS:
        E.setdefault(d, []).append([a[d] for a in r["expert_annotations"]])
        T.setdefault(d, []).append([a[d] for a in r["turker_annotations"]])

def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])

def loo(arr):
    """leave-one-rater-out: mean corr(held-out rater, mean of the rest) -- how well ONE
    human predicts their own pool's aggregate."""
    a = np.asarray(arr, float); n = a.shape[1]
    return float(np.mean([corr(a[:, i], np.delete(a, i, axis=1).mean(1)) for i in range(n)]))

j = pd.read_csv("results/judge/summeval_scores.csv")
jw = j.pivot_table(index="item_id", columns="dimension", values="r2_ev")
jw = jw.reindex(IDS)

print(f"{'dimension':<12} {'judge->exp':>11} {'human->exp':>11} | {'judge->crowd':>13} "
      f"{'expert->crowd':>14} {'crowd->crowd':>13}")
print("-" * 82)
rows = []
for d in DIMS:
    e, t = np.asarray(E[d], float), np.asarray(T[d], float)
    em, tm = e.mean(1), t.mean(1)
    je, jt = corr(jw[d].values, em), corr(jw[d].values, tm)
    he, ht = loo(e), loo(t)                 # within-pool human baseline
    xc = corr(em, tm)                       # expert panel predicting the crowd panel
    rows.append(dict(dimension=d, judge_expert=je, human_expert=he,
                     judge_crowd=jt, expert_crowd=xc, human_crowd=ht))
    print(f"{d:<12} {je:>11.3f} {he:>11.3f} | {jt:>13.3f} {xc:>14.3f} {ht:>13.3f}")

out = pd.DataFrame(rows)
out["judge_minus_expert_at_predicting_crowd"] = out.judge_crowd - out.expert_crowd
out.to_csv("results/judge/baselines.csv", index=False)
print()
print("Judge minus expert-panel, at predicting the crowd aggregate:")
print(out[["dimension", "judge_crowd", "expert_crowd",
           "judge_minus_expert_at_predicting_crowd"]].round(3).to_string(index=False))
print("\n-> results/judge/baselines.csv")
