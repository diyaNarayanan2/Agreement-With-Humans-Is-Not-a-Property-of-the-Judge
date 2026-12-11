"""
SummEval human-side reliability. CPU, seconds. PREREQUISITE for the judge run:
the judge's scores are compared against these pools and these ceilings.

For each (dimension, pool): R_1 by parallel forms, R_k by Spearman-Brown, and the
achievable-correlation ceiling sqrt(R_k) -- the maximum correlation ANY judge can have
with that pool's k-annotator aggregate.

Also emits the per-item aggregates the judge is scored against.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pi_judge.data.summeval import load_summeval, to_matrix, DIMENSIONS
from pi_judge.reliability.parallel_forms import parallel_forms_Rk, spearman_brown

SRC = "data/raw/summeval/model_annotations.aligned.paired.jsonl"
POOL_K = {"expert": 3, "turker": 5}
N_DRAW = 400

df = load_summeval(SRC)
rng = np.random.default_rng(0)

rows, aggs = [], []
for dim in DIMENSIONS:
    for pool, k in POOL_K.items():
        a, grp, raters, items = to_matrix(df, dim, pool)
        R1 = parallel_forms_Rk(a, grp, 1, "random", N_DRAW, rng)
        Rk = spearman_brown(R1, k)
        # Matched k=3: the crowd pool has 5 raters vs the experts' 3, so a raw
        # ceiling comparison is confounded by panel SIZE rather than panel identity.
        Rk3 = spearman_brown(R1, 3)
        rows.append(dict(dimension=dim, pool=pool, k=k, n_items=a.shape[0],
                         n_raters=a.shape[1], R1=R1, Rk=Rk,
                         ceiling=Rk ** 0.5 if Rk > 0 else np.nan,
                         ceiling_matched_k3=Rk3 ** 0.5 if Rk3 > 0 else np.nan))
        aggs.append(pd.DataFrame({"item_id": items, "dimension": dim, "pool": pool,
                                  "human_mean": np.nanmean(a, axis=1)}))

rel = pd.DataFrame(rows)
rel.to_csv("results/summeval/reliability.csv", index=False)
pd.concat(aggs, ignore_index=True).to_csv("results/summeval/human_aggregates.csv", index=False)

print(rel.round(3).to_string(index=False))
print()
for col, label in [("ceiling", "as released (expert k=3, crowd k=5)"),
                   ("ceiling_matched_k3", "matched at k=3 -- panel identity only")]:
    piv = rel.pivot(index="dimension", columns="pool", values=col)
    piv["gap"] = piv["expert"] - piv["turker"]
    print(f"\nAchievable-correlation ceiling, {label}:")
    print(piv.round(3).to_string())
print("\n-> wrote results/summeval/reliability.csv and human_aggregates.csv")
