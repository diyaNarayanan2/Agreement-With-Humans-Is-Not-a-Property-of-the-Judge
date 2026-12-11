"""
Judge vs human pools: does the judge's apparent quality depend on WHICH humans it is
scored against? Paired bootstrap clustered by source article.

Reads results/judge/summeval_scores.csv + results/summeval/{reliability,human_aggregates}.csv
Writes results/judge/pool_contrast.csv
"""
import os, sys
import numpy as np, pandas as pd

READOUT = "r2_ev"          # probability-weighted EV; r1_argmax reported alongside
N_BOOT = 2000

j = pd.read_csv("results/judge/summeval_scores.csv")
h = pd.read_csv("results/summeval/human_aggregates.csv")
rel = pd.read_csv("results/summeval/reliability.csv")

wide = h.pivot_table(index=["item_id", "dimension"], columns="pool",
                     values="human_mean").reset_index()
d = j.merge(wide, on=["item_id", "dimension"], how="inner")
print(f"joined {len(d)} rows  ({d.item_id.nunique()} items x {d.dimension.nunique()} dims)")
if len(d) == 0:
    sys.exit("no overlap between judge scores and human aggregates -- check item_id keys")

def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10 or x[m].std() < 1e-9 or y[m].std() < 1e-9:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])

rows = []
for dim, g in d.groupby("dimension"):
    clusters = g.cluster_id.unique()
    for readout in ("r2_ev", "r1_argmax"):
        re_, rc = corr(g[readout].values, g.expert.values), corr(g[readout].values, g.turker.values)
        diffs = []
        for b in range(N_BOOT):                      # cluster bootstrap on source article
            rb = np.random.default_rng(b)
            pick = rb.choice(clusters, len(clusters), replace=True)
            gb = pd.concat([g[g.cluster_id == c] for c in pick], ignore_index=True)
            a1, a2 = corr(gb[readout].values, gb.expert.values), corr(gb[readout].values, gb.turker.values)
            if np.isfinite(a1) and np.isfinite(a2):
                diffs.append(a1 - a2)
        lo, hi = (np.percentile(diffs, [2.5, 97.5]) if len(diffs) > 50 else (np.nan, np.nan))
        ceil = rel[rel.dimension == dim].set_index("pool").ceiling_matched_k3
        rows.append(dict(dimension=dim, readout=readout, n_items=g.item_id.nunique(),
                         r_expert=re_, r_turker=rc, diff=re_ - rc,
                         diff_lo=lo, diff_hi=hi,
                         signif=bool(np.isfinite(lo) and (lo > 0 or hi < 0)),
                         ceiling_expert=ceil.get("expert"), ceiling_turker=ceil.get("turker"),
                         pct_of_expert_ceiling=re_ / ceil.get("expert"),
                         pct_of_turker_ceiling=rc / ceil.get("turker")))

out = pd.DataFrame(rows)
os.makedirs("results/judge", exist_ok=True)
out.to_csv("results/judge/pool_contrast.csv", index=False)
print()
print(out[out.readout == READOUT][
    ["dimension", "n_items", "r_expert", "r_turker", "diff", "diff_lo", "diff_hi", "signif"]
].round(3).to_string(index=False))
print()
print("As a fraction of each pool's achievable ceiling (matched k=3):")
print(out[out.readout == READOUT][
    ["dimension", "pct_of_expert_ceiling", "pct_of_turker_ceiling"]].round(3).to_string(index=False))
