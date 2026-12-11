"""
Scale ladder: does judge capability buy agreement with BOTH human pools, or only one?

Prediction: correlation with the expert pool rises with model size, while correlation
with the crowd pool stays pinned near zero -- because there is no content-predictable
signal in the crowd labels for a better model to find. If that holds, "the judge is too
weak" is not available as an explanation for the crowd result.

Reads every results/judge/summeval_scores_Qwen*.csv, writes results/judge/scale_ladder.csv
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd

DIMS = ["coherence", "consistency", "fluency", "relevance"]
SRC = "data/raw/summeval/model_annotations.aligned.paired.jsonl"

E, T, SYS, IDS = {}, {}, [], []
for line in open(SRC):
    r = json.loads(line)
    IDS.append(f"summeval:{r['id']}:{r['model_id']}")
    SYS.append(r["model_id"])
    for d in DIMS:
        E.setdefault(d, []).append(np.mean([a[d] for a in r["expert_annotations"]]))
        T.setdefault(d, []).append(np.mean([a[d] for a in r["turker_annotations"]]))
E = {k: np.array(v) for k, v in E.items()}
T = {k: np.array(v) for k, v in T.items()}
SYS = pd.Series(SYS)


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 10 else np.nan


def eta2(y, g):
    y = pd.Series(y)
    return float(np.var(y.groupby(g).transform("mean")) / np.var(y))


def params_b(model_name):
    """Parse from the full model name in the `judge` column, NOT the filename slug:
    the slug strips '.', so Qwen2.5-0.5B -> 'Qwen25-05B' and 0.5B misparses as 5."""
    m = re.search(r"(\d+(?:\.\d+)?)B", model_name)
    return float(m.group(1)) if m else np.nan


files = sorted(glob.glob("results/judge/summeval_scores_Qwen*.csv"))
files = [f for f in files if "_smoke" not in f and "_n" not in f]
if not files:
    sys.exit("no per-model score files yet -- run: uv run modal run modal_judge.py --ladder")

rows = []
for f in files:
    j = pd.read_csv(f)
    slug = os.path.basename(f).replace("summeval_scores_", "").replace(".csv", "")
    full_name = j.judge.iloc[0]                      # e.g. "Qwen/Qwen2.5-0.5B-Instruct"
    w = j.pivot_table(index="item_id", columns="dimension", values="r2_ev").reindex(IDS)
    for d in DIMS:
        v = w[d].values
        rows.append(dict(model=slug, params_b=params_b(full_name), dimension=d,
                         r_expert=corr(v, E[d]), r_crowd=corr(v, T[d]),
                         eta2_system=eta2(v, SYS)))

out = pd.DataFrame(rows).sort_values(["params_b", "dimension"])
out.to_csv("results/judge/scale_ladder.csv", index=False)

print("Correlation with each human pool, by judge size (r2_ev readout)\n")
for col, label in [("r_expert", "vs EXPERT pool"), ("r_crowd", "vs CROWD pool"),
                   ("eta2_system", "system-level signal (eta^2)")]:
    piv = out.pivot_table(index="params_b", columns="dimension", values=col)
    piv["mean"] = piv.mean(axis=1)
    print(f"{label}:")
    print(piv.round(3).to_string())
    print()

m = out.groupby("params_b")[["r_expert", "r_crowd"]].mean()
print("Headline: mean across dimensions")
print(m.round(3).to_string())
if len(m) > 1:
    print(f"\n  expert: {m.r_expert.iloc[0]:+.3f} -> {m.r_expert.iloc[-1]:+.3f}  "
          f"(delta {m.r_expert.iloc[-1] - m.r_expert.iloc[0]:+.3f})")
    print(f"  crowd : {m.r_crowd.iloc[0]:+.3f} -> {m.r_crowd.iloc[-1]:+.3f}  "
          f"(delta {m.r_crowd.iloc[-1] - m.r_crowd.iloc[0]:+.3f})")
print("\n-> results/judge/scale_ladder.csv")
