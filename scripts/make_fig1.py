"""
Figure 1 -- the paper's whole argument in one panel.

Encoding: COLOUR = which human panel the judge is scored against.
          LINE STYLE = who is doing the predicting (solid = the judge, dashed = a human
          from that same panel, leave-one-rater-out).

The point: the crowd panel is perfectly predictable BY CROWDWORKERS (dashed orange, 0.62).
It is the judge -- and, per Table 1, an expert panel too -- that cannot recover it from the
summary text. So the flat orange line is not judge weakness; scaling 64x does not move it.

Palette: dataviz reference slots 1-2, all checks pass in light mode
(CVD dE 24.7, normal-vision dE 33.6, contrast >= 3:1 for both).
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2dd"
EXPERT, CROWD = "#2a78d6", "#eb6834"

lad = pd.read_csv("results/judge/scale_ladder.csv")
base = pd.read_csv("results/judge/baselines.csv")

g = lad.groupby("params_b")[["r_expert", "r_crowd"]].mean().sort_index()
x = g.index.values
h_exp = base.human_expert.mean()      # one expert vs the rest of the expert panel
h_crd = base.human_crowd.mean()       # one crowdworker vs the rest of the crowd panel

fig, ax = plt.subplots(figsize=(5.4, 1.95))
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
ax.tick_params(colors=MUTED, labelsize=7, length=2.5)
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# human baselines: what a member of each panel achieves against their own panel
ax.axhline(h_exp, color=EXPERT, lw=1.5, ls=(0, (5, 3)), alpha=0.85, zorder=2)
ax.axhline(h_crd, color=CROWD,  lw=1.5, ls=(0, (5, 3)), alpha=0.85, zorder=2)
ax.text(0.46, h_exp + 0.018, "a human expert", color=EXPERT, fontsize=7.5, va="bottom")
ax.text(0.46, h_crd + 0.018, "a crowdworker", color=CROWD, fontsize=7.5, va="bottom")

ax.plot(x, g.r_expert, color=EXPERT, lw=2.0, marker="o", ms=5,
        mec=SURFACE, mew=1.2, zorder=4)
ax.plot(x, g.r_crowd,  color=CROWD,  lw=2.0, marker="o", ms=5,
        mec=SURFACE, mew=1.2, zorder=4)
ax.annotate("the judge", (x[-1], g.r_expert.iloc[-1]), textcoords="offset points",
            xytext=(9, 0), color=EXPERT, fontsize=7.5, fontweight="bold", va="center")
ax.annotate("the judge", (x[-1], g.r_crowd.iloc[-1]), textcoords="offset points",
            xytext=(9, 0), color=CROWD, fontsize=7.5, fontweight="bold", va="center")

ax.set_xscale("log")
ax.set_xticks(x); ax.set_xticklabels([f"{v:g}B" for v in x])
ax.minorticks_off()
ax.set_xlim(0.42, 62)
ax.set_ylim(0, 0.86)
ax.set_xlabel("judge size (parameters, log scale)", fontsize=7.5, color=MUTED)
ax.set_ylabel("correlation with the\npanel's mean rating", fontsize=7.5, color=MUTED)
# No legend box: all four lines are directly labelled and the caption states the
# encoding. In a two-page paper the box is ~4 lines of vertical space for no
# information the labels do not already carry.
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/fig1_scale_ladder.pdf", facecolor=SURFACE, bbox_inches="tight")
fig.savefig("figures/fig1_scale_ladder.png", dpi=220, facecolor=SURFACE, bbox_inches="tight")

print("mean across the four dimensions")
print(g.round(3).to_string())
print(f"\nhuman baselines: expert panel {h_exp:.3f} | crowd panel {h_crd:.3f}")
print(f"scaling 0.5B -> 32B:  expert {g.r_expert.iloc[0]:.3f} -> {g.r_expert.iloc[-1]:.3f} "
      f"({g.r_expert.iloc[-1]-g.r_expert.iloc[0]:+.3f})   "
      f"crowd {g.r_crowd.iloc[0]:.3f} -> {g.r_crowd.iloc[-1]:.3f} "
      f"({g.r_crowd.iloc[-1]-g.r_crowd.iloc[0]:+.3f})")
print("\nwrote figures/fig1_scale_ladder.{pdf,png}")
