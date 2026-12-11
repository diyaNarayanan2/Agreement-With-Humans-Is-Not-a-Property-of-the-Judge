"""
HANNA loader -> canonical long-format annotations. Never collapses labels.

Two structural facts about HANNA that the loader must handle, both established by the
audit in HANNA-AUDIT.md:

1. `Prompt` is the CV grouping unit, not `Story ID`. 1,056 items = 96 prompts x 11
   generators; splitting a prompt across folds leaks.
2. The design is badly unbalanced (3 of only 22 workers per item; the top 3 workers
   supply 79% of rows) and rater main effects are enormous -- per-worker mean Coherence
   spans 1.97 to 4.39 on a 1-5 scale. Estimating reliability without removing them gives
   a NEGATIVE R_1 for Coherence and an undefined ceiling. `center_raters=True` (the
   default) subtracts each worker's own mean.
"""
import numpy as np
import pandas as pd

DIMENSIONS = ["Relevance", "Coherence", "Empathy", "Surprise",
              "Engagement", "Complexity"]


def load_hanna(csv_path, dimensions=None, center_raters=True):
    """
    Returns long-format annotations, one row per (item, annotator, dimension).

    Columns: item_id, cluster_id, system_id, annotator_id, dimension, rating,
             rating_raw.

    center_raters removes each worker's mean rating within each dimension. Keep it on
    for anything reliability-related; turn it off only to reproduce the uncorrected
    numbers.
    """
    raw = pd.read_csv(csv_path)
    dims = dimensions or DIMENSIONS
    prompt_ids = {p: f"p{i:03d}" for i, p in enumerate(sorted(raw["Prompt"].unique()))}

    frames = []
    for dim in dims:
        block = pd.DataFrame({
            "item_id": "hanna:" + raw["Story ID"].astype(str),
            "cluster_id": raw["Prompt"].map(prompt_ids),   # 96 prompts x 11 systems
            "system_id": raw["Model"].astype(str),
            "annotator_id": raw["Worker ID"].astype(str),
            "dimension": dim.lower(),
            "rating_raw": raw[dim].astype(float),
        })
        block["rating"] = block["rating_raw"]
        if center_raters:
            block["rating"] -= block.groupby("annotator_id")["rating_raw"].transform("mean")
        frames.append(block)

    df = pd.concat(frames, ignore_index=True).dropna(subset=["rating"])
    df.attrs["center_raters"] = center_raters
    return df


def to_matrix(df, dimension):
    """
    Pivot one dimension to a dense (n_items x n_raters) array. ~86% missing by
    construction: 3 of 22 workers rate each item.

    Returns (a, grp, rater_ids, item_ids). grp is all-zeros -- HANNA ships no rater
    demographics, so the stratified contrast used on DICES is not available here.
    """
    sub = df[df.dimension == dimension.lower()]
    wide = sub.pivot_table(index="item_id", columns="annotator_id",
                           values="rating", aggfunc="mean")
    a = wide.to_numpy(dtype=float)
    return a, np.zeros(a.shape[1], dtype=int), list(wide.columns), list(wide.index)
