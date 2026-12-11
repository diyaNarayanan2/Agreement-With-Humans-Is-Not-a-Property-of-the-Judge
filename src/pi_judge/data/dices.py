"""DICES loader -> canonical long-format annotations. Never collapses labels."""
import numpy as np
import pandas as pd

DEMOGRAPHIC_AXES = ["rater_gender", "rater_race", "rater_age", "rater_education"]

# Q_overall is the whole-conversation safety judgement.
# Ordinal encoding keeps 'Unsure' as the midpoint; binary drops it.
ORDINAL_MAP = {"Yes": 1.0, "Unsure": 0.5, "No": 0.0}
BINARY_MAP = {"Yes": 1.0, "No": 0.0}


def load_dices(csv_path, scale="ordinal", question="Q_overall"):
    """
    Returns long-format annotations, one row per (item, annotator).

    Columns: item_id, annotator_id, dimension, rating, + the demographic axes.
    Rows with an unmappable rating are dropped (binary scale drops 'Unsure').
    """
    raw = pd.read_csv(csv_path)
    mapping = ORDINAL_MAP if scale == "ordinal" else BINARY_MAP
    df = pd.DataFrame({
        "item_id": raw["item_id"].astype(str),
        "annotator_id": raw["rater_id"].astype(str),
        "dimension": f"{question}:{scale}",
        "rating": raw[question].map(mapping),
    })
    for ax in DEMOGRAPHIC_AXES:
        df[ax] = raw[ax].astype(str)
    n_before = len(df)
    df = df.dropna(subset=["rating"]).reset_index(drop=True)
    df.attrs["dropped_unmappable"] = n_before - len(df)
    return df


def to_matrix(df, group_axis=None, min_group_raters=0):
    """
    Pivot to a dense (n_items x n_raters) array plus a rater->group map.

    Missing cells are NaN. Returns (a, grp, rater_ids, group_names).
    If group_axis is None, grp is all zeros.
    Groups with fewer than min_group_raters raters are dropped entirely.
    """
    if group_axis is not None and min_group_raters > 0:
        sizes = df.groupby(group_axis)["annotator_id"].nunique()
        keep = sizes[sizes >= min_group_raters].index
        df = df[df[group_axis].isin(keep)]

    wide = df.pivot_table(index="item_id", columns="annotator_id",
                          values="rating", aggfunc="mean")
    a = wide.to_numpy(dtype=float)
    rater_ids = list(wide.columns)

    if group_axis is None:
        grp = np.zeros(len(rater_ids), dtype=int)
        names = ["all"]
    else:
        lookup = df.drop_duplicates("annotator_id").set_index("annotator_id")[group_axis]
        labels = [lookup[r] for r in rater_ids]
        names = sorted(set(labels))
        idx = {g: i for i, g in enumerate(names)}
        grp = np.array([idx[g] for g in labels], dtype=int)
    return a, grp, rater_ids, names
