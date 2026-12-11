"""
SummEval loader -> canonical long-format annotations. Never collapses labels.

Source: the already-paired `model_annotations.aligned.paired.jsonl` (1,600 rows =
16 systems x 100 CNN/DM articles, 3 experts + 5 crowdworkers per item, integer 1-5).

Three facts established by audit, all of which the loader encodes:

1. **The source article ships with the file** (`text`, median ~2,180 chars, plus 11
   references). `SPEC-H3-provenance.md` §3's warning that CNN/DailyMail must be fetched
   separately and run through `pair_data.py` does not apply to this paired release.
2. **Expert list position is a stable annotator identity.** Position means on coherence
   are 3.80 / 3.39 / 3.05 (spread 0.76) and on relevance 3.91 / 3.98 / 3.44 -- real rater
   main effects. So expert annotator IDs ARE recoverable, which is what `R_1` vs `R_k`
   needs (CLAUDE.md §7.3).
3. **Crowdworker position is NOT an identity.** Position means differ by only 0.03-0.04
   on every dimension: the five are exchangeable. Crowd IDs are unrecoverable, so crowd
   ratings must be treated as anonymous draws and never rater-centred.
"""
import json
import numpy as np
import pandas as pd

DIMENSIONS = ["coherence", "consistency", "fluency", "relevance"]


def load_summeval(jsonl_path, pools=("expert", "turker"), dimensions=None):
    """
    Returns long-format annotations, one row per (item, annotator, dimension).

    Columns: item_id, cluster_id, system_id, annotator_id, pool, dimension, rating,
             annotator_id_is_stable.

    `cluster_id` is the source article (100 of them, 16 systems each) and is the CV
    grouping unit -- splitting an article across folds leaks.
    """
    dims = dimensions or DIMENSIONS
    docs = {}
    recs = []
    with open(jsonl_path) as fh:
        for line in fh:
            r = json.loads(line)
            cid = docs.setdefault(r["filepath"], f"doc{len(docs):03d}")
            for pool in pools:
                key = "expert_annotations" if pool == "expert" else "turker_annotations"
                stable = pool == "expert"
                for pos, ann in enumerate(r[key]):
                    for d in dims:
                        # `id` is the SOURCE ARTICLE id, shared by all 16 systems, so it
                        # must be combined with model_id to identify a summary.
                        recs.append((f"summeval:{r['id']}:{r['model_id']}", cid, r["model_id"],
                                     f"{pool}{pos}" if stable else f"{pool}_anon{pos}",
                                     pool, d, float(ann[d]), stable))
    return pd.DataFrame.from_records(recs, columns=[
        "item_id", "cluster_id", "system_id", "annotator_id", "pool",
        "dimension", "rating", "annotator_id_is_stable"])


def load_texts(jsonl_path):
    """Item-level table: source article, candidate summary, references."""
    docs, recs = {}, []
    with open(jsonl_path) as fh:
        for line in fh:
            r = json.loads(line)
            cid = docs.setdefault(r["filepath"], f"doc{len(docs):03d}")
            recs.append(dict(item_id=f"summeval:{r['id']}:{r['model_id']}", cluster_id=cid,
                             system_id=r["model_id"], prompt_text=r["text"],
                             response_text=r["decoded"], references=r["references"]))
    return pd.DataFrame(recs)


def to_matrix(df, dimension, pool="expert"):
    """Pivot one (dimension, pool) to (n_items x n_raters). Complete for experts (3)."""
    sub = df[(df.dimension == dimension) & (df.pool == pool)]
    wide = sub.pivot_table(index="item_id", columns="annotator_id",
                           values="rating", aggfunc="mean")
    a = wide.to_numpy(dtype=float)
    return a, np.zeros(a.shape[1], dtype=int), list(wide.columns), list(wide.index)
