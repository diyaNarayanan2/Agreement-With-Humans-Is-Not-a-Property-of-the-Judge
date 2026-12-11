"""
Krippendorff's alpha with an ordinal difference function.

Needed because SPEC-H3-provenance.md 10 requires chance-corrected agreement rather than
raw exact-match, and because it is the statistic the comparable literature reports for
SummEval -- which makes it the instrument for cross-checking our data against published
numbers (see SUMMEVAL-AUDIT.md).
"""
import numpy as np


def krippendorff_ordinal(ratings):
    """
    ratings : (n_units x n_raters) array, NaN for missing.
    Returns alpha in [-1, 1]. Units with fewer than 2 ratings are skipped.
    """
    finite = ratings[np.isfinite(ratings)]
    if finite.size == 0:
        return np.nan
    vals = np.unique(finite)
    V = len(vals)
    if V < 2:
        return np.nan
    idx = {v: i for i, v in enumerate(vals)}

    # coincidence matrix
    o = np.zeros((V, V))
    for row in ratings:
        r = row[np.isfinite(row)]
        nu = len(r)
        if nu < 2:
            continue
        cnt = np.zeros(V)
        for x in r:
            cnt[idx[x]] += 1
        for c in range(V):
            if cnt[c] == 0:
                continue
            for k in range(V):
                o[c, k] += cnt[c] * (cnt[k] - (1 if c == k else 0)) / (nu - 1)

    nc = o.sum(axis=1)
    n = nc.sum()
    if n < 2:
        return np.nan

    e = np.empty((V, V))
    for c in range(V):
        for k in range(V):
            e[c, k] = nc[c] * (nc[k] - (1 if c == k else 0)) / (n - 1)

    # ordinal metric: squared distance through the intervening rank mass
    d = np.empty((V, V))
    for c in range(V):
        for k in range(V):
            lo, hi = min(c, k), max(c, k)
            d[c, k] = (nc[lo:hi + 1].sum() - (nc[c] + nc[k]) / 2.0) ** 2

    denom = (d * e).sum()
    return float(1 - (d * o).sum() / denom) if denom > 0 else np.nan
