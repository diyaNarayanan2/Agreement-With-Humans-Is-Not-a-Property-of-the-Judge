"""
Parallel-forms reliability: R_k estimated as the correlation between two DISJOINT
k-rater means. Makes no Spearman-Brown assumption -- SB is the hypothesis under test,
so it must not appear anywhere in the estimator.

Raters are drawn PER ITEM from the raters who actually rated that item, so the
estimator is correct for incomplete designs (DICES-990 is ~58% missing) and reduces
to fixed-set sampling on complete ones (DICES-350).

Sampling modes:
  random  -- both halves drawn from all raters (what the field does implicitly)
  within  -- both halves from ONE demographic stratum
  cross   -- halves from TWO DIFFERENT strata
"""
import numpy as np

DEFAULT_KS = [1, 2, 3, 5, 8, 10, 20]
MIN_ITEMS = 30          # below this, a draw is not worth correlating


def spearman_brown(R1, k):
    if R1 is None or not np.isfinite(R1):
        return np.nan
    return k * R1 / (1 + (k - 1) * R1)


def _corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < MIN_ITEMS:
        return np.nan
    xv, yv = x[m], y[m]
    if xv.std() < 1e-12 or yv.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _draw_means(a, pool, n_take, rng):
    """
    Per item, randomly order that item's valid raters within `pool` and take the
    first n_take. Returns (values (n_items, n_take), ok mask) -- ok marks items with
    at least n_take valid raters available.
    """
    r = np.where(pool, rng.random(a.shape), np.inf)
    order = np.argsort(r, axis=1)
    ok = pool.sum(axis=1) >= n_take
    vals = np.take_along_axis(a, order[:, :n_take], axis=1)
    return vals, ok


def parallel_forms_Rk(a, grp, k, mode, n_draw, rng):
    """Mean over n_draw disjoint-half splits of corr(mean_A, mean_B). NaN if infeasible."""
    valid = np.isfinite(a)
    G = int(grp.max()) + 1
    vals = []
    for _ in range(n_draw):
        if mode in ("random", "within"):
            if mode == "random":
                pool = valid
            else:
                sizes = [(grp == g).sum() for g in range(G)]
                feasible = [g for g in range(G) if sizes[g] >= 2 * k]
                if not feasible:
                    return np.nan
                g = feasible[rng.integers(len(feasible))]
                pool = valid & (grp == g)[None, :]
            both, ok = _draw_means(a, pool, 2 * k, rng)
            if ok.sum() < MIN_ITEMS:
                return np.nan
            mA = np.where(ok, both[:, :k].mean(1), np.nan)
            mB = np.where(ok, both[:, k:].mean(1), np.nan)

        elif mode == "cross":
            sizes = [(grp == g).sum() for g in range(G)]
            feasible = [g for g in range(G) if sizes[g] >= k]
            if len(feasible) < 2:
                return np.nan
            g1, g2 = rng.choice(feasible, 2, replace=False)
            vA, okA = _draw_means(a, valid & (grp == g1)[None, :], k, rng)
            vB, okB = _draw_means(a, valid & (grp == g2)[None, :], k, rng)
            ok = okA & okB
            if ok.sum() < MIN_ITEMS:
                return np.nan
            mA = np.where(ok, vA.mean(1), np.nan)
            mB = np.where(ok, vB.mean(1), np.nan)
        else:
            raise ValueError(f"unknown mode {mode!r}")

        r_ = _corr(mA, mB)
        if np.isfinite(r_):
            vals.append(r_)
    return float(np.mean(vals)) if vals else np.nan


def sweep(a, grp, mode, ks=DEFAULT_KS, n_draw=200, seed=7):
    """Returns (R1, rows) with rows = [(k, observed, sb_predicted, divergence)]."""
    rng = np.random.default_rng(seed)
    R1 = parallel_forms_Rk(a, grp, 1, mode, n_draw, rng)
    rows = []
    for k in ks:
        obs = parallel_forms_Rk(a, grp, k, mode, n_draw, rng)
        rows.append((k, obs, spearman_brown(R1, k), obs - spearman_brown(R1, k)))
    return R1, rows


def bootstrap_divergence(a, grp, k, mode, n_boot=200, n_draw=25, seed=3):
    """
    Bootstrap over ITEMS -> (mean, lo, hi) for observed R_k minus its SB prediction.
    Items are the resampling unit: the same rater pool rates every item, so items
    are the independent replicates.
    """
    n_items = a.shape[0]
    vals = []
    for bi in range(n_boot):
        rb = np.random.default_rng(seed * 100003 + bi)
        ab = a[rb.integers(0, n_items, n_items)]
        r1 = parallel_forms_Rk(ab, grp, 1, mode, n_draw, rb)
        ok = parallel_forms_Rk(ab, grp, k, mode, n_draw, rb)
        d = ok - spearman_brown(r1, k)
        if np.isfinite(d):
            vals.append(d)
    if len(vals) < 20:
        return np.nan, np.nan, np.nan
    return (float(np.mean(vals)),
            *[float(x) for x in np.percentile(vals, [2.5, 97.5])])


def permute_groups(grp, rng):
    """Null control: shuffle the rater->group map. Cross-group structure must vanish."""
    return np.asarray(rng.permutation(grp))


def bootstrap_contrast(a, grp, k, n_boot=150, n_draw=20, seed=5):
    """
    Paired bootstrap over items. Within and cross divergences are computed on the
    SAME resampled items each iteration, so the within-minus-cross gap is a paired
    contrast and its CI is the right test for population-dependence of R_k.

    Returns dict of (mean, lo, hi) for 'within', 'cross', 'random', 'gap'.
    """
    n_items = a.shape[0]
    acc = {"within": [], "cross": [], "random": [], "gap": []}
    for bi in range(n_boot):
        rb = np.random.default_rng(seed * 100003 + bi)
        ab = a[rb.integers(0, n_items, n_items)]
        d = {}
        for mode in ("within", "cross", "random"):
            r1 = parallel_forms_Rk(ab, grp, 1, mode, n_draw, rb)
            ok = parallel_forms_Rk(ab, grp, k, mode, n_draw, rb)
            d[mode] = ok - spearman_brown(r1, k)
        if not all(np.isfinite(v) for v in d.values()):
            continue
        for mode in ("within", "cross", "random"):
            acc[mode].append(d[mode])
        acc["gap"].append(d["within"] - d["cross"])
    out = {}
    for key, v in acc.items():
        if len(v) < 20:
            out[key] = (np.nan, np.nan, np.nan)
        else:
            out[key] = (float(np.mean(v)),
                        *[float(x) for x in np.percentile(v, [2.5, 97.5])])
    return out
