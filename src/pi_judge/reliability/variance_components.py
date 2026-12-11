"""
Group variance decomposition for rater strata.

Splits demographic disagreement into the two components that behave differently
under aggregation:

  MAIN effect        strata differ in overall severity ("where the threshold sits").
                     Absorbed by the aggregate. Does NOT affect reliability.
  GROUP x ITEM       strata disagree about WHICH items are unsafe.
                     This is the only component that can break Spearman-Brown.

The raw interaction estimate is inflated by the sampling variance of a group mean
(sigma_within^2 / n_g), so it is noise-corrected before being reported.
"""
import numpy as np


def group_variance_decomposition(a, grp):
    """
    a   : (n_items x n_raters) ratings, NaN where absent
    grp : (n_raters,) stratum index

    Returns dict with main_effects, var_main, var_interaction_raw,
    sampling_noise, var_interaction_corrected, var_between_items, and the
    corrected interaction as a fraction of between-item variance.
    """
    G = int(grp.max()) + 1
    n_items = a.shape[0]
    gm = np.full((n_items, G), np.nan)
    ng = np.full((n_items, G), np.nan)
    within = []
    for g in range(G):
        sub = a[:, grp == g]
        cnt = np.isfinite(sub).sum(axis=1)
        with np.errstate(invalid="ignore"):
            gm[:, g] = np.where(cnt >= 2, np.nanmean(sub, axis=1), np.nan)
            v = np.nanvar(sub, axis=1, ddof=1)
        ng[:, g] = np.where(cnt >= 2, cnt, np.nan)
        within.append(v[np.isfinite(v)])

    sigma_w2 = float(np.mean(np.concatenate(within)))
    item_mean = np.nanmean(gm, axis=1)
    grand = np.nanmean(gm)
    main = np.nanmean(gm, axis=0) - grand
    inter = gm - item_mean[:, None] - main[None, :]

    raw = float(np.nanvar(inter))
    # a residual is a contrast across G strata, so the sampling term carries (G-1)/G
    noise = float(np.nanmean(sigma_w2 / ng)) * (G - 1) / G
    corrected = max(raw - noise, 0.0)
    between = float(np.nanvar(item_mean))

    return dict(n_strata=G, main_effects=main, var_main=float(np.nanvar(main)),
                main_spread=float(main.max() - main.min()),
                var_interaction_raw=raw, sampling_noise=noise,
                var_interaction_corrected=corrected, var_between_items=between,
                interaction_ratio=corrected / between if between > 0 else np.nan,
                main_ratio=float(np.nanvar(main)) / between if between > 0 else np.nan)
