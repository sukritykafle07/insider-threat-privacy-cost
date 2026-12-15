"""Paired significance tests over the 15 cross-validation folds."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_test(res, a, b, metric="auprc"):
    """Wilcoxon signed-rank test of condition a vs b over the same (seed, fold) pairs.

    res: per-fold results with columns seed, fold, condition and `metric`.
    Returns the mean difference (a - b), the number of folds where a was better and p.
    """
    A = res[res.condition == a].sort_values(["seed", "fold"])[metric].values
    B = res[res.condition == b].sort_values(["seed", "fold"])[metric].values
    if len(A) == 0 or len(A) != len(B):
        return None
    d = A - B
    try:
        p = wilcoxon(A, B).pvalue
    except ValueError:                     # all differences zero
        p = 1.0
    return dict(a=a, b=b, metric=metric, mean_diff=d.mean(), sd_diff=d.std(),
                wins_a=int((d > 0).sum()), n=len(d), p=p)


def holm(pvalues):
    """Holm-Bonferroni step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m, running, adj = len(p), 0.0, np.empty(len(p))
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def supported(row, alpha=0.05, min_consistent=12):
    """A difference counts only if Holm p < 0.05 AND the same side wins in >= 12 of 15 folds."""
    consistent = row["wins_a"] >= min_consistent or row["wins_a"] <= row["n"] - min_consistent
    return bool(row["p_holm"] < alpha and consistent)


def run_tests(res, pairs, metric="auprc"):
    """Run a list of (label, a, b) comparisons and Holm-correct them together."""
    rows = []
    for label, a, b in pairs:
        r = paired_test(res, a, b, metric)
        if r:
            rows.append(dict(question=label, **r))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
        out["supported"] = out.apply(supported, axis=1)
    return out
