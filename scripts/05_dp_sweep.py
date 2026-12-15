"""Step 5: does the cost of DP depend on the training setup? (thesis Section 4.6, Table 4.4)

For epsilon = inf (clipping only), 8 and 4, every combination of
    epochs {10, 30, 60} x expected batch {64, 128, 320} x clipping norm C {0.1, 1.0}
is run on the same 15 folds. For each target epsilon Opacus recomputes sigma so that the
planned number of epochs spends exactly that budget (delta = 1e-5).

The best setting is chosen on mean TEST AUPRC, so it is an optimistic upper bound and is
reported descriptively. The default (30 epochs / batch 64 / C 1.0) reproduces the main run.
Also saves threshold-free per-scenario AUROC / AUPRC (scenario-s insiders vs normal users).
Resumable. Runtime: about 20-40 minutes on CPU (--quick: 5-10 minutes).

Usage:  python scripts/05_dp_sweep.py --data-dir data --out results/dp_sweep
"""
import argparse
import itertools
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import data  # noqa: E402
from insider_privacy.evaluation import cv_splits, metrics, pick_threshold, scale, seed_everything  # noqa: E402
from insider_privacy.models import predict  # noqa: E402
from insider_privacy.stats import holm  # noqa: E402
from insider_privacy.training import dp_name, run_dp_mlp  # noqa: E402

EPS_LIST = [None, 8, 4]
DEFAULT = (30, 64, 1.0)
label = lambda e: "inf" if e is None else str(e)


def scen_metrics(p, y, users, scen, s):
    """Threshold-free: scenario-s insiders vs all normal users in this test fold."""
    sc = np.array([scen.get(u, 0) for u in users])
    keep = (y == 0) | (sc == s)
    if y[keep].sum() == 0:
        return np.nan, np.nan
    return roc_auc_score(y[keep], p[keep]), average_precision_score(y[keep], p[keep])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/dp_sweep")
    ap.add_argument("--quick", action="store_true", help="small grid for a first test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    grid = (list(itertools.product([30], [64, 128], [0.1, 1.0])) if args.quick else
            list(itertools.product([10, 30, 60], [64, 128, 320], [0.1, 1.0])))

    df, USERS, Y, BEH, _ = data.load_features(args.data_dir)
    SCEN = data.load_scenarios(args.data_dir, USERS, Y)
    X30 = df[BEH].fillna(0).values.astype(np.float32)
    users = np.array([str(u) for u in USERS])

    raw_f = os.path.join(args.out, "per_fold.csv")
    res = pd.read_csv(raw_f, dtype={"eps": str}) if os.path.exists(raw_f) else pd.DataFrame()
    key = lambda e, ep, b, c, s, f: (str(e), int(ep), int(b), float(c), int(s), int(f))
    done = set(key(r.eps, r.epochs, r.batch, r.clip_C, r.seed, r.fold) for r in res.itertuples()) if len(res) else set()

    for seed, fold, tr_i, va_i, te in cv_splits(X30, Y):
        need = [(e, ep, b, c) for e in EPS_LIST for (ep, b, c) in grid
                if key(label(e), ep, b, c, seed, fold) not in done]
        if not need:
            continue
        t0 = time.time()
        ytr, yva, yte = Y[tr_i], Y[va_i], Y[te]
        Xtr, Xva, Xte = scale(X30, tr_i, va_i, te)
        rows = []
        for e, ep, b, c in need:
            seed_everything(seed, fold, dp_name(e))              # same seed as the main run
            model, spent, sigma, best_ep = run_dp_mlp(Xtr, ytr, Xva, yva, e, epochs=ep, batch=b, clip=c)
            pt = predict(model, Xte)
            m, _ = metrics(yte, pt, pick_threshold(predict(model, Xva), yva))
            row = dict(eps=label(e), epochs=ep, batch=b, clip_C=c, seed=seed, fold=fold,
                       sigma=sigma, eps_spent=spent, best_epoch=best_ep, **m)
            for s in (1, 2, 3):
                row[f"s{s}_auroc"], row[f"s{s}_auprc"] = scen_metrics(pt, yte, users[te], SCEN, s)
            rows.append(row)
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(raw_f, index=False)
        print(f"seed {seed} fold {fold}: {len(need)} runs in {time.time() - t0:.0f}s")
    res = pd.read_csv(raw_f, dtype={"eps": str})

    g = res.groupby(["eps", "epochs", "batch", "clip_C"])
    summ = g.agg(auprc=("auprc", "mean"), auprc_sd=("auprc", "std"), auroc=("auroc", "mean"),
                 precision=("precision", "mean"), recall=("recall", "mean"), sigma=("sigma", "mean"),
                 s2_auroc=("s2_auroc", "mean"), s2_auprc=("s2_auprc", "mean"),
                 best_epoch=("best_epoch", "median"), n=("fold", "count")).round(3).reset_index()
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(summ.sort_values(["eps", "auprc"], ascending=[True, False]).to_string(index=False))

    def per_fold(eps, ep, b, c):
        d = res[(res.eps == eps) & (res.epochs == ep) & (res.batch == b) & (res.clip_C == c)]
        return d.sort_values(["seed", "fold"]).auprc.values

    tests = []
    for e in [x for x in summ.eps.unique() if x != "inf"]:
        s_e = summ[summ.eps == e]
        best = s_e.loc[s_e.auprc.idxmax()]
        cfg = (best.epochs, best.batch, best.clip_C)
        pairs = [("best ε setting vs clip-only, same setting", per_fold(e, *cfg), per_fold("inf", *cfg))]
        if tuple(cfg) != DEFAULT:
            pairs.append(("best ε setting vs default ε setting", per_fold(e, *cfg), per_fold(e, *DEFAULT)))
        for lab, A, B in pairs:
            if len(A) != 15 or len(B) != 15:
                continue
            d = A - B
            try:
                p = wilcoxon(A, B).pvalue
            except ValueError:
                p = 1.0
            se = np.sqrt((1 / 15 + 200 / 640) * d.var(ddof=1))   # corrected resampled t (Nadeau & Bengio)
            tests.append(dict(eps=e, setting=f"{int(cfg[0])} ep / batch {int(cfg[1])} / C {cfg[2]}",
                              comparison=lab, mean_diff=round(d.mean(), 3), wins=int((d > 0).sum()), p=p,
                              ci95_low=round(d.mean() - 2.145 * se, 3), ci95_high=round(d.mean() + 2.145 * se, 3)))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["holm_p"] = holm(tests.p.values).round(4)
        tests.to_csv(os.path.join(args.out, "tests.csv"), index=False)
        print("\nBest setting is chosen on test data: treat as an optimistic bound.")
        print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
