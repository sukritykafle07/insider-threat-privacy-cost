"""Step 6: does early departure (tenure) inflate detection? (thesis Section 4.9, Table 4.7)

CERT r4.2 insiders leave earlier than normal users, and the main features are totals over
each user's whole period of activity, so part of their signal may be "how long was this user
here" rather than behaviour.

Part A  Tenure from the logon log (active days, first and last day) by group, and a Random
        Forest on several feature sets (all 30, no personality, personality only, tenure only,
        30 + tenure). Here the RF is trained on the whole training fold (no validation split),
        so its reference score is 0.966 rather than 0.961.
Part B  The same 30 features with all 15 count features divided by the user's number of
        active days (ratios and personality unchanged), then RF, MLP, FedAvg LDAP (300 rounds)
        and DP-SGD (clip only, epsilon 8) with the main protocol. Results on the original
        features are read from results/main and results/training_budget (same folds).

Usage:  python scripts/06_tenure_check.py --data-dir data --out results/tenure
Runtime: about 40 minutes on CPU.
"""
import argparse
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import config as C  # noqa: E402
from insider_privacy import data, stats  # noqa: E402
from insider_privacy.features import tenure_table  # noqa: E402
from insider_privacy.evaluation import (cv_splits, metrics, pick_threshold, scale,  # noqa: E402
                                        scenario_recall, seed_everything)
from insider_privacy.models import predict  # noqa: E402
from insider_privacy.partitions import ldap_parts  # noqa: E402
from insider_privacy.training import dp_name, run_central_mlp, run_dp_mlp, run_fed  # noqa: E402

TEN = ["active_days", "last_day_n", "first_day_n"]
PAIRS = [("removing tenure (RF)", "RF centralised (orig)", "RF centralised (rates)"),
         ("removing tenure (MLP)", "MLP centralised (orig)", "MLP centralised (rates)"),
         ("removing tenure (FedAvg LDAP 300)", "FedAvg LDAP R300 (orig)", "FedAvg LDAP R300 (rates)"),
         ("removing tenure (DP ε=8)", "DP ε=8 (orig)", "DP ε=8 (rates)"),
         ("tenure still adds (RF)", "RF centralised (rates+tenure)", "RF centralised (rates)"),
         ("federation cost on rates", "MLP centralised (rates)", "FedAvg LDAP R300 (rates)"),
         ("privacy cost on rates", "DP clip only (rates)", "DP ε=8 (rates)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/tenure")
    ap.add_argument("--main-results", default="results/main/per_fold.csv")
    ap.add_argument("--budget-results", default="results/training_budget/per_fold.csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, USERS, Y, BEH, _ = data.load_features(args.data_dir)
    SCEN = data.load_scenarios(args.data_dir, USERS, Y)
    GROUP, _ = data.load_ldap_groups(args.data_dir)
    X30 = df[BEH].fillna(0).values.astype(np.float32)
    users = np.array([str(u) for u in USERS])
    y = Y
    Xdf = pd.DataFrame(X30, columns=BEH, index=users)

    # ── A. Tenure by group + Random Forest on feature sets ──────────────────
    ten = tenure_table(args.data_dir, users)
    grp = pd.Series(["normal" if y[i] == 0 else f"S{SCEN[users[i]]}" for i in range(len(users))], index=users)
    rows = []
    for c in ["active_days", "span_days", "first_day_n", "last_day_n"]:
        row = {"feature": c}
        for g in ["normal", "S1", "S2", "S3"]:
            v = ten.loc[grp[grp == g].index, c]
            row[g] = f"{v.median():.0f} [{v.quantile(.25):.0f}-{v.quantile(.75):.0f}]"
        for s in ["S1", "S2", "S3"]:
            row[f"p_{s}_vs_normal"] = mannwhitneyu(ten.loc[grp[grp == s].index, c],
                                                   ten.loc[grp[grp == "normal"].index, c]).pvalue
        rows.append(row)
    print("Tenure by group (median [IQR]):")
    print(pd.DataFrame(rows).to_string(index=False))

    psy = [c for c in BEH if c in ("O", "C", "E", "A", "N")]
    beh_only = [c for c in BEH if c not in psy]
    F = pd.concat([Xdf, ten[TEN]], axis=1)
    sets = {"All 30 main features (reference)": BEH, "30 features without personality (25)": beh_only,
            "Personality only (5)": psy, "Tenure only (3)": TEN, "30 features + tenure (33)": BEH + TEN,
            "25 behavioural (no personality) + tenure": beh_only + TEN}
    out = []
    for sname, cols in sets.items():
        for seed in C.SEEDS:
            for fold, (tr, te) in enumerate(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed).split(X30, y)):
                rf = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced",
                                            random_state=seed, n_jobs=-1)
                rf.fit(F.iloc[tr][cols].values, y[tr])
                p = rf.predict_proba(F.iloc[te][cols].values)[:, 1]
                top = set(np.argsort(-p)[:int(y[te].sum())])    # as many alerts as insiders in the fold
                rec = {}
                for s in (1, 2, 3):
                    idx = [i for i, u in enumerate(users[te]) if SCEN.get(u) == s]
                    rec[f"top_s{s}"] = np.mean([i in top for i in idx]) if idx else np.nan
                out.append(dict(features=sname, seed=seed, fold=fold, auprc=average_precision_score(y[te], p),
                                auroc=roc_auc_score(y[te], p), **rec))
    R = pd.DataFrame(out)
    sm = R.groupby("features", sort=False)[["auprc", "auroc", "top_s1", "top_s2", "top_s3"]].mean()
    sm.insert(1, "auprc_sd", R.groupby("features", sort=False).auprc.std())
    sm.to_csv(os.path.join(args.out, "rf_feature_sets.csv"))
    print("\nRandom Forest by feature set (15 folds):")
    print(sm.round(3).to_string())

    # ── B. Per-active-day rates ────────────────────────────────────────────
    days = ten.active_days.values.astype(np.float32)
    assert (days > 0).all(), "Some users have no active days"

    def is_count(c):
        if c in psy or "ratio" in c or any(k in c for k in ("avg", "mean", "std", "pct", "share", "frac")):
            return False
        return c.startswith(("total_", "after_hours_", "weekend_", "n_", "num_")) or \
            c.endswith(("_emails", "_count", "_events"))
    rate_cols = [c for c in BEH if is_count(c)]
    print(f"\nConverted to per-active-day rates ({len(rate_cols)}): {rate_cols}")
    Rdf = Xdf.copy()
    for c in rate_cols:
        Rdf[c] = Xdf[c].values / days
    XR = Rdf[BEH].values.astype(np.float32)
    XRT = np.hstack([XR, ten[TEN].values]).astype(np.float32)
    rho_o = np.mean([abs(spearmanr(Xdf[c], days)[0]) for c in rate_cols])
    rho_r = np.mean([abs(spearmanr(Rdf[c], days)[0]) for c in rate_cols])
    print(f"Mean |Spearman rho| of count features with active days: original {rho_o:.2f} -> rates {rho_r:.2f}")

    # name -> (features, kind, seed key)
    conds = {"RF centralised (orig)": (X30, "rf", "RF centralised"),
             "RF centralised (rates)": (XR, "rf", "RF centralised"),
             "RF centralised (rates+tenure)": (XRT, "rf", "RF centralised"),
             "MLP centralised (rates)": (XR, "mlp", "MLP centralised"),
             "FedAvg LDAP R300 (rates)": (XR, "fed", "FedAvg LDAP R300 E2"),
             "DP clip only (rates)": (XR, "dp0", dp_name(None)),
             "DP ε=8 (rates)": (XR, "dp8", dp_name(8))}
    if not GROUP:
        conds.pop("FedAvg LDAP R300 (rates)")

    raw_f = os.path.join(args.out, "rates_per_fold.csv")
    res = pd.read_csv(raw_f) if os.path.exists(raw_f) else pd.DataFrame()
    done = set(zip(res.seed, res.fold, res.condition)) if len(res) else set()
    for seed, fold, tr_i, va_i, te in cv_splits(X30, Y):
        need = [c for c in conds if (seed, fold, c) not in done]
        if not need:
            continue
        t0 = time.time()
        ytr, yva, yte = Y[tr_i], Y[va_i], Y[te]
        rows = []
        for name in need:
            X, kind, sn = conds[name]
            Xtr, Xva, Xte = scale(X, tr_i, va_i, te)
            seed_everything(seed, fold, sn)
            if kind == "rf":
                r = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced",
                                           random_state=seed, n_jobs=-1).fit(Xtr, ytr)
                pv, pt = r.predict_proba(Xva)[:, 1], r.predict_proba(Xte)[:, 1]
            elif kind == "mlp":
                m = run_central_mlp(Xtr, ytr, Xva, yva)
                pv, pt = predict(m, Xva), predict(m, Xte)
            elif kind == "fed":
                g = run_fed(Xtr, ytr, Xva, yva, ldap_parts(USERS[tr_i], GROUP), rounds=300)
                pv, pt = predict(g, Xva), predict(g, Xte)
            else:
                m, _, _, _ = run_dp_mlp(Xtr, ytr, Xva, yva, None if kind == "dp0" else 8)
                pv, pt = predict(m, Xva), predict(m, Xte)
            mt, yhat = metrics(yte, pt, pick_threshold(pv, yva))
            rows.append(dict(seed=seed, fold=fold, condition=name, auprc=mt["auprc"], auroc=mt["auroc"],
                             f1=mt["f1"], recall=mt["recall"], **scenario_recall(yhat, users[te], SCEN)))
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(raw_f, index=False)
        print(f"seed {seed} fold {fold}: {len(need)} conditions in {time.time() - t0:.0f}s")

    # original-feature results on the same folds
    orig = []
    main_res = pd.read_csv(args.main_results)
    for src, new in [("MLP centralised", "MLP centralised (orig)"),
                     (dp_name(None), "DP clip only (orig)"), (dp_name(8), "DP ε=8 (orig)")]:
        d = main_res[main_res.condition == src][["seed", "fold", "auprc", "auroc"]].copy()
        d["condition"] = new
        orig.append(d)
    if os.path.exists(args.budget_results):
        b = pd.read_csv(args.budget_results)
        d = b[b.condition == "FedAvg LDAP R300 E2"][["seed", "fold", "auprc", "auroc", "recall_s2"]].copy()
        d["condition"] = "FedAvg LDAP R300 (orig)"
        orig.append(d)
    ALL = pd.concat([res] + orig, ignore_index=True)
    order = ["RF centralised (orig)", "RF centralised (rates)", "RF centralised (rates+tenure)",
             "MLP centralised (orig)", "MLP centralised (rates)", "FedAvg LDAP R300 (orig)",
             "FedAvg LDAP R300 (rates)", "DP clip only (orig)", "DP clip only (rates)",
             "DP ε=8 (orig)", "DP ε=8 (rates)"]
    order = [c for c in order if c in set(ALL.condition)]
    S = ALL.groupby("condition").agg(n=("auprc", "size"), auprc=("auprc", "mean"), auprc_sd=("auprc", "std"),
                                     auroc=("auroc", "mean"), recall_s1=("recall_s1", "mean"),
                                     recall_s2=("recall_s2", "mean"), recall_s3=("recall_s3", "mean")).reindex(order)
    S.to_csv(os.path.join(args.out, "rates_summary.csv"))
    print("\nOriginal features vs per-active-day rates (RF (orig) should be 0.961):")
    print(S.round(3).to_string())
    T = stats.run_tests(ALL, PAIRS)
    T.to_csv(os.path.join(args.out, "rates_tests.csv"), index=False)
    print(T[["question", "mean_diff", "wins_a", "p", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
