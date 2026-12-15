"""Step 10: extra checks computed from saved results (no model training).

  A  Scenario recall pooled over folds (insiders found / insiders), the same way everywhere
  B  Threshold-free detection per scenario (that scenario's insiders vs all normal users)
  C  95% intervals for key paired AUPRC differences (corrected resampled t, Nadeau & Bengio 2003)
  D  A no-learning tenure rule as a baseline ("last logon more than 30 days before the end")

Reads results written by scripts 03, 04, 06 and 09; any missing file is skipped. Parts B and D
need the per-user predictions (results/main/oof_predictions.csv, written by script 03 and not
included in the repository) and the raw logon file respectively.

Note: in the thesis run, Part A/C used the first version of the per-day-rates results; this
script reads results/tenure/rates_per_fold.csv (the corrected version reported in Table 4.7),
so the "rates" rows of a re-run can differ slightly from results/revision_checks.

Usage:  python scripts/10_revision_checks.py --data-dir data --results results --out results/revision_checks
Runtime: under a minute (plus reading logon.csv for Part D).
"""
import argparse
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import config as C  # noqa: E402
from insider_privacy import data  # noqa: E402
from insider_privacy.features import tenure_table  # noqa: E402

N_TEST, N_TRAIN = 200, 640          # users per test fold / per inner training set

MAIN_PAIRS = [("RF centralised", "MLP centralised"), ("MLP centralised", "FedAvg IID"),
              ("MLP centralised (weighted)", "FedAvg IID (weighted)"),
              ("FedAvg Dirichlet", "FedAvg IID"), ("FedAvg LDAP", "FedAvg IID"),
              ("FedProx Dirichlet", "FedAvg Dirichlet"), ("FedProx LDAP", "FedAvg LDAP"),
              ("FedAvg IID + NLP", "FedAvg IID"), ("MLP centralised (weighted)", "MLP centralised"),
              ("DP-SGD MLP ε=∞ (clip only)", "DP-SGD MLP ε=8"), ("DP-SGD MLP ε=∞ (clip only)", "DP-SGD MLP ε=4"),
              ("DP-SGD MLP ε=∞ (clip only)", "DP-SGD MLP ε=2"), ("DP-SGD MLP ε=∞ (clip only)", "DP-SGD MLP ε=1")]
BUDGET_PAIRS = [("MLP central 5 ep", "FedAvg IID R50 E2"), ("MLP central 100 ep", "FedAvg LDAP R300 E2"),
                ("MLP central 100 ep", "FedAvg IID R300 E2"), ("MLP central 100 ep", "FedAvg IID R100 E10"),
                ("FedAvg LDAP R300 E2", "FedAvg LDAP R50 E2"), ("FedAvg LDAP R300 E2", "FedAvg IID R300 E2")]
RATES_PAIRS = [("RF centralised (orig)", "RF centralised (rates)"),
               ("MLP centralised (rates)", "FedAvg LDAP R300 (rates)"),
               ("DP clip only (rates)", "DP ε=8 (rates)")]


def load(path):
    if not os.path.exists(path):
        print(f"  (skipped: {path} not found)")
        return None
    return pd.read_csv(path)


def pooled_recall(df, label, n_s):
    """Recall per scenario weighted by the number of that scenario's insiders in each fold."""
    out = []
    for cond, d in df.groupby("condition", sort=False):
        row = dict(source=label, condition=cond)
        for k in (1, 2, 3):
            col = f"recall_s{k}"
            if col not in d.columns or d[col].isna().all():
                continue
            n = np.array([n_s[(int(s), int(f), k)] for s, f in zip(d.seed, d.fold)])
            row[f"s{k}_pooled"] = (d[col].fillna(0).values * n).sum() / n.sum()
            row[f"s{k}_old_mean"] = d[col].mean()
        out.append(row)
    return out


def interval(df, a, b, label):
    """Corrected resampled t interval: variance inflated by n_test / n_train for overlapping folds."""
    A = df[df.condition == a].set_index(["seed", "fold"]).auprc
    B = df[df.condition == b].set_index(["seed", "fold"]).auprc
    j = A.index.intersection(B.index)
    if len(j) < 15:
        return None
    d = (A[j] - B[j]).values
    k = len(d)
    se = np.sqrt((1 / k + N_TEST / N_TRAIN) * d.var(ddof=1))
    tq = stats.t.ppf(0.975, k - 1)
    return dict(table=label, a=a, b=b, mean_diff=d.mean(), ci95_low=d.mean() - tq * se,
                ci95_high=d.mean() + tq * se, wins_a=int((d > 0).sum()), n=k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/revision_checks")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = lambda *p: os.path.join(args.results, *p)  # noqa: E731

    df, USERS, Y, BEH, _ = data.load_features(args.data_dir)
    SCEN = data.load_scenarios(args.data_dir, USERS, Y)
    users, y = np.array([str(u) for u in USERS]), np.asarray(Y).astype(int)
    scen = np.array([int(SCEN.get(u, 0)) for u in users])
    X30 = df[BEH].fillna(0).values
    TEST = {(s, f): te for s in C.SEEDS
            for f, (_, te) in enumerate(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=s).split(X30, y))}
    n_s = {(s, f, k): int((scen[te] == k).sum()) for (s, f), te in TEST.items() for k in (1, 2, 3)}

    # A. pooled scenario recall
    rows = []
    oof = load(R("main", "oof_predictions.csv"))
    if oof is not None:
        ins = oof[oof.y == 1].copy()
        ins["scenario"] = ins.user.astype(str).map(SCEN)
        for cond, r in ins.groupby(["condition", "scenario"]).pred.mean().unstack().iterrows():
            rows.append(dict(source="Table 4.4 (main)", condition=cond,
                             **{f"s{int(k)}_pooled": v for k, v in r.items()}))
    for path, label in [(R("training_budget", "per_fold.csv"), "Table 4.2 (budget)"),
                        (R("tenure", "rates_per_fold.csv"), "Table 4.6 (rates)"),
                        (R("text_plus_behaviour", "fold_results.csv"), "Table 4.11 (text)")]:
        d = load(path)
        if d is not None:
            rows += pooled_recall(d, label, n_s)
    A = pd.DataFrame(rows).round(3)
    A.to_csv(os.path.join(args.out, "A_pooled_recall.csv"), index=False)
    print("A. Pooled scenario recall\n" + A.to_string(index=False))

    # B. threshold-free detection by scenario
    if oof is not None:
        oof["scenario"] = oof.user.astype(str).map(SCEN).fillna(0).astype(int)
        rb = []
        for (cond, s, f), d in oof.groupby(["condition", "seed", "fold"], sort=False):
            for k in (1, 2, 3):
                m = (d.y == 0) | (d.scenario == k)
                yy, pp = d.y[m].values, d.prob[m].values
                if yy.sum():
                    rb.append(dict(condition=cond, scenario=k, auroc=roc_auc_score(yy, pp),
                                   auprc=average_precision_score(yy, pp), chance=yy.mean()))
        B = (pd.DataFrame(rb).groupby(["condition", "scenario"], sort=False)
             .agg(auroc=("auroc", "mean"), auroc_sd=("auroc", "std"), auprc=("auprc", "mean"),
                  auprc_sd=("auprc", "std"), chance_auprc=("chance", "mean")).round(3).reset_index())
        B.to_csv(os.path.join(args.out, "B_scenario_threshold_free.csv"), index=False)
        print("\nB. Threshold-free detection by scenario\n" + B.to_string(index=False))

    # C. intervals
    rc = []
    for path, pairs, label in [(R("main", "per_fold.csv"), MAIN_PAIRS, "Table 4.5 (main)"),
                               (R("training_budget", "per_fold.csv"), BUDGET_PAIRS, "Table 4.2 (budget)"),
                               (R("tenure", "rates_per_fold.csv"), RATES_PAIRS, "Table 4.6 (rates)")]:
        d = load(path)
        if d is not None:
            rc += [r for r in (interval(d, a, b, label) for a, b in pairs) if r]
    Cdf = pd.DataFrame(rc)
    if len(Cdf):
        Cdf[["mean_diff", "ci95_low", "ci95_high"]] = Cdf[["mean_diff", "ci95_low", "ci95_high"]].round(3)
        Cdf["interval_excludes_0"] = (Cdf.ci95_low > 0) | (Cdf.ci95_high < 0)
        Cdf.to_csv(os.path.join(args.out, "C_intervals.csv"), index=False)
        print("\nC. 95% intervals for paired AUPRC differences\n" + Cdf.to_string(index=False))

    # D. tenure rule
    last = tenure_table(args.data_dir, users).last_day_n.values.astype(float)
    left = last < np.nanmax(last) - 30            # last logon more than 30 days before the logs end
    print(f"\nD. Users whose last logon is >30 days before the end: {int(left.sum())} "
          f"({int(left[y == 1].sum())} of {int(y.sum())} insiders)")
    rd = [dict(seed=s, fold=f, auprc_score=average_precision_score(y[te], -last[te]),
               auroc_score=roc_auc_score(y[te], -last[te]),
               precision_rule=precision_score(y[te], left[te], zero_division=0),
               recall_rule=recall_score(y[te], left[te], zero_division=0)) for (s, f), te in TEST.items()]
    D = pd.DataFrame(rd)
    D.to_csv(os.path.join(args.out, "D_tenure_rule.csv"), index=False)
    print(D.drop(columns=["seed", "fold"]).agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
