"""Step 3: the main experiment (thesis Tables 4.1, 4.3, 4.5 and 4.6).

17 conditions x 15 test folds (3 seeds x 5-fold stratified CV), all on the same splits:

  centralised  Random Forest; MLP; MLP with class weighting
  federated    FedAvg / FedProx on IID, Dirichlet (label-skew) and LDAP-department clients,
               with and without class weighting; FedAvg IID with the 10 VADER features
  private      user-level DP-SGD MLP at epsilon = inf (clipping only), 8, 4, 2, 1

Then: summary tables, the 16 planned paired comparisons (Wilcoxon + Holm) and recall per
insider scenario from out-of-fold predictions.

Resumable: every finished (seed, fold, condition) is saved and skipped on the next run.
Runtime: about 35 minutes on a laptop CPU.

Usage:  python scripts/03_main_experiment.py --data-dir data --out results/main
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from insider_privacy import config as C  # noqa: E402
from insider_privacy import data, stats  # noqa: E402
from insider_privacy.evaluation import cv_splits, metrics, pick_threshold, scale, seed_everything  # noqa: E402
from insider_privacy.models import predict  # noqa: E402
from insider_privacy.partitions import dirichlet_parts, iid_parts, ldap_parts  # noqa: E402
from insider_privacy.training import dp_name, run_central_mlp, run_dp_mlp, run_fed  # noqa: E402

MAIN_CONDS = ["RF centralised", "MLP centralised", "MLP centralised (weighted)",
              "FedAvg IID", "FedAvg IID (weighted)",
              "FedAvg Dirichlet", "FedProx Dirichlet", "FedAvg Dirichlet (weighted)",
              "FedAvg LDAP", "FedProx LDAP", "FedAvg LDAP (weighted)",
              "FedAvg IID + NLP"]
DP_CONDS = [dp_name(e) for e in C.DP_EPSILONS]

# The 16 planned comparisons (thesis Table 3.5), all Holm-corrected together.
PLANNED = [("Q1  RF vs MLP (centralised)", "RF centralised", "MLP centralised"),
           ("Q2  cost of federation", "MLP centralised", "FedAvg IID"),
           ("Q2w cost of federation, both class-weighted", "MLP centralised (weighted)", "FedAvg IID (weighted)"),
           ("Q3a label skew vs IID", "FedAvg IID", "FedAvg Dirichlet"),
           ("Q3b departments vs IID", "FedAvg IID", "FedAvg LDAP"),
           ("Q4a FedProx vs FedAvg (Dirichlet)", "FedProx Dirichlet", "FedAvg Dirichlet"),
           ("Q4b FedProx vs FedAvg (LDAP)", "FedProx LDAP", "FedAvg LDAP"),
           ("Q5  VADER sentiment features", "FedAvg IID + NLP", "FedAvg IID"),
           ("Q6a class weighting (MLP)", "MLP centralised (weighted)", "MLP centralised"),
           ("Q6b class weighting (FedAvg IID)", "FedAvg IID (weighted)", "FedAvg IID"),
           ("Q6c class weighting (FedAvg Dirichlet)", "FedAvg Dirichlet (weighted)", "FedAvg Dirichlet"),
           ("Q6d class weighting (FedAvg LDAP)", "FedAvg LDAP (weighted)", "FedAvg LDAP")]
PLANNED += [(f"Q7  cost of DP noise at ε={e}", dp_name(None), dp_name(e)) for e in C.DP_EPSILONS if e]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/main")
    ap.add_argument("--no-dp", action="store_true", help="skip the DP-SGD conditions")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, USERS, Y, BEH, NLP = data.load_features(args.data_dir)
    SCEN = data.load_scenarios(args.data_dir, USERS, Y)
    GROUP, _ = data.load_ldap_groups(args.data_dir)
    X30 = df[BEH].fillna(0).values.astype(np.float32)
    X40 = df[BEH + NLP].fillna(0).values.astype(np.float32)
    print(f"Users {len(Y)} | insiders {Y.sum()} ({100 * Y.mean():.1f}%) | "
          f"behavioural {len(BEH)} | NLP {len(NLP)}")

    conds = [c for c in MAIN_CONDS if GROUP or "LDAP" not in c]
    conds = [c for c in conds if NLP or "NLP" not in c]
    if not args.no_dp:
        conds += DP_CONDS

    raw_f, oof_f = os.path.join(args.out, "per_fold.csv"), os.path.join(args.out, "oof_predictions.csv")
    cfg_f = os.path.join(args.out, "config.json")
    core = dict(C.as_dict(), n_users=int(len(Y)), n_beh=len(BEH), n_nlp=len(NLP), version=2)
    if os.path.exists(cfg_f) and os.path.exists(raw_f) and json.load(open(cfg_f)) == core:
        res, oof = pd.read_csv(raw_f), (pd.read_csv(oof_f) if os.path.exists(oof_f) else pd.DataFrame())
        print(f"Resuming: {len(res)} (seed, fold, condition) results already saved")
    else:
        res, oof = pd.DataFrame(), pd.DataFrame()
        json.dump(core, open(cfg_f, "w"), indent=2)
    done = set(zip(res.seed, res.fold, res.condition)) if len(res) else set()

    t_all = time.time()
    for seed, fold, tr_i, va_i, te in cv_splits(X30, Y):
        need = [c for c in conds if (seed, fold, c) not in done]
        if not need:
            continue
        t0 = time.time()
        ytr, yva, yte = Y[tr_i], Y[va_i], Y[te]
        Xtr, Xva, Xte = scale(X30, tr_i, va_i, te)
        pw = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))          # about 13 normal users per insider
        p_iid = iid_parts(len(ytr), np.random.default_rng([seed, fold, 1]))
        p_dir = dirichlet_parts(ytr, np.random.default_rng([seed, fold, 2]))   # shared by FedAvg & FedProx
        p_ldap = ldap_parts(USERS[tr_i], GROUP) if GROUP else None

        def fed(parts, **kw):
            g = run_fed(Xtr, ytr, Xva, yva, parts, **kw)
            return predict(g, Xva), predict(g, Xte), {}

        def central(**kw):
            m = run_central_mlp(Xtr, ytr, Xva, yva, **kw)
            return predict(m, Xva), predict(m, Xte), {}

        def rf():
            r = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced",
                                       random_state=seed, n_jobs=-1).fit(Xtr, ytr)
            return r.predict_proba(Xva)[:, 1], r.predict_proba(Xte)[:, 1], {}

        def nlp():
            a, b, c = scale(X40, tr_i, va_i, te)
            g = run_fed(a, ytr, b, yva, p_iid)
            return predict(g, b), predict(g, c), {}

        def dp(e):
            m, spent, sigma, _ = run_dp_mlp(Xtr, ytr, Xva, yva, e)
            return predict(m, Xva), predict(m, Xte), dict(eps_spent=spent, sigma=sigma)

        run = {"RF centralised": rf,
               "MLP centralised": lambda: central(),
               "MLP centralised (weighted)": lambda: central(pos_weight=pw),
               "FedAvg IID": lambda: fed(p_iid),
               "FedAvg IID (weighted)": lambda: fed(p_iid, pos_weight=pw),
               "FedAvg Dirichlet": lambda: fed(p_dir),
               "FedProx Dirichlet": lambda: fed(p_dir, mu=C.FEDPROX_MU),
               "FedAvg Dirichlet (weighted)": lambda: fed(p_dir, pos_weight=pw),
               "FedAvg LDAP": lambda: fed(p_ldap),
               "FedProx LDAP": lambda: fed(p_ldap, mu=C.FEDPROX_MU),
               "FedAvg LDAP (weighted)": lambda: fed(p_ldap, pos_weight=pw),
               "FedAvg IID + NLP": nlp}
        for e in C.DP_EPSILONS:
            run[dp_name(e)] = (lambda e=e: dp(e))

        rows, orows = [], []
        for name in need:
            seed_everything(seed, fold, name)
            pv, pt, extra = run[name]()
            m, yhat = metrics(yte, pt, pick_threshold(pv, yva))
            rows.append(dict(seed=seed, fold=fold, condition=name, **m, **extra))
            orows += [dict(seed=seed, fold=fold, condition=name, user=u, y=int(a), prob=float(p), pred=int(h))
                      for u, a, p, h in zip(USERS[te], yte, pt, yhat)]
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(raw_f, index=False)
        oof = pd.concat([oof, pd.DataFrame(orows)], ignore_index=True)
        oof.to_csv(oof_f, index=False)
        print(f"seed {seed} fold {fold}: {len(need)} conditions in {time.time() - t0:.0f}s")
    print(f"Training finished ({(time.time() - t_all) / 60:.1f} min this session)\n")

    # ── Summary ──────────────────────────────────────────────────────────
    order = [c for c in MAIN_CONDS + DP_CONDS if c in set(res.condition)]
    mets = ["auprc", "auroc", "f1", "precision", "recall"]
    summ = res.groupby("condition")[mets].agg(["mean", "std"]).reindex(order)
    fmt = pd.DataFrame({m.upper(): [f"{a:.3f} ± {s:.3f}" for a, s in zip(summ[(m, "mean")], summ[(m, "std")])]
                        for m in mets}, index=order)
    summ.to_csv(os.path.join(args.out, "summary.csv"))
    fmt.to_csv(os.path.join(args.out, "summary_formatted.csv"))
    print(f"Mean ± s.d. over {res.groupby(['seed', 'fold']).ngroups} test folds. Chance AUPRC = {Y.mean():.3f}\n")
    print(fmt.to_string())

    # ── Planned comparisons ─────────────────────────────────────────────
    tests = stats.run_tests(res, PLANNED)
    tests.to_csv(os.path.join(args.out, "planned_comparisons.csv"), index=False)
    print("\nPlanned comparisons (AUPRC, Wilcoxon signed-rank, Holm over all tests):")
    print(tests[["question", "mean_diff", "wins_a", "n", "p", "p_holm", "supported"]].round(4).to_string(index=False))
    print("Folds share training data, so p-values are approximate; 'not supported' means no evidence\n"
          "of a difference, not proof that the conditions are equal.")

    # ── Recall by insider scenario (out-of-fold, pooled over the three seeds) ──
    ins = oof[oof.y == 1].copy()
    ins["scenario"] = ins["user"].map(SCEN)
    scen = ins.groupby(["condition", "scenario"])["pred"].mean().unstack().reindex(order)
    scen.columns = [f"Scenario {int(c)} (n={sum(1 for v in SCEN.values() if v == c)})" for c in scen.columns]
    scen["Precision (all)"] = summ.loc[order, ("precision", "mean")].values
    scen.to_csv(os.path.join(args.out, "recall_by_scenario.csv"))
    print("\nRecall per insider scenario (read together with precision):")
    print(scen.round(3).to_string())


if __name__ == "__main__":
    main()
