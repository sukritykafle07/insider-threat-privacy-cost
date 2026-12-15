"""Step 4: is the "cost of federation" partly under-training? (thesis Section 4.4, Table 4.2, Fig. 4.2)

In the main experiment the centralised MLP and FedAvg make the same number of PASSES over
the data, but not the same number of optimisation STEPS: 100 centralised epochs over 640
users with batch 32 = ~2,000 Adam steps, whereas each IID client holds 32 users (one batch),
so 50 rounds x 2 local epochs = ~100 steps per client. This script varies the budget on
the same 15 folds, partitions and validation-only selection:

  FedAvg IID  50 x 2 (original), 300 x 2, 100 x 10     FedAvg LDAP  50 x 2 (original), 300 x 2
  MLP centralised  5 epochs (~100 steps), 25 epochs, 100 epochs (original)

The original settings reuse the main run's seeds, so they reproduce its numbers exactly.
Resumable. Runtime: roughly 30-60 minutes on CPU.

Usage:  python scripts/04_training_budget.py --data-dir data --out results/training_budget
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import config as C  # noqa: E402
from insider_privacy import data, stats  # noqa: E402
from insider_privacy.evaluation import cv_splits, metrics, pick_threshold, scale, seed_everything  # noqa: E402
from insider_privacy.models import predict  # noqa: E402
from insider_privacy.partitions import iid_parts, ldap_parts  # noqa: E402
from insider_privacy.training import run_central_mlp, run_fed  # noqa: E402

# name -> (kind, partition, rounds or epochs, local epochs)
CONDS = {"FedAvg IID R50 E2": ("fed", "iid", 50, 2),
         "FedAvg IID R300 E2": ("fed", "iid", 300, 2),
         "FedAvg IID R100 E10": ("fed", "iid", 100, 10),
         "FedAvg LDAP R50 E2": ("fed", "ldap", 50, 2),
         "FedAvg LDAP R300 E2": ("fed", "ldap", 300, 2),
         "MLP central 5 ep": ("cen", None, 5, None),
         "MLP central 25 ep": ("cen", None, 25, None),
         "MLP central 100 ep": ("cen", None, 100, None)}
# reuse the main run's condition names as seed keys so the original settings reproduce exactly
SEED_NAME = {"FedAvg IID R50 E2": "FedAvg IID", "FedAvg LDAP R50 E2": "FedAvg LDAP",
             "MLP central 100 ep": "MLP centralised"}
PAIRS = [("original gap", "MLP central 100 ep", "FedAvg IID R50 E2"),
         ("gap after 6x rounds", "MLP central 100 ep", "FedAvg IID R300 E2"),
         ("gap after 5x local work", "MLP central 100 ep", "FedAvg IID R100 E10"),
         ("step-matched centralised vs FedAvg", "MLP central 5 ep", "FedAvg IID R50 E2"),
         ("more rounds (IID)", "FedAvg IID R300 E2", "FedAvg IID R50 E2"),
         ("more local epochs (IID)", "FedAvg IID R100 E10", "FedAvg IID R50 E2"),
         ("more rounds (LDAP)", "FedAvg LDAP R300 E2", "FedAvg LDAP R50 E2"),
         ("best federated vs centralised", "MLP central 100 ep", "FedAvg LDAP R300 E2"),
         ("LDAP vs IID after 300 rounds", "FedAvg LDAP R300 E2", "FedAvg IID R300 E2")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/training_budget")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, USERS, Y, BEH, _ = data.load_features(args.data_dir)
    SCEN = data.load_scenarios(args.data_dir, USERS, Y)
    GROUP, _ = data.load_ldap_groups(args.data_dir)
    X30 = df[BEH].fillna(0).values.astype(np.float32)
    conds = {k: v for k, v in CONDS.items() if GROUP or v[1] != "ldap"}

    raw_f, curve_f = os.path.join(args.out, "per_fold.csv"), os.path.join(args.out, "validation_curves.json")
    res = pd.read_csv(raw_f) if os.path.exists(raw_f) else pd.DataFrame()
    curves = json.load(open(curve_f)) if os.path.exists(curve_f) else {}
    done = set(zip(res.seed, res.fold, res.condition)) if len(res) else set()

    for seed, fold, tr_i, va_i, te in cv_splits(X30, Y):
        need = [c for c in conds if (seed, fold, c) not in done]
        if not need:
            continue
        t0 = time.time()
        ytr, yva, yte = Y[tr_i], Y[va_i], Y[te]
        Xtr, Xva, Xte = scale(X30, tr_i, va_i, te)
        parts = {"iid": iid_parts(len(ytr), np.random.default_rng([seed, fold, 1])),
                 "ldap": ldap_parts(USERS[tr_i], GROUP) if GROUP else None}
        rows = []
        for name in need:
            kind, part, a, b = conds[name]
            seed_everything(seed, fold, SEED_NAME.get(name, name))
            if kind == "fed":
                model, log = run_fed(Xtr, ytr, Xva, yva, parts[part], rounds=a, local_epochs=b, return_log=True)
                spr_mean, spr_max, best = log["steps_per_round_mean"], log["steps_per_round_max"], log["best_round"]
            else:
                model, log = run_central_mlp(Xtr, ytr, Xva, yva, epochs=a, return_log=True)
                spr_mean = spr_max = math.ceil(len(ytr) / C.BATCH_SIZE)
                best, b = log["best_epoch"], 1
            m, yhat = metrics(yte, predict(model, Xte), pick_threshold(predict(model, Xva), yva))
            s2 = [i for i, u in enumerate(USERS[te]) if SCEN.get(u) == 2]
            m.pop("threshold")
            rows.append(dict(seed=seed, fold=fold, condition=name, **m,
                             recall_s2=float(yhat[s2].mean()) if s2 else np.nan,
                             rounds=a, local_epochs=b, best_round=best,
                             steps_per_round_mean=spr_mean, steps_per_round_max=spr_max,
                             total_steps_mean=a * spr_mean, total_steps_to_best_mean=best * spr_mean))
            curves[f"{seed}|{fold}|{name}"] = [round(float(x), 4) for x in log["curve"]]
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(raw_f, index=False)
        json.dump(curves, open(curve_f, "w"))
        print(f"seed {seed} fold {fold}: {len(need)} conditions in {time.time() - t0:.0f}s")

    order = [c for c in conds if c in set(res.condition)]
    S = res.groupby("condition").agg(auprc=("auprc", "mean"), auprc_sd=("auprc", "std"), auroc=("auroc", "mean"),
                                     recall=("recall", "mean"), recall_s2=("recall_s2", "mean"),
                                     best_round=("best_round", "median"), rounds=("rounds", "first"),
                                     steps_total=("total_steps_mean", "mean"),
                                     steps_to_best=("total_steps_to_best_mean", "mean")).reindex(order)
    # share of runs whose chosen round was in the last 10 % (= probably still improving)
    S["best_at_end_%"] = [100 * (res[res.condition == c].best_round >= 0.9 * res[res.condition == c].rounds).mean()
                          for c in order]
    S.to_csv(os.path.join(args.out, "summary.csv"))
    print("\nOriginal settings should match the main run (IID 0.650 | LDAP 0.708 | MLP 0.845)")
    print(S.round(3).to_string())

    T = stats.run_tests(res, PAIRS)
    T.to_csv(os.path.join(args.out, "tests.csv"), index=False)
    print("\nPaired tests (budgets chosen after the main results, so p-values are indicative):")
    print(T[["question", "a", "b", "mean_diff", "wins_a", "p", "p_holm"]].round(4).to_string(index=False))

    # Figure: mean validation AUPRC against optimisation steps per client
    os.makedirs(args.figures, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name in order:
        cs = [np.array(v) for k, v in curves.items() if k.endswith("|" + name)]
        c = np.mean(np.vstack(cs), axis=0)
        spr = res[res.condition == name].steps_per_round_mean.iloc[0]
        ax.plot(np.arange(1, len(c) + 1) * spr, c, label=name, lw=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("Optimisation steps per client (log scale)")
    ax.set_ylabel("Validation AUPRC (mean over 15 folds)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(color="#e5e5e5", lw=0.8)
    ax.set_title("Convergence vs optimisation steps", fontsize=11)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(args.figures, f"fig4_convergence.{ext}"), dpi=150)


if __name__ == "__main__":
    main()
