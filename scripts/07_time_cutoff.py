"""Step 7: can insiders be detected BEFORE their attack? (thesis Section 4.10, Tables 4.8-4.9)

The main features include each insider's attack period, so the main task is identifying
insiders after the fact. This script rebuilds the 25 behavioural features from the raw logs
with code that can use any time window, and compares three versions:

  V0   whole observation period (reference)
  V1   insiders: only activity before the start time in the official answer key;
       normal users: activity before a cut-off drawn at random from the insiders' start
       dates, so the length of history cannot give insiders away
  V1b  as V1, but an insider's cut-off is moved to their first removable-drive event when
       that event falls within 30 days before the recorded start (this affects exactly the
       30 scenario-1 insiders, whose labelled period starts after the behaviour has begun);
       normal users' cut-offs are redrawn from the corrected dates

Differences from the main features: after hours = before 08:00 or from 18:00 on weekdays,
with all weekend events counted as after hours; attachments are counted correctly; counts
are converted to per-day rates because the windows differ in length. Sentiment features are
not used. A no-learning rule ("flag every user who used a removable drive before the
cut-off") is the baseline for V1b.

Conditions: RF, centralised MLP, FedAvg IID, FedAvg LDAP and DP-SGD at epsilon 8, with the
main protocol (same folds, validation-only selection, Wilcoxon + Holm, scenario recall).

Note: the V0 and V1 code is the thesis code. The original V1b cell was not kept in the final
notebook, so the V1b part here is rebuilt from the method described in the thesis
(Section 3.8.3); a re-run may differ slightly from results/time_cutoff in the V1b rows.

Usage:  python scripts/07_time_cutoff.py --data-dir data --out results/time_cutoff
Runtime: ~10 min to read the logs, then ~40 minutes of training on CPU. Resumable.
"""
import argparse
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import config as C  # noqa: E402
from insider_privacy import data  # noqa: E402
from insider_privacy.evaluation import cv_splits, metrics, pick_threshold, scale, seed_everything  # noqa: E402
from insider_privacy.models import predict  # noqa: E402
from insider_privacy.partitions import iid_parts, ldap_parts  # noqa: E402
from insider_privacy.stats import holm  # noqa: E402
from insider_privacy.training import dp_name, run_central_mlp, run_dp_mlp, run_fed  # noqa: E402

WORK_START, WORK_END = 8, 18          # working hours 08:00-18:00, Monday-Friday
MIN_HISTORY_DAYS = 30
ONSET_WINDOW_DAYS = 30                # V1b: first drive event at most this many days before start
COMPANY_DOMAIN = "dtaa.com"
SPECS = {"logon": ["date", "user", "activity"], "device": ["date", "user", "activity"],
         "file": ["date", "user"], "email": ["date", "user", "to", "cc", "bcc", "size", "attachments"]}
RULE = "Rule: any drive use"


def load_logs(raw_dir):
    logs = {}
    for name, cols in SPECS.items():
        parts = [ch for ch in pd.read_csv(os.path.join(raw_dir, f"{name}.csv"), usecols=lambda c: c in cols,
                                          chunksize=1_000_000, dtype=str)]
        d = pd.concat(parts, ignore_index=True)
        d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y %H:%M:%S", errors="coerce")
        d = d.dropna(subset=["date"])
        d["user"] = d["user"].astype(str)
        d["after"] = (d.date.dt.hour < WORK_START) | (d.date.dt.hour >= WORK_END) | (d.date.dt.weekday >= 5)
        d["weekend"] = d.date.dt.weekday >= 5
        logs[name] = d
        print(f"  {name}: {len(d):,} rows")
    return logs


def build(logs, users, psy, data_start, cut=None):
    """30 features per user from activity before `cut` (dict user -> Timestamp; None = all)."""
    L = {n: d if cut is None else d[d["date"] < d["user"].map(cut)] for n, d in logs.items()}
    last = max(d.date.max() for d in logs.values())
    days = pd.Series({u: max(1, ((cut[u] if cut else last) - data_start).days) for u in users})

    def g(n, mask=None):
        d = L[n] if mask is None else L[n][mask(L[n])]
        return d.groupby("user").size().reindex(users, fill_value=0).astype(float)

    em = L["email"]
    ext = lambda d: (d[["to", "cc", "bcc"]].fillna("").astype(str).agg(";".join, axis=1)
                     .str.contains(r"@(?!" + COMPANY_DOMAIN.replace(".", r"\.") + r")", regex=True))
    logon = lambda d: d.activity.str.lower().eq("logon")
    connect = lambda d: d.activity.str.lower().eq("connect")
    F = pd.DataFrame(index=users)
    F["total_emails"] = g("email")
    F["after_hours_emails"] = g("email", lambda d: d.after)
    F["weekend_emails"] = g("email", lambda d: d.weekend)
    F["avg_size"] = (em.assign(s=pd.to_numeric(em["size"], errors="coerce")).groupby("user").s.mean()
                     .reindex(users).fillna(0))
    F["external_emails"] = g("email", ext)
    F["bcc_emails"] = g("email", lambda d: d["bcc"].fillna("").astype(str).str.len() > 0)
    F["attachment_emails"] = g("email", lambda d: pd.to_numeric(d["attachments"], errors="coerce").fillna(0) > 0)
    F["total_logons"] = g("logon", logon)
    F["after_hours_logons"] = g("logon", lambda d: logon(d) & d.after)
    F["weekend_logons"] = g("logon", lambda d: logon(d) & d.weekend)
    F["total_device"] = g("device", connect)
    F["after_hours_device"] = g("device", lambda d: connect(d) & d.after)
    F["weekend_device"] = g("device", lambda d: connect(d) & d.weekend)
    F["total_file"] = g("file")
    F["after_hours_file"] = g("file", lambda d: d.after)
    F["weekend_file"] = g("file", lambda d: d.weekend)
    R = pd.DataFrame(index=users)
    sd = lambda a, b: np.where(F[b] > 0, F[a] / F[b].replace(0, 1), 0.0)
    R["after_hours_email_ratio"] = sd("after_hours_emails", "total_emails")
    R["external_ratio"] = sd("external_emails", "total_emails")
    R["bcc_ratio"] = sd("bcc_emails", "total_emails")
    R["attachment_ratio"] = sd("attachment_emails", "total_emails")
    R["after_hours_logon_ratio"] = sd("after_hours_logons", "total_logons")
    R["weekend_logon_ratio"] = sd("weekend_logons", "total_logons")
    R["after_hours_device_ratio"] = sd("after_hours_device", "total_device")
    R["weekend_device_ratio"] = sd("weekend_device", "total_device")
    R["after_hours_file_ratio"] = sd("after_hours_file", "total_file")
    counts = [c for c in F.columns if c != "avg_size"]
    F[counts] = F[counts].div(days, axis=0)          # per-day rates: fair for unequal windows
    out = pd.concat([F, R, psy.loc[users]], axis=1)
    assert out.shape[1] == 30, out.shape
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/time_cutoff")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, USERS, Y, _, _ = data.load_features(args.data_dir)
    GROUP, _ = data.load_ldap_groups(args.data_dir)
    key = data.load_answer_key(args.data_dir)
    users = np.array([str(u) for u in USERS])
    y = Y
    SCEN = dict(zip(key["user"].astype(str), key["scenario"]))
    START = dict(zip(key["user"].astype(str), pd.to_datetime(key["start"].astype(str), errors="coerce")))
    assert set(START) == set(users[y == 1]), "Answer-key users differ from the labelled insiders"
    psy = df.set_index(df["user"].astype(str))[["O", "C", "E", "A", "N"]]

    print("Reading raw logs ...")
    LOGS = load_logs(os.path.join(args.data_dir, "r4.2"))
    data_start = min(d.date.min() for d in LOGS.values())

    # V1: recorded start for insiders, random insider start date for normal users
    rng = np.random.default_rng(42)
    starts = np.array(sorted(START.values()), dtype="datetime64[ns]")
    cut_v1 = {u: (pd.Timestamp(START[u]) if yy == 1 else pd.Timestamp(rng.choice(starts)))
              for u, yy in zip(users, y)}

    # Check the start times: first removable-drive event vs recorded start
    dev = LOGS["device"]
    first_dev = dev.groupby("user").date.min()
    onset = {}
    for u, s in START.items():
        fd = first_dev.get(u, pd.NaT)
        moved = pd.notna(fd) and s - pd.Timedelta(days=ONSET_WINDOW_DAYS) <= fd < s
        onset[u] = fd if moved else s
    moved_by_scen = pd.Series({u: onset[u] != START[u] for u in START}).groupby(pd.Series(SCEN)).sum()
    print("Insiders whose cut-off moves to the first drive event, by scenario:", moved_by_scen.to_dict())

    # V1b: corrected onset for insiders, normal users redrawn from the corrected dates
    rng_b = np.random.default_rng(42)
    onsets = np.array(sorted(onset.values()), dtype="datetime64[ns]")
    cut_v1b = {u: (pd.Timestamp(onset[u]) if yy == 1 else pd.Timestamp(rng_b.choice(onsets)))
               for u, yy in zip(users, y)}

    t0 = time.time()
    FEAT = {"V0 whole period": build(LOGS, users, psy, data_start),
            "V1 pre-attack": build(LOGS, users, psy, data_start, cut_v1),
            "V1b pre-onset": build(LOGS, users, psy, data_start, cut_v1b)}
    print(f"Features built in {time.time() - t0:.0f}s")

    conds = ["RF centralised", "MLP centralised", "FedAvg IID"] + (["FedAvg LDAP"] if GROUP else []) + [dp_name(8)]
    raw_f, oof_f = os.path.join(args.out, "per_fold.csv"), os.path.join(args.out, "oof_predictions.csv")
    res = pd.read_csv(raw_f) if os.path.exists(raw_f) else pd.DataFrame()
    oof = pd.read_csv(oof_f) if os.path.exists(oof_f) else pd.DataFrame()
    done = set(zip(res.variant, res.seed, res.fold, res.condition)) if len(res) else set()

    for variant, Fv in FEAT.items():
        X = Fv.loc[users].values.astype(np.float32)
        todo_conds = conds + ([RULE] if variant.startswith("V1b") else [])
        for seed, fold, tr_i, va_i, te in cv_splits(X, y):
            todo = [c for c in todo_conds if (variant, seed, fold, c) not in done]
            if not todo:
                continue
            t0 = time.time()
            Xtr, Xva, Xte = scale(X, tr_i, va_i, te)
            ytr, yva, yte = y[tr_i], y[va_i], y[te]
            rows, orows = [], []
            for name in todo:
                seed_everything(seed, fold, name)
                if name == RULE:                              # no learning: any drive use before the cut-off
                    used = (Fv.loc[users, "total_device"].values > 0).astype(np.float32)
                    pv, pt = used[va_i], used[te]
                elif name == "RF centralised":
                    r = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced",
                                               random_state=seed, n_jobs=-1).fit(Xtr, ytr)
                    pv, pt = r.predict_proba(Xva)[:, 1], r.predict_proba(Xte)[:, 1]
                elif name == "MLP centralised":
                    m = run_central_mlp(Xtr, ytr, Xva, yva)
                    pv, pt = predict(m, Xva), predict(m, Xte)
                elif name == "FedAvg IID":
                    g = run_fed(Xtr, ytr, Xva, yva, iid_parts(len(ytr), np.random.default_rng([seed, fold, 1])))
                    pv, pt = predict(g, Xva), predict(g, Xte)
                elif name == "FedAvg LDAP":
                    g = run_fed(Xtr, ytr, Xva, yva, ldap_parts(USERS[tr_i], GROUP))
                    pv, pt = predict(g, Xva), predict(g, Xte)
                else:
                    m, _, _, _ = run_dp_mlp(Xtr, ytr, Xva, yva, 8)
                    pv, pt = predict(m, Xva), predict(m, Xte)
                mt, yhat = metrics(yte, pt, pick_threshold(pv, yva))
                rows.append(dict(variant=variant, seed=seed, fold=fold, condition=name, **mt))
                orows += [dict(variant=variant, seed=seed, fold=fold, condition=name, user=u, y=int(a),
                               prob=float(p), pred=int(h)) for u, a, p, h in zip(users[te], yte, pt, yhat)]
            res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
            res.to_csv(raw_f, index=False)
            oof = pd.concat([oof, pd.DataFrame(orows)], ignore_index=True)
            oof.to_csv(oof_f, index=False)
            print(f"{variant} | seed {seed} fold {fold}: {len(todo)} conditions in {time.time() - t0:.0f}s")

    # ── Summary, tests and scenario recall ─────────────────────────────────
    mets = ["auprc", "auroc", "f1", "precision", "recall"]
    summ = res.groupby(["condition", "variant"])[mets].agg(["mean", "std"])
    summ.to_csv(os.path.join(args.out, "summary.csv"))
    print(summ.xs("mean", axis=1, level=1)[["auprc", "auroc"]].round(3).to_string())

    for other, fname in [("V1 pre-attack", "tests_V0_vs_V1.csv"), ("V1b pre-onset", "tests_V0_vs_V1b.csv")]:
        rows = []
        for c in conds:
            a = res[(res.condition == c) & (res.variant == "V0 whole period")].sort_values(["seed", "fold"]).auprc.values
            b = res[(res.condition == c) & (res.variant == other)].sort_values(["seed", "fold"]).auprc.values
            p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
            rows.append(dict(condition=c, V0=a.mean(), other=b.mean(), diff=a.mean() - b.mean(),
                             V0_better_folds=int((a > b).sum()), p=p))
        T = pd.DataFrame(rows)
        T["holm_p"] = holm(T.p.values)
        T["supported"] = (T.holm_p < 0.05) & (T.V0_better_folds >= 12)
        T.to_csv(os.path.join(args.out, fname), index=False)
        print(f"\nV0 vs {other}:\n", T.round(4).to_string(index=False))

    ins = oof[oof.y == 1].copy()
    ins["scenario"] = ins["user"].astype(str).map(SCEN)
    sc = ins.groupby(["condition", "variant", "scenario"]).pred.mean().unstack()
    sc.columns = [f"Scenario {int(c)}" for c in sc.columns]
    sc.to_csv(os.path.join(args.out, "recall_by_scenario.csv"))
    print("\nRecall per insider scenario:\n", sc.round(3).to_string())


if __name__ == "__main__":
    main()
