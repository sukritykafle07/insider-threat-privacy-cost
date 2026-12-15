"""Step 9: does an email-text score help the user-level detector? (thesis Section 4.11, Table 4.12)

Each user gets two extra features from a text scorer: the highest log-odds that one of their
emails is malicious, and the mean of their top-3 email scores. The detectors are then run
WITHOUT and WITH these two features, on the same folds, seeds, models and client splits as
the main experiment.

  * Text scorer: hashed word features (2^20 dims) + logistic regression, trained only on the
    emails of TRAINING users (their malicious emails from the official answer files plus 20
    normal emails per malicious email).
  * No user is ever scored by a model that saw their own labels: validation and test users are
    scored by a model trained on all inner-training users; inner-training users are scored by
    cross-fitting (5 inner folds, each part scored by a model trained on the other four).
  * Conditions, each without and with text: RF centralised, MLP centralised, FedAvg IID,
    FedAvg LDAP. Paired Wilcoxon tests (with vs without text), Holm-corrected.

Limitation: the text scorer itself is trained centrally; only the MLP is federated. The
experiment asks whether text information helps, not how to build a federated text pipeline.

Usage:  python scripts/09_text_plus_behaviour.py --data-dir data --out results/text_plus_behaviour
Runtime: CPU only, about 35-50 minutes, ~4 GB RAM for the hashed email matrix. Resumable.
"""
import argparse
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import config as C  # noqa: E402
from insider_privacy import data  # noqa: E402
from insider_privacy.evaluation import cv_splits, metrics, pick_threshold, scale, seed_everything  # noqa: E402
from insider_privacy.models import predict  # noqa: E402
from insider_privacy.partitions import iid_parts, ldap_parts  # noqa: E402
from insider_privacy.stats import holm  # noqa: E402
from insider_privacy.training import run_central_mlp, run_fed  # noqa: E402

TEXT_CHARS = 1000
HASH_DIM = 2 ** 20
BG_RATIO = 20          # normal emails per malicious email when training the text scorer
INNER_FOLDS = 5        # cross-fitting for training users
R42_EMAILS = 2_629_979
SMOKE = os.environ.get("INSIDER_PRIVACY_SMOKE") == "1"   # skip the r4.2 size check in smoke tests


# ----------------------------------------------------------------- hashed emails
def hash_emails(email_csv, uidx, mal, cache_dir):
    """Hash every r4.2 email once (cached as .npz). Returns (XH, row_user, row_mal)."""
    hash_npz, meta_npz = cache_dir / "r42_email_hash.npz", cache_dir / "r42_email_meta.npz"
    if hash_npz.exists() and meta_npz.exists():
        meta = np.load(meta_npz)
        return sp.load_npz(hash_npz).tocsr(), meta["user"], meta["mal"]
    hv = HashingVectorizer(n_features=HASH_DIM, alternate_sign=False, norm="l2",
                           dtype=np.float32, lowercase=True)
    print("Hashing all emails in", email_csv, "(5-10 min)...")
    mats, users, mals = [], [], []
    for ch in pd.read_csv(email_csv, usecols=["id", "user", "content"], dtype=str, chunksize=200_000):
        ch["content"] = ch["content"].fillna("").str.slice(0, TEXT_CHARS)
        mats.append(hv.transform(ch["content"]))
        users.append(ch["user"].map(uidx).fillna(-1).astype(np.int32).values)
        mals.append(ch["id"].str.strip('{}"').isin(mal).values)
    XH, row_user, row_mal = sp.vstack(mats).tocsr(), np.concatenate(users), np.concatenate(mals)
    assert SMOKE or XH.shape[0] == R42_EMAILS, f"{XH.shape[0]:,} emails: not the r4.2 email.csv"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(hash_npz, XH, compressed=False)
    np.savez(meta_npz, user=row_user, mal=row_mal)
    return XH, row_user, row_mal


class TextScorer:
    """Email-level logistic regression, aggregated to two features per user."""

    def __init__(self, XH, row_user, row_label, n_users, y):
        self.XH, self.row_label, self.n_users, self.y = XH, row_label, n_users, y
        self.rows_of = pd.Series(np.arange(len(row_user))).groupby(row_user).apply(np.array).to_dict()

    def train(self, user_idx, seed):
        rows = np.concatenate([self.rows_of[u] for u in user_idx if u in self.rows_of])
        pos = rows[self.row_label[rows] == 1]
        neg = rows[self.row_label[rows] == 0]
        neg = np.random.default_rng(seed).choice(neg, size=min(len(neg), max(1, len(pos)) * BG_RATIO),
                                                 replace=False)
        sel = np.concatenate([pos, neg])
        m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed)
        m.fit(self.XH[sel], self.row_label[sel])
        return m.coef_.ravel().astype(np.float32), float(m.intercept_[0])

    def user_features(self, tr_i, va_i, te, seed, fold):
        """[max score, mean of top-3 scores] for every user, scored without their own labels."""
        model_of_user = np.full(self.n_users, -1)
        W, B = [], []
        skf = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=1000 + seed * 10 + fold)
        for k, (a, b) in enumerate(skf.split(tr_i, self.y[tr_i])):
            w, c = self.train(tr_i[a], seed * 100 + fold * 10 + k)
            W.append(w)
            B.append(c)
            model_of_user[tr_i[b]] = k
        w, c = self.train(tr_i, seed * 100 + fold * 10 + 9)
        W.append(w)
        B.append(c)
        model_of_user[np.concatenate([va_i, te])] = INNER_FOLDS
        S = self.XH @ np.stack(W, 1) + np.array(B, dtype=np.float32)        # logits, emails x 6
        feats = np.zeros((self.n_users, 2), dtype=np.float32)
        for u, rows in self.rows_of.items():
            if u < 0:
                continue
            s = np.sort(np.asarray(S[rows, model_of_user[u]]).ravel())[::-1]
            feats[u] = [s[0], s[:3].mean()]
        no_mail = [u for u in range(self.n_users) if u not in self.rows_of]
        if no_mail:
            feats[no_mail] = feats.min(0)
        return feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/text_plus_behaviour")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res_csv, feat_csv = out / "fold_results.csv", out / "user_text_scores.csv"
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    df, USERS, Y, BEH, _ = data.load_features(args.data_dir)
    X30 = df[BEH].fillna(0).values.astype(np.float32)
    SCEN = data.load_scenarios(args.data_dir, USERS, Y)
    SCEN_ARR = np.array([SCEN.get(u, 0) for u in USERS])
    GROUP, _ = data.load_ldap_groups(args.data_dir)
    mal = set(data.malicious_email_ids(args.data_dir))
    uidx = {u: i for i, u in enumerate(USERS)}

    XH, row_user, row_mal = hash_emails(os.path.join(args.data_dir, "r4.2", "email.csv"), uidx, mal,
                                        pathlib.Path(data.processed_dir(args.data_dir)))
    insider_row = (row_user >= 0) & (Y[np.clip(row_user, 0, None)] == 1)
    row_label = (row_mal & insider_row).astype(int)       # malicious email sent by an insider
    print(f"Malicious emails by insiders: {row_label.sum()}")
    scorer = TextScorer(XH, row_user, row_label, len(USERS), Y)

    base_conds = ["RF centralised", "MLP centralised", "FedAvg IID"] + (["FedAvg LDAP"] if GROUP else [])
    conds = base_conds + [c + " + text" for c in base_conds]

    done = set()
    if res_csv.exists():
        prev = pd.read_csv(res_csv)
        done = set(zip(prev.seed, prev.fold))
        print(f"Resuming: {len(done)} folds already saved")

    t0 = time.time()
    for seed, fold, tr_i, va_i, te in cv_splits(X30, Y):
        if (seed, fold) in done:
            continue
        ts = time.time()
        ytr, yva, yte = Y[tr_i], Y[va_i], Y[te]
        TXT = scorer.user_features(tr_i, va_i, te, seed, fold)
        idx = np.arange(len(USERS))
        split = np.where(np.isin(idx, te), "test", np.where(np.isin(idx, va_i), "val", "train"))
        pd.DataFrame(dict(seed=seed, fold=fold, user=USERS, split=split, label=Y, scenario=SCEN_ARR,
                          text_max=TXT[:, 0], text_top3=TXT[:, 1])
                     ).to_csv(feat_csv, mode="a", index=False, header=not feat_csv.exists())
        X32 = np.hstack([X30, TXT])
        p_iid = iid_parts(len(ytr), np.random.default_rng([seed, fold, 1]))
        p_ldap = ldap_parts(USERS[tr_i], GROUP) if GROUP else None
        rows = []
        for name in conds:
            Xtr, Xva, Xte = scale(X32 if name.endswith("+ text") else X30, tr_i, va_i, te)
            seed_everything(seed, fold, name)
            base = name.replace(" + text", "")
            if base == "RF centralised":
                rf = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced",
                                            random_state=seed, n_jobs=-1).fit(Xtr, ytr)
                pv, pt = rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]
            elif base == "MLP centralised":
                m = run_central_mlp(Xtr, ytr, Xva, yva)
                pv, pt = predict(m, Xva), predict(m, Xte)
            else:
                g = run_fed(Xtr, ytr, Xva, yva, p_iid if base == "FedAvg IID" else p_ldap)
                pv, pt = predict(g, Xva), predict(g, Xte)
            r, yhat = metrics(yte, pt, pick_threshold(pv, yva))
            r = dict(seed=seed, fold=fold, condition=name, **r)
            for s in (1, 2, 3):
                mk = SCEN_ARR[te] == s
                r[f"recall_s{s}"] = float(yhat[mk].mean()) if mk.any() else np.nan
            rows.append(r)
        pd.DataFrame(rows).to_csv(res_csv, mode="a", index=False, header=not res_csv.exists())
        print(f"seed {seed} fold {fold} [{time.time() - ts:.0f}s]  AUPRC  "
              + " | ".join(f"{r['condition']}: {r['auprc']:.3f}" for r in rows))
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min")

    res = pd.read_csv(res_csv)
    summ = res.groupby("condition").agg(
        folds=("auprc", "size"), auprc=("auprc", "mean"), auprc_sd=("auprc", "std"),
        auroc=("auroc", "mean"), f1=("f1", "mean"), precision=("precision", "mean"),
        recall=("recall", "mean"), recall_s1=("recall_s1", "mean"), recall_s2=("recall_s2", "mean"),
        recall_s3=("recall_s3", "mean")).reindex(conds).round(3)
    summ.to_csv(out / "summary.csv")
    print("\n=== Summary over folds (chance AUPRC = 0.070) ===\n" + summ.to_string())

    tests = []
    for b in base_conds:
        x = res[res.condition == b + " + text"].set_index(["seed", "fold"])
        y = res[res.condition == b].set_index(["seed", "fold"])
        j = x.index.intersection(y.index)
        d = (x.loc[j, "auprc"] - y.loc[j, "auprc"]).values
        tests.append(dict(comparison=f"{b} + text vs {b}", n=len(j), auprc_diff=round(float(d.mean()), 4),
                          text_better=int((d > 0).sum()),
                          recall_s2_diff=round(float((x.loc[j, "recall_s2"] - y.loc[j, "recall_s2"]).mean()), 3),
                          p_raw=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_raw.values).round(4)
    tests.to_csv(out / "paired_tests.csv", index=False)
    print("\n=== With text vs without text (paired Wilcoxon on AUPRC, Holm) ===\n" + tests.to_string(index=False))


if __name__ == "__main__":
    main()
