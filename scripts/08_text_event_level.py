"""Step 8: can email TEXT pick out the malicious emails? (thesis Section 4.11, Table 4.11)

Event-level experiment, separate from the user-level detector:

  * Positives are ONLY the emails listed as malicious in the official r4.2 answer files and
    sent by one of the 70 insiders (about 440 emails). Other answer-file emails are kept as
    "hard negatives"; the rest is a random background pool of normal emails.
  * Folds are split by USER, so no user appears in both training and test.
  * 3 seeds x 5 folds. 15% of the training users are held out for validation (DistilBERT
    epoch choice and the decision threshold). The test fold is never used for any choice.
  * Models per fold: TF-IDF + logistic regression, DistilBERT, and both again after masking
    the 25 words that the fold's own TF-IDF model found most "insider-like" (a check on
    whether the signal is just the simulator's planted keywords).

Usage:  python scripts/08_text_event_level.py --data-dir data --out results/text_event_level
        (add --no-bert to run only the TF-IDF models on CPU)
Runtime: about 1-1.5 hours on one T4 GPU with DistilBERT. Resumable: results are appended
after every fold and finished (seed, fold, model) rows are skipped on a re-run.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from insider_privacy import data  # noqa: E402
from insider_privacy.stats import holm  # noqa: E402

SEEDS = [0, 1, 2]
N_FOLDS = 5
VAL_FRAC = 0.15          # share of training users kept for validation
RATIO_TRAIN = 20         # background normal emails per malicious email (train / validation)
RATIO_TEST = 200         # background normal emails per malicious email (test)
POOL_SIZE = 300_000      # random pool of normal emails to sample from
TEXT_CHARS = 1000
N_MASK_WORDS = 25
BERT_NAME = "distilbert-base-uncased"
BERT_EPOCHS = 3
BERT_MAXLEN = 128
BERT_BATCH = 32
BERT_LR = 2e-5

R42_EMAILS = 2_629_979   # rows in r4.2 email.csv
R42_USERS = 1000
SMOKE = os.environ.get("INSIDER_PRIVACY_SMOKE") == "1"   # skip the r4.2 size check in smoke tests


# ----------------------------------------------------------------- text pool
def build_pool(email_csv, mal, insiders):
    """All malicious emails plus a ~300k random sample of the others (lower-cased, 1,000 chars)."""
    print("Reading", email_csv, "...")
    keep, n_rows, users = [], 0, set()
    rng = np.random.default_rng(12345)
    p_keep = POOL_SIZE / R42_EMAILS * 1.05
    for ch in pd.read_csv(email_csv, usecols=["id", "user", "content"], dtype=str, chunksize=200_000):
        n_rows += len(ch)
        users |= set(ch["user"].unique())
        ch["id"] = ch["id"].str.strip('{}"')
        is_mal = ch["id"].isin(mal.keys())
        sub = ch[is_mal | (rng.random(len(ch)) < p_keep)].copy()
        sub["content"] = sub["content"].fillna("").str.lower().str.slice(0, TEXT_CHARS)
        keep.append(sub)
    assert SMOKE or (n_rows == R42_EMAILS and len(users) == R42_USERS), (
        f"This email.csv has {n_rows:,} rows and {len(users)} users; "
        f"r4.2 has {R42_EMAILS:,} and {R42_USERS}. Wrong release?")
    df = pd.concat(keep, ignore_index=True)
    df["event"] = df["id"].isin(mal.keys()).astype(int)
    df["scenario"] = df["id"].map(lambda i: mal.get(i, (0,))[0]).astype(int)
    df["label"] = ((df["event"] == 1) & df["user"].isin(insiders)).astype(int)
    return df


# ----------------------------------------------------------------- user-level splits
def assign_folds(pool, pos, seed):
    """Round-robin users into folds; users with malicious emails are spread first, ordered
    by scenario, so every fold gets some positives."""
    rng = np.random.default_rng(seed)
    pos_users = (pos.groupby("user")["scenario"].first().reset_index()
                 .sample(frac=1, random_state=seed).sort_values("scenario", kind="stable"))
    other = np.array(sorted(set(pool["user"]) - set(pos_users["user"])))
    rng.shuffle(other)
    fold = {}
    for k, u in enumerate(pos_users["user"]):
        fold[u] = k % N_FOLDS
    start = rng.integers(N_FOLDS)
    for k, u in enumerate(other):
        fold[u] = (start + k) % N_FOLDS
    return fold


def split_val_users(users, pos_users, seed):
    rng = np.random.default_rng(seed + 999)
    users = np.array(sorted(users))
    pos_u = np.array([u for u in users if u in pos_users])
    oth_u = np.array([u for u in users if u not in pos_users])
    rng.shuffle(pos_u)
    rng.shuffle(oth_u)
    nv_p = max(1, int(round(len(pos_u) * VAL_FRAC)))
    nv_o = int(round(len(oth_u) * VAL_FRAC))
    val = set(pos_u[:nv_p]) | set(oth_u[:nv_o])
    return set(users) - val, val


def make_set(parts, users, ratio, seed):
    pos, hard, bg = parts
    p = pos[pos.user.isin(users)]
    h = hard[hard.user.isin(users)]
    b = bg[bg.user.isin(users)]
    b = b.sample(n=min(len(b), max(1, len(p)) * ratio), random_state=seed)
    return pd.concat([p, h, b]).sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------- models
def best_threshold(y, p):
    """Threshold with the best F1 on the validation set (searched over the observed scores)."""
    best_t, best_f = 0.5, -1
    for t in np.unique(np.round(p, 4)):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return float(best_t)


def run_tfidf(tr, va, te, seed):
    v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    m.fit(v.fit_transform(tr["content"]), tr["label"])
    pv = m.predict_proba(v.transform(va["content"]))[:, 1]
    pt = m.predict_proba(v.transform(te["content"]))[:, 1]
    names = np.array(v.get_feature_names_out())
    order = np.argsort(m.coef_[0])[::-1]                                  # most insider-like first
    top = [w for w in names[order] if " " not in w][:N_MASK_WORDS]       # single words only
    return pv, pt, top, None


def mask_text(series, words):
    toks = sorted({w for phrase in words for w in phrase.split()}, key=len, reverse=True)
    if not toks:
        return series
    rx = re.compile(r"\b(" + "|".join(map(re.escape, toks)) + r")\b")
    return series.str.replace(rx, " ", regex=True)


def make_bert_runner():
    """DistilBERT fine-tuning (needs a CUDA GPU; uses mixed precision as in the thesis run)."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    assert torch.cuda.is_available(), "DistilBERT runs need a CUDA GPU (or use --no-bert)"
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(BERT_NAME)

    class DS(Dataset):
        def __init__(self, d):
            self.e = tok(list(d["content"]), truncation=True, padding="max_length",
                         max_length=BERT_MAXLEN, return_tensors="pt")
            self.y = torch.tensor(d["label"].values, dtype=torch.long)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return self.e["input_ids"][i], self.e["attention_mask"][i], self.y[i]

    def probs(m, d):
        m.eval()
        out = []
        with torch.no_grad():
            for ids, am, _ in DataLoader(DS(d), batch_size=128):
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits
                out.append(torch.softmax(lg.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def run_bert(tr, va, te, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = AutoModelForSequenceClassification.from_pretrained(BERT_NAME, num_labels=2).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=BERT_LR)
        npos = max(1, int(tr["label"].sum()))
        nneg = len(tr) - npos
        lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, nneg / npos], device=dev))
        scaler = torch.cuda.amp.GradScaler()
        g = torch.Generator()
        g.manual_seed(seed)
        dl = DataLoader(DS(tr), batch_size=BERT_BATCH, shuffle=True, generator=g)
        best_ap, best_state, best_ep = -1, None, 0
        for ep in range(BERT_EPOCHS):
            m.train()
            for ids, am, y in dl:
                opt.zero_grad()
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = m(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits
                loss = lossf(lg.float(), y.to(dev))
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            ap = average_precision_score(va["label"], probs(m, va))        # validation only
            if ap > best_ap:
                best_ap, best_ep = ap, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_state)
        pv, pt = probs(m, va), probs(m, te)
        del m
        torch.cuda.empty_cache()
        return pv, pt, None, best_ep

    return run_bert


# ----------------------------------------------------------------- evaluation
def evaluate(te, pt, thr):
    y = te["label"].values
    yhat = (pt >= thr).astype(int)
    r = dict(n_test=len(te), n_pos=int(y.sum()), chance=float(y.mean()),
             auprc=float(average_precision_score(y, pt)), auroc=float(roc_auc_score(y, pt)),
             threshold=thr,
             precision=float(precision_score(y, yhat, zero_division=0)),
             recall=float(recall_score(y, yhat, zero_division=0)),
             f1=float(f1_score(y, yhat, zero_division=0)))
    for s in (2, 3):
        mk = (te["scenario"].values == s) & (y == 1)
        r[f"recall_s{s}"] = float(yhat[mk].mean()) if mk.any() else np.nan
        r[f"n_pos_s{s}"] = int(mk.sum())
    # insider level: an insider counts as found if any of their malicious emails is flagged
    pu = te[y == 1].assign(hit=yhat[y == 1]).groupby("user")["hit"].max()
    r["insiders_in_test"] = int(len(pu))
    r["insiders_found"] = int(pu.sum())
    return r


def paired(res, a, b):
    x = res[res.model == a].set_index(["seed", "fold"])["auprc"]
    y = res[res.model == b].set_index(["seed", "fold"])["auprc"]
    j = x.index.intersection(y.index)
    if len(j) < 5:
        return None
    d = (x[j] - y[j]).values
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(comparison=f"{a} vs {b}", n=len(j), mean_diff=round(float(d.mean()), 4),
                a_better=int((d > 0).sum()), p_raw=float(p))


def summarise(out):
    res = pd.read_csv(out / "fold_results.csv")
    summ = res.groupby("model").agg(
        folds=("auprc", "size"), auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
        chance_mean=("chance", "mean"), auroc_mean=("auroc", "mean"),
        precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"),
        recall_s2=("recall_s2", "mean"), recall_s3=("recall_s3", "mean"),
        insiders_found=("insiders_found", "sum"), insiders_in_test=("insiders_in_test", "sum"),
    ).round(4)
    summ.to_csv(out / "summary.csv")
    print("\n=== Summary over folds ===\n" + summ.to_string())
    tests = [paired(res, *c) for c in [("distilbert", "tfidf"), ("tfidf", "tfidf_masked"),
                                       ("distilbert", "distilbert_masked")]]
    tests = pd.DataFrame([t for t in tests if t])
    if len(tests):
        tests["p_holm"] = holm(tests["p_raw"].values).round(4)
        tests.to_csv(out / "paired_tests.csv", index=False)
        print("\n=== Paired Wilcoxon tests on AUPRC (Holm-corrected) ===\n" + tests.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/text_event_level")
    ap.add_argument("--no-bert", action="store_true", help="run only the TF-IDF models")
    ap.add_argument("--no-masked", action="store_true", help="skip the keyword-masking models")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res_csv, pred_csv, words_js = out / "fold_results.csv", out / "test_predictions.csv", out / "masked_words.json"
    cache = pathlib.Path(data.processed_dir(args.data_dir)) / "r42_email_textpool.pkl"

    insiders = set(data.load_answer_key(args.data_dir)["user"])
    mal = data.malicious_email_ids(args.data_dir)
    print(f"Malicious email events in answer files: {len(mal)}")
    if cache.exists():
        pool = pd.read_pickle(cache)
    else:
        pool = build_pool(os.path.join(args.data_dir, "r4.2", "email.csv"), mal, insiders)
        cache.parent.mkdir(parents=True, exist_ok=True)
        pool.to_pickle(cache)
    pos = pool[pool["label"] == 1]
    hard = pool[(pool["event"] == 1) & (pool["label"] == 0)]   # answer-file emails not sent by an insider
    bg = pool[pool["event"] == 0]
    parts, pos_users = (pos, hard, bg), set(pos.user)
    print(f"Malicious (label 1): {len(pos)} from {len(pos_users)} users; hard negatives {len(hard)}; "
          f"background pool {len(bg):,}")

    run_bert = None if args.no_bert else make_bert_runner()
    models = ["tfidf"] + ([] if args.no_bert else ["distilbert"])
    if not args.no_masked:
        models += [f"{m}_masked" for m in models]

    done = set()
    if res_csv.exists():
        prev = pd.read_csv(res_csv)
        done = set(zip(prev.seed, prev.fold, prev.model))
        print(f"Resuming: {len(done)} (seed, fold, model) results already saved")
    masked_words = json.load(open(words_js)) if words_js.exists() else {}

    t0 = time.time()
    for seed in SEEDS:
        fold_of = assign_folds(pool, pos, seed)
        for k in range(N_FOLDS):
            todo = [m for m in models if (seed, k, m) not in done]
            if not todo:
                continue
            test_u = {u for u, f in fold_of.items() if f == k}
            train_u, val_u = split_val_users({u for u, f in fold_of.items() if f != k}, pos_users, seed * 10 + k)
            assert not (train_u & test_u) and not (val_u & test_u) and not (train_u & val_u)
            tr = make_set(parts, train_u, RATIO_TRAIN, seed * 100 + k)
            va = make_set(parts, val_u, RATIO_TRAIN, seed * 100 + k + 1)
            te = make_set(parts, test_u, RATIO_TEST, seed * 100 + k + 2)
            print(f"\nseed {seed} fold {k}: train {len(tr)} ({tr.label.sum()} pos) | val {len(va)} "
                  f"({va.label.sum()} pos) | test {len(te)} ({te.label.sum()} pos)")
            if va["label"].sum() == 0 or te["label"].sum() == 0:
                print("  skipped: no positives in validation or test")
                continue

            key = f"{seed}-{k}"                 # the fold's own TF-IDF model picks the words to mask
            if key not in masked_words:
                masked_words[key] = run_tfidf(tr, va, te, seed)[2]
                json.dump(masked_words, open(words_js, "w"), indent=1)
            words = masked_words[key]
            trm, vam, tem = (d.assign(content=mask_text(d["content"], words)) for d in (tr, va, te))

            rows, preds = [], []
            for mname in todo:
                a, b, c = (trm, vam, tem) if mname.endswith("_masked") else (tr, va, te)
                fn = run_bert if mname.startswith("distilbert") else run_tfidf
                ts = time.time()
                try:
                    pv, pt, _, best_ep = fn(a, b, c, seed)
                except ValueError as e:         # e.g. masking left no words at all
                    print(f"  {mname}: skipped ({e})")
                    continue
                thr = best_threshold(b["label"].values, pv)
                r = dict(seed=seed, fold=k, model=mname, best_epoch=best_ep,
                         seconds=round(time.time() - ts, 1), **evaluate(c, pt, thr))
                rows.append(r)
                preds.append(pd.DataFrame(dict(seed=seed, fold=k, model=mname, id=c["id"], user=c["user"],
                                               scenario=c["scenario"], label=c["label"], prob=pt)))
                print(f"  {mname:18s} AUPRC {r['auprc']:.3f} (chance {r['chance']:.4f})  "
                      f"P {r['precision']:.2f} R {r['recall']:.2f}  "
                      f"insiders {r['insiders_found']}/{r['insiders_in_test']}")
            if rows:
                pd.DataFrame(rows).to_csv(res_csv, mode="a", index=False, header=not res_csv.exists())
                pd.concat(preds).to_csv(pred_csv, mode="a", index=False, header=not pred_csv.exists())
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min")
    summarise(out)


if __name__ == "__main__":
    main()
