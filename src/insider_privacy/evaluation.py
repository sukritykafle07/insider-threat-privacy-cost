"""Cross-validation splits, scaling, threshold choice, metrics and seeding."""
import zlib

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from . import config


def cv_splits(X, y, seeds=config.SEEDS, n_folds=config.N_FOLDS):
    """Yield (seed, fold, train_idx, val_idx, test_idx) for 3 x 5-fold stratified CV.

    Each test fold has 200 users (14 insiders). 20 % of each training fold (160 users,
    about 11 insiders) is held out as validation data, leaving 640 users for training.
    Every condition uses exactly the same splits, so comparisons are paired.
    """
    for seed in seeds:
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            tr_i, va_i = train_test_split(tr, test_size=config.VAL_FRACTION,
                                          stratify=y[tr], random_state=seed)
            yield seed, fold, tr_i, va_i, te


def scale(X, tr, va, te):
    """Standardise with statistics from the training part only (no leakage)."""
    sc = StandardScaler().fit(X[tr])
    return [sc.transform(X[i]).astype(np.float32) for i in (tr, va, te)]


def pick_threshold(p, y):
    """Decision threshold in {0.05, 0.10, ..., 0.95} with the best VALIDATION F1."""
    ts = np.round(np.arange(0.05, 0.951, 0.05), 2)
    return ts[int(np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0) for t in ts]))]


def metrics(y_true, prob, threshold):
    """AUPRC (primary; chance = insider share), AUROC, and F1/precision/recall at the threshold."""
    yhat = (prob >= threshold).astype(int)
    return dict(threshold=threshold,
                f1=f1_score(y_true, yhat, zero_division=0),
                precision=precision_score(y_true, yhat, zero_division=0),
                recall=recall_score(y_true, yhat, zero_division=0),
                auroc=roc_auc_score(y_true, prob),
                auprc=average_precision_score(y_true, prob)), yhat


def cond_seed(seed, fold, name):
    """A fixed seed for every (repetition, fold, condition), so each run can be repeated alone."""
    return (1000 * seed + 100 * fold + zlib.crc32(name.encode()) % 97) % (2 ** 31)


def seed_everything(seed, fold, name):
    s = cond_seed(seed, fold, name)
    torch.manual_seed(s)
    np.random.seed(s)


def scenario_recall(yhat, test_users, scen):
    """Share of each scenario's insiders flagged in one test fold (NaN if none present)."""
    out = {}
    for s in (1, 2, 3):
        ix = [i for i, u in enumerate(test_users) if scen.get(u) == s]
        out[f"recall_s{s}"] = float(np.mean(yhat[ix])) if ix else np.nan
    return out
