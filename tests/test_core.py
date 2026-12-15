"""Unit tests for the shared code (synthetic data only, runs in seconds)."""

import numpy as np
import pandas as pd
import pytest
import torch

from insider_privacy import config as C
from insider_privacy.evaluation import cond_seed, cv_splits, metrics, pick_threshold, scale
from insider_privacy.models import make_model, predict
from insider_privacy.partitions import dirichlet_parts, iid_parts, ldap_parts
from insider_privacy.stats import holm, run_tests, supported
from insider_privacy.training import run_central_mlp, run_fed


def toy(n=1000, n_pos=70, d=8, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    X = rng.normal(size=(n, d)).astype(np.float32) + y[:, None] * 1.5
    return X, y


def test_cv_splits_sizes_and_no_overlap():
    X, y = toy()
    splits = list(cv_splits(X, y))
    assert len(splits) == len(C.SEEDS) * C.N_FOLDS == 15
    for _, _, tr, va, te in splits:
        assert len(te) == 200 and y[te].sum() == 14
        assert len(tr) == 640 and len(va) == 160
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))


def test_scaling_uses_training_rows_only():
    X, y = toy()
    tr, va, te = np.arange(0, 600), np.arange(600, 800), np.arange(800, 1000)
    Xtr, _, _ = scale(X, tr, va, te)
    assert np.allclose(Xtr.mean(0), 0, atol=1e-5)


def test_threshold_grid_and_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    t = pick_threshold(p, y)
    assert 0.4 < t <= 0.6
    m, yhat = metrics(y, p, t)
    assert m["f1"] == 1.0 and m["auprc"] == 1.0 and list(yhat) == [0, 0, 1, 1]


def test_holm_matches_hand_calculation():
    adj = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_supported_needs_both_significance_and_consistency():
    assert supported({"p_holm": 0.001, "wins_a": 13, "n": 15})
    assert supported({"p_holm": 0.001, "wins_a": 2, "n": 15})
    assert not supported({"p_holm": 0.001, "wins_a": 10, "n": 15})
    assert not supported({"p_holm": 0.2, "wins_a": 15, "n": 15})


def test_run_tests_on_paired_folds():
    rows = [dict(seed=s, fold=f, condition=c, auprc=v)
            for s in range(3) for f in range(5)
            for c, v in [("good", 0.9 + 0.001 * f), ("bad", 0.5 + 0.001 * s)]]
    out = run_tests(pd.DataFrame(rows), [("q", "good", "bad")])
    assert out.loc[0, "wins_a"] == 15 and out.loc[0, "supported"]


def test_partitions_cover_every_row_once():
    _, y = toy(640, 45)
    rng = np.random.default_rng(0)
    for parts in (iid_parts(len(y), rng), dirichlet_parts(y, rng)):
        allidx = np.concatenate(parts)
        assert sorted(allidx.tolist()) == list(range(len(y)))
    users = np.array([f"U{i}" for i in range(10)])
    parts = ldap_parts(users, {u: ("A" if i < 4 else "B") for i, u in enumerate(users)})
    assert sorted(len(p) for p in parts) == [4, 6]


def test_cond_seed_is_stable():
    assert cond_seed(0, 0, "FedAvg IID") == cond_seed(0, 0, "FedAvg IID")
    assert cond_seed(0, 0, "FedAvg IID") != cond_seed(0, 1, "FedAvg IID")


def test_model_and_trainers_learn_a_separable_problem():
    torch.manual_seed(0)
    X, y = toy(400, 40)
    idx = np.random.default_rng(1).permutation(400)
    tr, va, te = idx[:240], idx[240:320], idx[320:]
    Xtr, Xva, Xte = scale(X, tr, va, te)
    assert predict(make_model(X.shape[1]), Xte).shape == (80,)
    m = run_central_mlp(Xtr, y[tr], Xva, y[va], epochs=10)
    assert metrics(y[te], predict(m, Xte), 0.5)[0]["auroc"] > 0.9
    g = run_fed(Xtr, y[tr], Xva, y[va], iid_parts(len(tr), np.random.default_rng(0), 4), rounds=10)
    assert metrics(y[te], predict(g, Xte), 0.5)[0]["auroc"] > 0.8


def test_dp_sgd_spends_the_requested_budget():
    pytest.importorskip("opacus")
    from insider_privacy.training import run_dp_mlp
    torch.manual_seed(0)
    X, y = toy(400, 40)
    idx = np.random.default_rng(1).permutation(400)
    tr, va = idx[:300], idx[300:]
    Xtr, Xva, _ = scale(X, tr, va, va)
    _, spent, sigma, _ = run_dp_mlp(Xtr, y[tr], Xva, y[va], eps=8.0, epochs=3)
    assert spent <= 8.0 + 1e-6 and sigma > 0
