"""Centralised, federated (FedAvg / FedProx) and differentially private training.

All three trainers pick the best epoch or round on the VALIDATION set only
(highest validation AUPRC); the test fold is never used for any choice.

Note on reproducibility: the order of random-number calls matters. For example,
`run_fed` creates a fresh model for every client in every round before loading the
global weights into it. That initialisation is thrown away, but it advances the
PyTorch random generator, so it is kept to reproduce the published numbers exactly.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .models import make_model, predict


# ── Local training (used by every MLP condition) ─────────────────────────────
def local_train(model, X, y, epochs, g_state=None, mu=0.0, pos_weight=1.0,
                lr=config.LR, bs=config.BATCH_SIZE):
    """Adam + binary cross-entropy.

    pos_weight > 1 multiplies each insider's loss (class weighting).
    mu > 0 adds the FedProx proximal term (mu / 2) * ||w - w_global||^2.
    """
    opt = optim.Adam(model.parameters(), lr=lr)
    dl = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y, dtype=torch.float32)),
                    batch_size=bs, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            w = 1.0 + (pos_weight - 1.0) * yb           # insiders count pos_weight times
            loss = nn.functional.binary_cross_entropy(model(xb), yb, weight=w)
            if mu > 0:
                loss = loss + (mu / 2) * sum(((p - g_state[n]) ** 2).sum()
                                             for n, p in model.named_parameters())
            loss.backward()
            opt.step()


# ── Centralised MLP ─────────────────────────────────────────────────────────
def run_central_mlp(Xtr, ytr, Xva, yva, pos_weight=1.0, epochs=config.CENTRAL_EPOCHS,
                    return_log=False):
    """Train on pooled data; keep the epoch with the best validation AUPRC."""
    m, best, curve = make_model(Xtr.shape[1]), (-1.0, None, 0), []
    for e in range(1, epochs + 1):
        local_train(m, Xtr, ytr, 1, pos_weight=pos_weight)
        a = average_precision_score(yva, predict(m, Xva))
        curve.append(a)
        if a > best[0]:
            best = (a, copy.deepcopy(m.state_dict()), e)
    m.load_state_dict(best[1])
    if return_log:
        return m, dict(best_epoch=best[2], curve=curve)
    return m


# ── Federated learning ──────────────────────────────────────────────────────
def fed_avg(pairs):
    """FedAvg: average client weights, weighted by client size (McMahan et al., 2017)."""
    tot = sum(n for _, n in pairs)
    st = copy.deepcopy(pairs[0][0].state_dict())
    for k in st:
        st[k] = sum((n / tot) * m.state_dict()[k].float() for m, n in pairs)
    return st


def run_fed(Xtr, ytr, Xva, yva, parts, mu=0.0, pos_weight=1.0,
            rounds=config.ROUNDS, local_epochs=config.LOCAL_EPOCHS, return_log=False):
    """Simulated federated training.

    parts: list of index arrays, one per client (rows of Xtr held by that client).
    Every client takes part in every round. mu > 0 turns FedAvg into FedProx.
    The global model of the round with the best validation AUPRC is returned
    (this assumes the server holds a small labelled validation set).
    """
    g, best, curve = make_model(Xtr.shape[1]), (-1.0, None, 0), []
    for r in range(1, rounds + 1):
        gs, clients = copy.deepcopy(g.state_dict()), []
        for idx in parts:                         # every client trains, incl. those without insiders
            m = make_model(Xtr.shape[1])
            m.load_state_dict(gs)
            local_train(m, Xtr[idx], ytr[idx], local_epochs, g_state=gs, mu=mu, pos_weight=pos_weight)
            clients.append((m, len(idx)))
        g.load_state_dict(fed_avg(clients))
        a = average_precision_score(yva, predict(g, Xva))
        curve.append(a)
        if a > best[0]:
            best = (a, copy.deepcopy(g.state_dict()), r)
    g.load_state_dict(best[1])
    if return_log:
        steps = [math.ceil(len(p) / config.BATCH_SIZE) * local_epochs for p in parts]
        return g, dict(best_round=best[2], curve=curve,
                       steps_per_round_mean=float(np.mean(steps)), steps_per_round_max=max(steps))
    return g


# ── Differential privacy (DP-SGD) ───────────────────────────────────────────
def run_dp_mlp(Xtr, ytr, Xva, yva, eps, epochs=config.DP_EPOCHS, batch=config.DP_BATCH,
               clip=config.DP_CLIP, delta=config.DP_DELTA, lr=config.DP_LR):
    """User-level DP-SGD with Opacus (Abadi et al., 2016).

    Per-sample gradient clipping at `clip`, Gaussian noise, Poisson sampling and the
    Renyi-DP accountant. One row = one user, so the guarantee is user-level for model
    training. For a target `eps`, Opacus picks the noise multiplier sigma so that
    `epochs` epochs spend exactly that budget at `delta`.
    eps=None means noise 0 (clipping only): the like-for-like non-private reference.

    Returns (model, epsilon_spent, sigma, best_epoch).
    """
    from opacus import PrivacyEngine   # imported here so the rest works without Opacus

    m = make_model(Xtr.shape[1])
    opt = optim.Adam(m.parameters(), lr=lr)
    dl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)),
                    batch_size=batch, shuffle=True)
    pe = PrivacyEngine(accountant="rdp")
    if eps is None:
        m, opt, dl = pe.make_private(module=m, optimizer=opt, data_loader=dl,
                                     noise_multiplier=0.0, max_grad_norm=clip)
    else:
        m, opt, dl = pe.make_private_with_epsilon(module=m, optimizer=opt, data_loader=dl,
                                                  target_epsilon=eps, target_delta=delta,
                                                  epochs=epochs, max_grad_norm=clip)
    best = (-1.0, None, 0)
    for ep in range(1, epochs + 1):
        m.train()
        for xb, yb in dl:
            if len(xb) == 0:                      # Poisson sampling can give empty batches
                continue
            opt.zero_grad()
            nn.functional.binary_cross_entropy(m(xb), yb).backward()
            opt.step()
        a = average_precision_score(yva, predict(m, Xva))
        if a > best[0]:
            best = (a, copy.deepcopy(m._module.state_dict()), ep)
    spent = float("inf") if eps is None else pe.get_epsilon(delta)
    sigma = float(opt.noise_multiplier)
    out = make_model(Xtr.shape[1])
    out.load_state_dict(best[1])
    return out, spent, sigma, best[2]


def dp_name(eps):
    """Condition name used in the result files (and as the seed key)."""
    return "DP-SGD MLP ε=∞ (clip only)" if eps is None else f"DP-SGD MLP ε={eps}"
