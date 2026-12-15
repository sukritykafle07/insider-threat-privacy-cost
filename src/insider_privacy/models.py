"""The detector: a small multilayer perceptron (MLP).

An MLP is used for every centralised, federated and private condition because
FedAvg averages model weights and DP-SGD clips per-sample gradients, and both need
a model trained by gradient descent. The Random Forest baseline has no weights to
average, so it is used as a centralised reference only.
"""
import torch
import torch.nn as nn

from . import config


class InsiderMLP(nn.Module):
    """d -> 64 -> 32 -> 1 with ReLU, dropout 0.2 and a sigmoid output."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_model(d: int) -> InsiderMLP:
    return InsiderMLP(d).to(config.DEVICE)


def predict(model: nn.Module, X):
    """Insider probability for each row of X (numpy float32 array)."""
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X).to(config.DEVICE)).cpu().numpy()
