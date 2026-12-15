"""Experiment settings used for every result reported in the thesis.

Changing any value here changes the results. The values below are the ones that
produced the numbers in `results/` (see also `results/main/config.json`).
"""
import os

# Cross-validation
SEEDS = [0, 1, 2]          # 3 repetitions of ...
N_FOLDS = 5                # ... 5-fold stratified CV  -> 15 test folds per condition
VAL_FRACTION = 0.2         # share of each training fold used for validation

# MLP (d -> 64 -> 32 -> 1)
LR = 1e-3
BATCH_SIZE = 32

# Federated learning
ROUNDS = 50                # communication rounds
LOCAL_EPOCHS = 2           # local epochs per round
N_CLIENTS = 20             # clients for the IID and Dirichlet partitions
DIRICHLET_ALPHA = 0.5      # label-skew strength (lower = more uneven)
FEDPROX_MU = 0.01          # FedProx proximal weight

# Random Forest
RF_TREES = 300

# Differential privacy (DP-SGD with Opacus)
DP_EPSILONS = [None, 8, 4, 2, 1]   # None = clipping only, no noise (the reference)
DP_DELTA = 1e-5                    # below 1 / n_train (about 1 / 640)
DP_CLIP = 1.0                      # per-sample gradient clipping norm C
DP_EPOCHS = 30
DP_BATCH = 64                      # expected (Poisson) batch size
DP_LR = 5e-3

# Federated model is the MLP; this is the number of centralised epochs that matches
# the number of passes over the data in federated training (50 rounds x 2 epochs).
CENTRAL_EPOCHS = ROUNDS * LOCAL_EPOCHS

DEVICE = "cpu"             # tiny MLP: CPU is as fast as a GPU and fully reproducible

# Smoke-test mode: INSIDER_PRIVACY_SMOKE=1 shrinks everything so a script finishes in
# seconds (used to check that the pipeline runs end to end; the numbers are meaningless).
if os.environ.get("INSIDER_PRIVACY_SMOKE") == "1":
    SEEDS, N_FOLDS, ROUNDS, LOCAL_EPOCHS, RF_TREES, DP_EPOCHS = [0], 2, 2, 1, 20, 2
    CENTRAL_EPOCHS = ROUNDS * LOCAL_EPOCHS


def as_dict():
    """Settings in the same shape as the original run's cv2_config.json."""
    return dict(seeds=SEEDS, folds=N_FOLDS, rounds=ROUNDS, local_epochs=LOCAL_EPOCHS,
                clients=N_CLIENTS, alpha=DIRICHLET_ALPHA, mu=FEDPROX_MU,
                dp=dict(delta=DP_DELTA, clip=DP_CLIP, epochs=DP_EPOCHS, batch=DP_BATCH, lr=DP_LR))
