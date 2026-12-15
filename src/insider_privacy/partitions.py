"""How the training users are split between simulated federated clients."""
import numpy as np
import pandas as pd

from . import config


def iid_parts(n, rng, n_clients=config.N_CLIENTS):
    """IID: equal random clients (about 32 users and two insiders each). Best case for FL."""
    return [p for p in np.array_split(rng.permutation(n), n_clients) if len(p)]


def dirichlet_parts(y, rng, n_clients=config.N_CLIENTS, alpha=config.DIRICHLET_ALPHA):
    """Label skew (Hsu et al., 2019): for each class, client shares ~ Dirichlet(alpha).

    With alpha = 0.5 some clients hold many insiders and others none.
    """
    parts = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        cuts = (np.cumsum(rng.dirichlet([alpha] * n_clients)) * len(idx)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idx, cuts)):
            parts[i].extend(chunk)
    return [np.array(p) for p in parts if len(p)]


def ldap_parts(users, group):
    """One client per real organisational unit (CERT LDAP department, 22 units).

    users: user ids of the training rows; group: dict user id -> unit name.
    """
    g = pd.Series([group.get(u, "Unknown") for u in users])
    return [np.array(ix) for ix in g.groupby(g).indices.values()]
