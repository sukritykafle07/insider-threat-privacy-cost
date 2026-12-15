"""Loading the user feature table, the official answer key and the LDAP departments.

Expected layout of the data folder (nothing here is included in the repository;
see data/README.md for how to obtain CERT r4.2):

    <data-dir>/
        r4.2/                     raw logs: logon.csv, device.csv, file.csv, email.csv,
                                  psychometric.csv (and LDAP/ if already extracted)
        answers/insiders.csv      official CERT answer key (+ answers/r4.2-1 ... r4.2-3)
        processed/                written by scripts/01_build_features.py and 02_extract_ldap.py
"""
import glob
import os

import numpy as np
import pandas as pd

from . import config

FEATURES_FILE = "user_features_combined.csv"
LDAP_FILE = "ldap_roles_r42.csv"


def processed_dir(data_dir):
    return os.path.join(data_dir, "processed")


def load_features(data_dir):
    """Return (df, USERS, Y, BEH, NLP).

    df has one row per user (1,000 rows), BEH are the 30 behavioural columns and NLP the
    10 VADER sentiment columns, in file order (the order matters for exact reproduction).
    """
    df = pd.read_csv(os.path.join(processed_dir(data_dir), FEATURES_FILE))
    if "is_insider" not in df.columns:
        df["is_insider"] = df["label"].astype(int)
    df = df.drop(columns=[c for c in ["label"] if c in df.columns])   # label can never be a feature
    users = df["user"].values
    y = df["is_insider"].values.astype(int)
    nlp = [c for c in df.columns if c.startswith("nlp_")]
    beh = [c for c in df.columns if c not in nlp + ["user", "is_insider"]
           and pd.api.types.is_numeric_dtype(df[c])]
    assert len(df) <= 1100, "More than 1,100 users: this is not CERT r4.2"
    assert set(np.unique(y)) <= {0, 1}
    return df, users, y, beh, nlp


def answers_dir(data_dir):
    d = os.path.join(data_dir, "answers")
    if not os.path.exists(os.path.join(d, "insiders.csv")):
        raise FileNotFoundError(f"Official answer key not found at {d}/insiders.csv")
    return d


def load_answer_key(data_dir):
    """The 70 r4.2 insiders from the official answer key: user, scenario, start, end."""
    key = pd.read_csv(os.path.join(answers_dir(data_dir), "insiders.csv"))
    key = key[key["dataset"].astype(str) == "4.2"].copy()
    key["scenario"] = key["scenario"].astype(int)
    assert len(key) == 70, f"expected 70 r4.2 insiders, got {len(key)}"
    return key


def load_scenarios(data_dir, users=None, y=None):
    """dict user -> scenario (1, 2 or 3). Checks that it matches the feature-file labels."""
    key = load_answer_key(data_dir)
    if users is not None and y is not None:
        assert set(key["user"]) == set(np.asarray(users)[np.asarray(y) == 1]), \
            "Feature-file labels do NOT match the official answer key"
    return dict(zip(key["user"], key["scenario"]))


def malicious_email_ids(data_dir):
    """Ids of the emails listed as malicious in the r4.2 answer files -> (scenario, user)."""
    mal = {}
    for f in glob.glob(os.path.join(answers_dir(data_dir), "r4.2-*", "*.csv")):
        scen = int(os.path.basename(os.path.dirname(f)).split("-")[-1])
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:                      # rows have different numbers of fields
                parts = line.split(",", 4)
                if len(parts) >= 4 and parts[0].strip() == "email":
                    mal[parts[1].strip().strip('{}"')] = (scen, parts[3].strip())
    return mal


def load_ldap_groups(data_dir, n_clients=config.N_CLIENTS, verbose=True):
    """dict user -> organisational unit, using the LDAP column whose number of units is
    closest to the number of IID/Dirichlet clients (r4.2: 'department', 22 units).
    Returns (group, column) or (None, None) if the LDAP table has not been built."""
    path = os.path.join(processed_dir(data_dir), LDAP_FILE)
    if not os.path.exists(path):
        if verbose:
            print(f"LDAP table not found ({path}); LDAP conditions will be skipped. "
                  "Run scripts/02_extract_ldap.py first.")
        return None, None
    ldap = pd.read_csv(path)
    if "user_id" in ldap.columns:
        ldap = ldap.rename(columns={"user_id": "user"})
    opts = {c: ldap[c].nunique() for c in ["functional_unit", "department", "business_unit", "role"]
            if c in ldap.columns and ldap[c].nunique() >= 3}
    if not opts:
        return None, None
    col = min(opts, key=lambda c: abs(opts[c] - n_clients))
    if verbose:
        print(f"LDAP clients: column '{col}' with {opts[col]} units")
    return dict(zip(ldap["user"], ldap[col].astype(str))), col
