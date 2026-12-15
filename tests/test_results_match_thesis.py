"""The saved results reproduce the numbers reported in the thesis (no dataset needed)."""
import pathlib

import pandas as pd
import pytest

R = pathlib.Path(__file__).resolve().parents[1] / "results"


def mean_auprc(path, cond, col="condition"):
    d = pd.read_csv(R / path)
    return round(d[d[col] == cond].auprc.mean(), 3)


@pytest.mark.parametrize("cond, expected", [
    ("RF centralised", 0.961), ("MLP centralised", 0.845), ("FedAvg IID", 0.650),
    ("FedAvg LDAP", 0.708), ("FedProx Dirichlet", 0.684),
    ("DP-SGD MLP ε=∞ (clip only)", 0.835), ("DP-SGD MLP ε=8", 0.674), ("DP-SGD MLP ε=4", 0.629),
    ("DP-SGD MLP ε=2", 0.435), ("DP-SGD MLP ε=1", 0.155)])
def test_main_table(cond, expected):                       # Tables 4.1 and 4.3
    assert mean_auprc("main/per_fold.csv", cond) == expected


def test_every_condition_has_15_folds():
    d = pd.read_csv(R / "main/per_fold.csv")
    assert d.groupby("condition").size().eq(15).all() and d.condition.nunique() == 17


@pytest.mark.parametrize("cond, expected", [
    ("FedAvg IID R50 E2", 0.650), ("FedAvg LDAP R300 E2", 0.811),
    ("MLP central 5 ep", 0.662), ("MLP central 100 ep", 0.845)])
def test_training_budget(cond, expected):                  # Table 4.2
    assert mean_auprc("training_budget/per_fold.csv", cond) == expected


def test_supported_claims():                               # Table 4.6
    q = pd.read_csv(R / "main/planned_comparisons.csv")
    ok = q[q.verdict.str.startswith("SUPPORTED")].question.str.split().str[0].tolist()
    assert ok == ["Q1", "Q2", "Q2w", "Q7", "Q7", "Q7", "Q7"]


def test_scenario_two_recall():                            # Table 4.5
    s = pd.read_csv(R / "main/recall_by_scenario.csv", index_col=0)["Scenario 2 (n=30)"].round(3)
    assert s["MLP centralised"] == 0.511 and s["FedAvg IID"] == 0.100 and s["DP-SGD MLP ε=8"] == 0.033


def test_time_cutoff():                                    # Tables 4.8 and 4.9
    d = pd.read_csv(R / "time_cutoff/per_fold.csv")
    m = d.groupby(["variant", "condition"]).auprc.mean().round(3)
    assert m["V0 whole period", "RF centralised"] == 0.943
    assert m["V1b pre-onset", "RF centralised"] == 0.527
    assert m["V1b pre-onset", "Rule: any drive use"] == 0.111


def test_rates():                                          # Table 4.7
    assert mean_auprc("tenure/rates_per_fold.csv", "RF centralised (rates)") == 0.929


def test_text_experiments():                               # Tables 4.11 and 4.12
    e = pd.read_csv(R / "text_event_level/summary.csv", index_col=0)
    assert round(e.loc["distilbert", "auprc_mean"], 3) == 0.329
    assert round(e.loc["tfidf", "auprc_mean"], 3) == 0.206
    assert mean_auprc("text_plus_behaviour/fold_results.csv", "MLP centralised + text") == 0.872
