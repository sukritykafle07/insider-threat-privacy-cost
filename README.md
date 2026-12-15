# Measuring the Cost of Privacy in Insider Threat Detection

**Federated learning, differential privacy and the insiders they miss**

Code and results for my Master's thesis (Master of Applied Technologies, School of Computing,
Manukau Institute of Technology and Unitec, 2026).

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

## In one paragraph

Insider threats come from people who already have trusted access, so the data that could reveal
them (logons, file and USB activity, email) is also personal data about every employee.
Federated learning (FL) and differential privacy (DP) are often suggested as ways to build a
detector without collecting that data in one place, but how much detection they cost has rarely
been measured. This project measures it on the **CMU CERT Insider Threat Dataset r4.2**
(1,000 users, 70 insiders) with a careful protocol: 3 × 5-fold cross-validation, every setting
chosen on validation data only, and paired Wilcoxon tests with Holm correction.

## Key findings

| Question | Result (AUPRC, chance = 0.07) |
|---|---|
| How good is a centralised detector? | Random Forest **0.961**, neural network (MLP) **0.845** |
| What does federated learning cost? | FedAvg (50 rounds) drops to **0.650**, but a centralised MLP with the same small training budget gets **0.662**. With 300 rounds and 22 department clients FedAvg reaches **0.811**, not reliably different from centralised. Most of the "cost of federation" was a cost in communication rounds. |
| What does differential privacy cost? | Large and consistent: **0.835** (clipping only) → **0.674 / 0.629 / 0.435 / 0.155** at ε = 8 / 4 / 2 / 1 |
| Who gets missed? | Scenario 2 insiders (slow job search, then data theft). The centralised MLP catches 51%, well-trained FL 48%, DP models at most 3%. |
| Can insiders be caught *before* the attack? | Much harder: the RF falls from 0.943 to **0.527** when a removable-drive onset is excluded (no-learning rule: 0.111). Scores on this dataset are optimistic. |
| Does email text help? | VADER sentiment: no reliable gain. A text score from the answer-file emails helps the centralised MLP a little (0.845 → 0.872) but not FedAvg. |

<p align="center">
  <img src="figures/fig1_cv_results.png" width="95%" alt="AUPRC, AUROC and F1 for every condition over 15 test folds">
</p>
<p align="center">
  <img src="figures/fig3_dp_tradeoff.png" width="48%" alt="DP-SGD privacy-utility trade-off">
  <img src="figures/fig4_convergence.png" width="48%" alt="Validation AUPRC against optimisation steps">
</p>

All tables are in [docs/results_tables.md](docs/results_tables.md) and the raw per-fold numbers in
[results/](results/README.md).

## What is in this repository

```
src/insider_privacy/      reusable code
  features.py             behavioural (30) and VADER email-sentiment (10) features per user
  models.py               the MLP detector (d → 64 → 32 → 1)
  training.py             centralised training, FedAvg / FedProx, DP-SGD (Opacus)
  partitions.py           IID, Dirichlet (label skew) and LDAP-department client splits
  evaluation.py           3 × 5-fold CV, train-only scaling, validation-only thresholds, metrics
  stats.py                paired Wilcoxon tests, Holm correction, "supported claim" rule
  data.py                 loading the feature table, answer key and LDAP departments
scripts/                  one script per experiment (see below)
results/                  every number reported in the thesis (CSV / JSON)
figures/                  the thesis figures (PNG + PDF)
docs/results_tables.md    the main tables, regenerated from results/
notebooks/                results_walkthrough.ipynb: a short tour of the results (no data needed)
tests/                    unit tests + checks that results/ matches the thesis
```

| Script | Thesis section | What it does |
|---|---|---|
| `01_build_features.py` | 3.5 | Builds one row of 40 features per user from the raw logs |
| `02_extract_ldap.py` | 3.3.2 | Extracts the user → department table used for LDAP clients |
| `03_main_experiment.py` | 4.2–4.8 | 17 conditions: RF, MLP, FedAvg/FedProx (IID, Dirichlet, LDAP), class weighting, VADER, DP-SGD ε ∈ {∞, 8, 4, 2, 1} |
| `04_training_budget.py` | 4.4 | Is the federation cost just under-training? (more rounds / local epochs) |
| `05_dp_sweep.py` | 4.6 | Does the DP cost depend on epochs, batch size and clipping? |
| `06_tenure_check.py` | 4.9 | Tenure confound: per-active-day rates instead of counts |
| `07_time_cutoff.py` | 4.10 | Detection using only activity before the attack starts |
| `08_text_event_level.py` | 4.11 | Email-level DistilBERT vs TF-IDF, with keyword masking |
| `09_text_plus_behaviour.py` | 4.11 | Adds a text score to the user-level detectors |
| `10_revision_checks.py` | 4.7–4.9 | Pooled scenario recall, per-scenario AUROC, 95% intervals, tenure rule |
| `make_tables_and_figures.py` | — | Rebuilds `figures/` and `docs/results_tables.md` from `results/` |

## How to run

Clone or download this repository, then:

```bash
cd insider-threat-privacy-cost
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# No dataset needed: rebuild figures and tables from the saved results, and run the tests
python scripts/make_tables_and_figures.py
pytest
```

To re-run the experiments you need CERT r4.2 (not included, see [data/README.md](data/README.md)):

```bash
python scripts/01_build_features.py --data-dir data         # ~15 min, reads ~15 GB of logs
python scripts/02_extract_ldap.py   --data-dir data
python scripts/03_main_experiment.py --data-dir data        # ~2-3 h on CPU, resumable
python scripts/04_training_budget.py --data-dir data        # and so on for 05-10
```

Every script takes `--data-dir` and `--out`, saves after each fold and resumes if stopped.
Set `INSIDER_PRIVACY_SMOKE=1` to run any script in a few seconds with tiny settings (a check
that the pipeline works end to end; the numbers are meaningless).
Script 08 (DistilBERT) needs a CUDA GPU; everything else runs on CPU.

## Method in brief

* **Unit of analysis:** one user, one feature vector (30 behavioural + 10 sentiment features).
* **Evaluation:** 3 seeds × 5-fold stratified CV = 15 test folds of 200 users (14 insiders).
  20% of each training fold is held out for validation; the epoch / round and the decision
  threshold are chosen on validation data only. Scaling is fitted on training data only.
* **Federated learning:** simulated FedAvg (McMahan et al., 2017) and FedProx (μ = 0.01) with
  20 IID clients, 20 Dirichlet (α = 0.5) clients, or 22 clients defined by real LDAP departments.
* **Differential privacy:** user-level DP-SGD with Opacus 1.6 (clip C = 1, Poisson batches of 64,
  30 epochs, RDP accountant, δ = 1e-5), against a clipping-only (ε = ∞) reference.
* **Statistics:** paired Wilcoxon signed-rank tests over the 15 folds, Holm-corrected. A claim
  is "supported" only if Holm p < 0.05 *and* one side wins in at least 12 of 15 folds.

## Limitations

CERT r4.2 is synthetic, the federation is simulated on one machine, and DP-SGD is applied
centrally (no secure aggregation). Most of the detection signal comes from activity during the
attack, and insiders in r4.2 tend to leave early, so the absolute scores are optimistic. The
results do not show compliance with any privacy law. One known issue in the feature code is
kept for reproducibility: `attachment_emails` counts all emails, so `attachment_ratio` is always 1
(use `fix_attachment_bug=True` in `features.behavioural_features` for new work).

## Data and privacy

No CERT data, per-user predictions or personal information are included. The dataset is
available from Carnegie Mellon University (see [data/README.md](data/README.md)).

## Citation

If you use this code, please cite the thesis (see [CITATION.cff](CITATION.cff)):

> Kafle, S. (2026). *Measuring the Cost of Privacy in Insider Threat Detection: Federated
> Learning, Differential Privacy and the Insiders They Miss.* Master's thesis, Manukau Institute
> of Technology and Unitec.

## Licence

Code: [MIT](LICENSE). The CERT dataset has its own terms of use.
