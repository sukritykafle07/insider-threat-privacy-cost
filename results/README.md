# Results

Every number in the thesis comes from a file in this folder. These are the outputs of the
original thesis run, copied unchanged (only the file names were tidied). Re-running a script
writes the same kind of files into the same folder.

| Folder / file | Thesis | Written by | Original name |
|---|---|---|---|
| `main/per_fold.csv` | Tables 4.1, 4.3, Fig. 4.1, 4.3 | `03_main_experiment.py` | `cv2_results_raw.csv` |
| `main/summary.csv`, `summary_formatted.csv` | Tables 4.1, 4.3 | `03` | `cv2_results_summary*.csv` |
| `main/recall_by_scenario.csv` | Table 4.5, Fig. 4.4 | `03` | `cv2_recall_by_scenario.csv` |
| `main/planned_comparisons.csv` | Table 4.6 | `03` | `cv2_claims_check.csv` |
| `main/config.json` | Section 3.8 | `03` | `cv2_config.json` |
| `training_budget/` | Table 4.2, Fig. 4.2 | `04_training_budget.py` | `cv4_budget_*` |
| `dp_sweep/` | Table 4.4 | `05_dp_sweep.py` | `cv6_dpsweep_*` |
| `tenure/rf_feature_sets.csv` | Section 4.9 | `06_tenure_check.py` | `cv5_rf_featuresets.csv` |
| `tenure/rates_*.csv` | Table 4.7 | `06` | `cv6b_rates_*` |
| `time_cutoff/` | Tables 4.8, 4.9 | `07_time_cutoff.py` | `cv3_timecut_*` (V0, V1) + `cv3b_timecut_*` (V1b, rule) |
| `text_event_level/` | Table 4.11 | `08_text_event_level.py` | `text_event_cv/` |
| `text_plus_behaviour/` | Table 4.12 | `09_text_plus_behaviour.py` | `text_plus_behaviour/` |
| `distilbert_first_run/training_log.csv` | Table 4.10 | earlier exploratory notebook (single split) | `distilbert_training.csv` |
| `missed_insiders/profiles.csv`, `spread.csv` | Tables 4.14, 4.15 | analysis notebook (not included) | `cv2_missed_insiders_*` |
| `revision_checks/` | Sections 4.7–4.9 | `10_revision_checks.py` | `rev_A`–`rev_D` |

Notes

* Per-fold files have one row per (seed, fold, condition): 3 seeds × 5 folds = 15 rows per condition.
* Files with one row per *user* (out-of-fold predictions, feature tables, per-user detection
  rates) are not published. The scripts still write them locally; `.gitignore` keeps them out.
* `main/planned_comparisons.csv` is the original thesis output. Script 03 writes the same tests
  with a `supported` column instead of the text `verdict`.
* `time_cutoff/per_fold.csv` joins the V0/V1 run and the V1b run. `tests_V0_vs_V1b.csv` compares
  V0 with V1b (column renamed from `V1` in the original file).
* `revision_checks/` used the first version of the per-day-rate results for its "rates" rows;
  the corrected version is the one in `tenure/` and in Table 4.7.
