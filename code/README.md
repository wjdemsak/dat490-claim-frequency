# DAT 490 Capstone: Automobile Insurance Claim Frequency

Sang Hoon Byeon and Sang In Byeon, Arizona State University, Fall 2026

Code, data and results for our report.

- `eda/` - exploratory analysis (`eda.py`) with its tables and figures
- `scripts/` - data preparation, models, evaluation and figures
- `data/` - freMTPL2freq and the INSEE and Eurostat regional data
- `outputs/` - result tables, figures and the chosen model settings

## How to run

We used Python 3.13 (3.12 for the EDA). Install with `pip install -r requirements.txt`, run `python eda/eda.py`,
then the scripts in this order:

1. `01_build_regional.py`, `02_build_modeling_data.py` - build the data
2. `03_glm.py`, `06_calibration_all_feature_sets.py`, `05_age_sensitivity.py`, `07_model_checks.py`,
   `13_glm_reference_curves.py` - GLM
3. `10_tree_models_cv.py hgb`, then `rf`, then `summary` - forest and boosting tuning (takes hours)
4. `10b_glm_knot_edge_check.py`, `11_final_evaluation.py freeze`, `17_oof_calibration_checks.py`,
   `11_final_evaluation.py cvextras`, `12_smotenc_classifier.py cv` - checks on the training folds
5. `11_final_evaluation.py test --rerun`, `15_test_bootstrap.py`, `12_smotenc_classifier.py test` - test set
6. `04_figures.py`, `14_final_figures.py` - figures

`09_glm_test.py` is the GLM test run from our November 1 progress report. `11_final_evaluation.py test` needs
`--rerun` because our test results are already saved in `outputs/models/`.

## Not included

`data/processed/` and the large files in `outputs/models/` (cross-validation checkpoints, saved predictions and
fitted models, about 2.7 GB) are left out because of their size. The scripts make them again when run in the
order above.
