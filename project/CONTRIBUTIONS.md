# Contributions

| Module | Owner | Files | Shared work |
|---|---|---|---|
| 1. Data audit, preprocessing, sensitivity and error analysis | Maxence Pinard | `src/prepare_data.py`, `src/sensitivity.py`, `src/errors.py`, `report/results/sensitivity.csv`, `report/results/errors_by_category.csv`, `report/results/errors_feature_medians.csv` | Optional `df` argument of `load_splits` in `src/evaluation.py` (merged through Firas's pull request #2, since he owns that file). Report: dataset, exploration, cleaning choices, data limitations, sensitivity to the cleaning choices, error analysis (also given to Firas for the README) |
| 2. Baseline, evaluation protocol, generalization and final test | Firas El Kheshen | `src/evaluation.py`, `src/baseline.py`, `src/generalization.py`, `src/final_test.py`, `report/results/validation_baselines.csv`, `report/results/leave_one_attack_out.csv`, `report/results/test_final.csv`, `report/results/test_operating_points.csv` | Optional `max_fpr` argument of `threshold_at_fpr` in `src/evaluation.py`. Report: problem formalisation, split, metrics, baseline results, limits of the Week 2 baseline, comparison with the baseline, attack types never seen in training, final test results, recall at other alert budgets; README |
| 3. Advanced models, imbalance and feature analysis | Tristan Perrot | `src/imbalance.py`, `src/models.py`, `src/features.py`, `report/results/validation_imbalance.csv`, `report/results/grid_forest.csv`, `report/results/forest_params.json`, `report/results/validation_models.csv`, `report/results/feature_importance.csv`, `report/results/feature_subsets.csv` | Report: imbalance results, tuned random forest, MLP and soft voting, feature importance and top-k feature study; requirements.txt |

The Week 2 code of all three modules was brought over in one commit(`0061a47`). From Week 3 each member worked on their own branch and merged it through their own pull request:

- Week 3: #1 Tristan (`week3/models`), #2 Firas (`week3/generalization`), #3 Maxence (`week3/sensitivity`), then #4 Firas (`week3/governance`, AI governance files).
- Week 4: #5 Firas (`week4/final-test`), #6 Tristan (`week4/features`), #7 Maxence (`week4/errors`).

The README update for Week 4 (`1bda230`) was committed by Firas directly on `main`.
