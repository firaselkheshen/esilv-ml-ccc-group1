# 03_ridge_alpha

## Question / hypothesis

Does varying Ridge's regularisation strength (alpha) produce a meaningfully
different RMSE compared with the alpha=1.0 baseline (RMSE 10.6657 from
02_ridge), on the same eight numeric features and the same 80/20 holdout?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 2 — direct next step)
- **Source(s):**
  - Day 2 guide step 2: "Ridge(alpha=…) is the knob: larger alpha shrinks
    coefficients more. Change it, re-run evaluate, keep the one that beats
    dummy by the most."
- **Why this matters:** Alpha controls the trade-off between fit and
  regularisation. Before moving to more complex models, it is worth checking
  whether the default alpha=1.0 is already near-optimal or whether a different
  value would yield a substantially better RMSE.

## Method

- **Files touched:** `experiments/03_ridge_alpha.py` only. `02_ridge` is
  not modified.
- **Alpha values swept:** 0.01, 0.1, 1.0, 10.0, 100.0 (guide suggests
  0.1, 1.0, 10.0; range extended for context).
- **Change versus 02_ridge:** estimator key per alpha; everything else
  identical — same eight features, `SimpleImputer(strategy="median")`,
  same explicit split `[(idx_train, idx_test)]`, `random_state=42`,
  8 918 holdout rows.
- **Evaluation:** `skore.evaluate(models_dict, X, y, splitter=split)` where
  `models_dict` maps each alpha label to its pipeline. All five alphas are
  evaluated in a single `ComparisonReport` on identical rows.
- **Cross-validation:** same single 80/20 holdout as 02_ridge (not grouped CV).
- **Out of scope:** feature scaling, grouped CV, categorical features, HGBR.
- **No submission CSV generated.** No Skore Hub report published.

## Risks / things that could invalidate the result

- **Row leakage (inherited from 02_ridge):** same patient visits can appear
  on both sides. Applies equally to all alphas, so the alpha comparison is
  internally valid; the absolute RMSE values remain optimistic.
- **Small alpha range may miss a global minimum:** alpha < 0.01 approaches
  OLS (unregularised); alpha >> 100 approaches the dummy mean. The range
  0.01–100 spans five decades and is sufficient to characterise the
  sensitivity given the observed flat response.
- **Unscaled features:** Ridge regularises in coefficient space, not effect
  space (see 02_ridge Risks). The alpha that looks optimal here may differ
  from the optimal after standardisation.

## Status

- **State:** done
- **Approved by user on:** 2026-10-14
- **Headline result:** RMSE varies negligibly across all five alphas
  (0.01–100.0) on this holdout. Alpha=100.0 gives the lowest unrounded value
  (10.665615 vs. 10.665699 for alpha=1.0); the maximum observed delta is
  0.000084, well below any meaningful threshold. Alpha=0.01 through 10.0 all
  produce the same result to six decimal places (10.665699). No alpha yields
  a notably different RMSE on this split.
- **Implication for next iteration:** RMSE changes very little across five
  decades of alpha (0.01–100.0) on this 35 672-row, 8-feature training split.
  The demonstrated conclusion is that further alpha tuning in this range is not
  worth pursuing. Whether this reflects the data volume, the feature set, or
  both is not established here. The useful next steps are GroupKFold evaluation
  (step 3, to get an honest patient-level estimate) and HGBR (step 4, to
  test a non-linear model that handles missingness natively).
