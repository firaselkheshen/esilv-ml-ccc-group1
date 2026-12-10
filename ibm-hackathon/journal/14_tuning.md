# 14_tuning — Hyperparameter tuning + ensemble of HGBR seeds

## Question / hypothesis
Tuning `learning_rate`, `max_iter` (with early stopping), `max_leaf_nodes`, and `l2_regularization` on the best feature set, then averaging 2–3 HGBR models (different random seeds) plus a Ridge on the patient-level features, will squeeze the last RMSE points and reduce variance.

## Motivation
The prior experiments fixed HGBR at its defaults. The best feature set (from 09–13) likely has a sweet spot in regularization strength and tree complexity. Early stopping with a validation fraction avoids over-iteration. A seed ensemble reduces variance cheaply (each model is already fast). Adding a Ridge on the patient-level aggregate features (which are smooth and low-variance) as a blend component may help extrapolation to unseen patients.

## Method
Hyperparameter search: `HalvingGridSearchCV` (sklearn) with GroupKFold(3) on patient_id as inner CV. Grid:
- `learning_rate`: [0.05, 0.1, 0.2]
- `max_iter`: [300, 500] with `early_stopping=True`, `n_iter_no_change=20`
- `max_leaf_nodes`: [31, 63, 127]
- `l2_regularization`: [0.0, 0.1, 1.0]

Best params used for the tuned model. Evaluate with GroupKFold(5).

Ensemble: average predictions of:
1. Tuned HGBR (seed 0)
2. Same params, seed 1
3. Same params, seed 2
4. Ridge on patient-level features (pt_off_mean, pt_off_slope, pt_off_fit_at_visit, pt_on_mean, pt_visit_count)

Final blend: equal weights or Ridge stacking (fit weights on OOF predictions).

Evaluation: GroupKFold(5). Compare vs. best prior.

Hub key: `14_tuning`. Submission CSV written (this is the final tuned model).

## Risks
- Inner CV for tuning increases runtime significantly — may need to reduce grid size.
- Ensemble with equal weights may underperform a tuned single model if the Ridge component adds noise.
- Over-tuning on grouped CV (5 folds) with a small grid is still possible.

## Status
- State: planned
- Approved by user on: —
- Headline result: —
- Implication for next iteration: —
