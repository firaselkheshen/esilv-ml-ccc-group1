# 13_two_stage — Two-stage: per-visit HGBR then per-patient smoothing

## Question / hypothesis
A two-stage model — stage 1 produces out-of-fold visit-level predictions, stage 2 fits a per-patient linear smoother (or uses patient-mean + slope as extra features into a second HGBR) — will reduce the intra-patient residual variance by enforcing trajectory smoothness, targeting the ~2 RMSE leaderboard region.

## Motivation
The per-visit model in stages 09–12 predicts each visit independently. The true OFF is a smooth monotone trajectory per patient. After stage 1, the out-of-fold predictions for a patient's visits should already be correlated; a second stage that fits a line through them (by time_since_diagnosis) and returns the smoothed value should reduce noise without any new data leakage.

## Method
Stage 1: best model from 09–12, evaluated with GroupKFold(5) to produce out-of-fold (OOF) visit-level predictions. The OOF predictions are constructed fold-by-fold: for each fold, fit stage-1 on train folds, predict on val fold, collect. At test time, stage-1 is refit on all training data.

Stage 2: for each patient (in training), fit a linear model of `oof_pred ~ time_since_diagnosis`. The smoothed prediction for each visit is the fitted value at that visit's time_since_diagnosis. For patients with 1 visit, stage-2 = stage-1.

Implementation: a `Pipeline`-compatible two-stage estimator where `fit` runs the GroupKFold OOF internally. Cross-validation for the overall model uses a fresh `GroupKFold(5)` — each outer fold fits stage-1 on its training data (with an inner GroupKFold for the OOF), then fits stage-2 on those OOF residuals, then evaluates on the outer val fold. No leakage of OOF predictions across outer folds.

Evaluation: GroupKFold(5) on patient_id. Compare vs. best prior.

Hub key: `13_two_stage`. Submission CSV if gain > fold std.

## Risks
- Nested CV (outer + inner GroupKFold) is expensive; inner GroupKFold uses n_splits=3 to keep runtime reasonable.
- The linear smoother in stage 2 is a strong inductive bias (monotone progression); patients with non-monotone trajectories will be hurt.
- If stage-1 already captures most of the trajectory structure, stage-2 may add little.

## Status
- State: planned
- Approved by user on: —
- Headline result: —
- Implication for next iteration: —
