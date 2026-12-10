# 09_feature_engineering — Time-since-diagnosis + missingness flags

## Question / hypothesis
Adding `time_since_diagnosis = age - age_at_diagnosis` and binary missing-value flags for the five most-missing columns will give HGBR a cleaner signal of disease progression and explicit NaN-awareness, reducing RMSE vs. 08 (≈7.52).

## Motivation
The current best uses raw `age` and `age_at_diagnosis` separately. Their difference is the natural disease-progression clock and is directly referenced in the challenge description. Missingness in `on`, `off`, `ledd`, `time_since_intake_on`, `time_since_intake_off` is high (29–79 %) and is itself informative (e.g., OFF-only visits vs. ON-only visits differ clinically). HGBR handles NaNs natively but cannot represent "this column was measured" without an explicit flag. One change: feature set only; same HGBR, same GroupKFold(5).

## Method
Feature engineering (computed from X only, no target):
- `time_since_diagnosis = age - age_at_diagnosis`
- Five binary flags: `on_missing`, `off_missing`, `ledd_missing`, `time_since_intake_on_missing`, `time_since_intake_off_missing`
- All 8 original numeric cols kept; `cohort`, `gene`, `rater_id` kept for the TableVectorizer.

Model: `tabular_pipeline("regressor")` with both random states = 0 (same as 06/07/08), evaluated on the 11-column + 7-new-col matrix.

Evaluation: GroupKFold(5) on patient_id. Compare mean RMSE ± std vs. 08 baseline (7.5203 ± 0.1157).

Hub key: `09_feature_engineering`. Submission CSV written if CV gain > fold std.

## Risks
- `time_since_diagnosis` is a linear combination of two already-present features; tree-based models may already learn it implicitly → marginal gain.
- Missing flags are constant for some columns across patients with complete data → noise for those patients.

## Status
- State: planned
- Approved by user on: —
- Headline result: —
- Implication for next iteration: —
