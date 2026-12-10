# 11_neighbour_visits — Neighbouring visits (lag/lead off/on, visit rank, time gaps)

## Question / hypothesis
Adding the previous and next off/on values for each patient visit, plus the time gap to those neighbours and the visit rank within the patient's sequence, will give the model local trajectory context (not just global patient means), helping it capture short-term fluctuation patterns.

## Motivation
Experiment 10 adds global patient-level summaries. This experiment adds **local** context: for each visit, what was the off/on at the visit immediately before and after (sorted by age)? The gap in time between visits matters too — a 6-month gap means more disease progression than a 1-month gap. Visit rank (1st, 2nd, … nth visit) and time since first visit are proxies for disease stage within a patient's trajectory. All computed from X columns only.

## Method
Sort each patient's visits by `age`. For each visit:
- `prev_off`, `prev_on`: off/on value at the immediately preceding visit (NaN for first visit, or if that visit's off/on is NaN)
- `next_off`, `next_on`: off/on value at the immediately following visit (NaN for last visit)
- `prev_age_gap`: age difference to previous visit (NaN for first)
- `next_age_gap`: age difference to next visit (NaN for last)
- `visit_rank`: 1-based rank within the patient (1 = first chronological visit)
- `time_since_first_visit`: age - age of first visit for that patient

All computed within train fold to avoid leakage from test patients. Implemented as a `BaseEstimator` / `TransformerMixin` that does a grouped sort + shift, merged back on index.

Model: HGBR with best feature set so far (09 + 10 + 11 new cols).

Evaluation: GroupKFold(5). Compare vs. 10.

Hub key: `11_neighbour_visits`. Submission CSV if gain > fold std.

## Risks
- For patients with only 1 visit, all lag/lead features are NaN — HGBR handles this but the features carry no information for those patients.
- Sorting by age within each fold's training set is safe (age is in X); the test patients' neighbour features are computed from X_test rows only.

## Status
- State: planned
- Approved by user on: —
- Headline result: —
- Implication for next iteration: —
