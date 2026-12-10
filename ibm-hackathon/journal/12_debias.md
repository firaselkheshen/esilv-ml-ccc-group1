# 12_debias — Drug-effect and per-rater offset debiasing

## Question / hypothesis
Explicitly modelling the drug effect (`off - on` when both exist, as a proxy for levodopa response; pharmacokinetic features from `time_since_intake_on/off` and `ledd`) and a per-rater bias correction (mean residual per `rater_id`, fitted inside each training fold) will remove systematic biases from the target, lowering RMSE.

## Motivation
The challenge description states the target was constructed by removing drug-timing bias and rater subjectivity. The model should reconstruct that removal:
1. **Drug effect**: when both `on` and `off` are measured at the same visit, `off - on` estimates the levodopa response amplitude. Combined with `time_since_intake_on/off` and `ledd`, this is a proxy for blood concentration at measurement time.
2. **Rater bias**: each `rater_id` may systematically score higher or lower. A per-rater mean of `(off - target)` on the training fold — fitted only on training data — is the bias correction. At test time, unseen raters get offset 0.

Both are computed inside each CV fold to avoid leakage.

## Method
New features (from X only, except rater offset which uses target inside fold):
- `off_minus_on`: `off - on` when both present, else NaN
- `pk_on_score`: proxy for levodopa concentration at on-assessment time: `ledd * exp(-k * time_since_intake_on)` with k=0.5 (fixed heuristic; not tuned)
- `pk_off_score`: same for `time_since_intake_off`
- `pk_diff`: `pk_on_score - pk_off_score` when both present

Per-rater offset (target-using, fit-inside-fold only):
- Implemented as a `BaseEstimator` / `TransformerMixin`: `fit` computes `mean(off - y)` per `rater_id` on training rows; `transform` merges it back; unseen raters → 0.
- Feature added: `rater_offset`

Model: HGBR on best feature set so far + these new cols.

Evaluation: GroupKFold(5). Compare vs. best prior.

Hub key: `12_debias`. Submission CSV if gain > fold std.

## Risks
- `off - on` is NaN for ~42 % of visits where `off` is missing — the feature is sparse.
- The PK proxy uses a fixed decay constant k=0.5; actual levodopa PK varies by formulation and patient. This is a coarse approximation.
- Per-rater offset estimated from a training fold with few visits per rater will be noisy; raters seen rarely may overfit.

## Status
- State: planned
- Approved by user on: —
- Headline result: —
- Implication for next iteration: —
