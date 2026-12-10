# 04_grouped_cv

## Question / hypothesis

Do dummy and Ridge(alpha=1.0) produce the same or different RMSE estimates
under patient-grouped 5-fold cross-validation compared with the random 20 %
row holdout from 02_ridge, and what is the honest grouped-CV gain of Ridge
over dummy?

## Motivation

- **Sourcing strategy:** lab-guide (docs/DAY2.md § 3 — direct next step)
- **Source(s):**
  - Day 2 guide step 3: "GroupKFold is a dress rehearsal of the Kaggle split:
    a whole patient goes to train or to the held-out fold, never both. […]
    The same person has many visits. A random row split is leakage."
- **Why this matters:** The 02_ridge holdout (random_state=42) may place the
  same patient's visits on both sides of the split, letting Ridge partially
  memorise individual patients. The Kaggle test set holds out entire patients.
  GroupKFold replicates that structure, giving an estimate closer to the true
  generalisation error. The two scores (random holdout vs. grouped CV) must be
  compared without assuming in advance which will be higher.

## Method

- **Files touched:** `experiments/04_grouped_cv.py` only. All prior
  experiments are untouched.
- **Models:** `DummyRegressor(strategy="mean")` and
  `make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0))` —
  identical to 02_ridge.
- **Feature set:** same eight numeric columns as 02_ridge.
- **Cross-validation:**
  - `GroupKFold(n_splits=5)` on `patient_id` (5 576 patients, ≈ 8
    visits/patient on average).
  - Splits precomputed as
    `list(GroupKFold(5).split(X, y, groups=visits["patient_id"]))` and
    passed as `splitter=cv_splits` so both models share identical folds.
  - For each fold, the guide's requirement is verified explicitly: no
    patient_id present in both the train and validation index sets.
  - `SimpleImputer` is fitted inside each fold's training data only
    (it is the first step of `make_pipeline`; sklearn's pipeline contract
    guarantees this).
- **Evaluation:** `skore.evaluate({"dummy": dummy, "ridge": ridge}, X, y,
  splitter=cv_splits)` — single `ComparisonReport` so both models use
  exactly the same folds.
- **No submission CSV generated.** No Skore Hub report published.

## Risks / things that could invalidate the result

- **Imputation leakage within a fold:** impossible here because
  `SimpleImputer` is a pipeline step — sklearn only calls `fit_transform` on
  the training portion and `transform` on the validation portion. Verified by
  construction.
- **GroupKFold fold balance:** with 5 576 patients split into 5 folds, each
  validation fold holds ≈ 1 115 patients and a proportional number of visits.
  Imbalance between folds is possible if patient visit counts vary widely; fold
  RMSE spread will show this.
- **Comparison with 02_ridge scores:** the two protocols (random row holdout
  vs. grouped CV) are not directly comparable — they evaluate on different
  subsets under different splitting rules. A change in RMSE does not imply
  a model improvement or degradation; it measures a different quantity.
- **Remaining leakage sources:** beyond patient-row leakage, other sources
  (temporal ordering, rater effects) are not addressed in this experiment
  and are out of scope here.

## Status

- **State:** done
- **Approved by user on:** 2026-10-14
- **Headline result:** GroupKFold(5) on patient_id, 5 576 patients, 44 590
  visits. All 5 folds verified clean (zero patient overlap). Dummy: mean RMSE
  **16.4992 ± 0.3067** across folds. Ridge(alpha=1.0): mean RMSE **10.5965 ±
  0.2388** across folds. Gain: **+35.78 %**. Ridge beats dummy on all 5 folds
  individually. No submission CSV; no Skore Hub report published.
- **Implication for next iteration:** Under grouped CV the RMSE estimates move
  only slightly vs. the random row holdout (dummy: −0.0729, Ridge: −0.0692),
  and the gain is essentially unchanged (35.78 % vs. 35.64 %). The scores
  remain close and Ridge keeps its advantage across all five grouped folds.
  This comparison does not isolate the effect of patient overlap in the earlier
  holdout — comparing a single holdout score to a CV mean does not allow that
  distinction. The next question (step 4) is whether a non-linear model that
  keeps missing values natively (HGBR) can improve further under the same
  grouped CV.
