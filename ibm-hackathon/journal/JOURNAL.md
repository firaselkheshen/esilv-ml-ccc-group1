# JOURNAL — Bobathon-ESILV

## Status

- **Workspace decisions**
  - Tabular library: pandas — 2025-10-07
  - student prior: comfortable - recorded: 2026-10-14
- **Active experiment**: 09_feature_engineering (in progress)

---

## Data understanding (EDA)

- **Status:** done - 2025-10-07
- **Summary:** 44 590 training visits across 5 576 patients (8 visits/patient avg); heaviest missingness: `time_since_intake_off` (79 %), `time_since_intake_on` (46 %), `off` (42 %), `ledd` (37 %); no visit has both `on` and `off` missing (verified: 0/44 590); target is roughly bell-shaped (mean 37.5, std 16.5); `off` (r=0.87) and `on` (r=0.67) are strongest predictors; patient_id is the group key — grouped CV required from Day 2.
- **Report:** [data/eda.md](../data/eda.md)

---

## Experiments

### 01_dummy — Dummy mean baseline

- **Status:** done - 2025-10-07
- **Goal:** Establish the RMSE floor (dummy always predicts the global mean of `target`). Any real model must beat this.
- **Method:** `sklearn.dummy.DummyRegressor(strategy="mean")` evaluated with `skore.evaluate(dummy, X, y)` — default `splitter=0.2` (random 20 % row holdout, no grouping). Day 1 only; `GroupKFold(patient_id)` introduced from Day 2.
- **Feature set:** `sexM`, `age_at_diagnosis`, `age`, `ledd`, `time_since_intake_on`, `time_since_intake_off`, `on`, `off` (as listed in DAY1.md — passed to skore but ignored by the dummy).
- **RMSE measured:** **16.4779** (skore.evaluate, 2025-10-07) — distinct from theoretical estimate σ ≈ 16.50 (full-data std dev); the small gap is due to the 80/20 random split.
- **R²:** ≈ 0 (−2.3 × 10⁻⁶) — confirms the dummy has no predictive power.
- **Floor:** Any subsequent model must achieve RMSE **< 16.4779** to improve on this baseline.
- **Script:** `experiments/01_dummy.py`
- **Awaiting publication approval** — `project.put` commented out, pending team sign-off.

### 02_ridge — Ridge linear model

- **Status:** done - 2026-10-14
- **Goal:** First real model; verify that the numeric clinical features carry a linear signal that beats the dummy.
- **Method:** `make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0))` evaluated jointly with dummy via `skore.evaluate({"dummy": dummy, "ridge": ridge}, X, y, splitter=split)` — single 80/20 holdout, `random_state=42`, both models on identical rows. This split differs from the Day 1 protocol (skore internal default); scores are not directly comparable across days. No Skore Hub report published; no submission CSV generated.
- **Feature set:** same eight numeric columns as 01_dummy.
- **RMSE — Dummy (this split):** **16.5721** (Day 1 reference: 16.4779; delta 0.0942 due to different random_state; within-experiment comparison valid).
- **RMSE — Ridge:** **10.6657** — apparent gain **−35.64 %** vs. dummy. Gain is likely optimistic: row leakage (same patient on both sides) inflates Ridge's advantage. Must be confirmed by GroupKFold (step 3).
- **Coefficients (raw, unscaled — not directly rankable by importance):** `time_since_intake_on` +1.72, `age` +1.08, `age_at_diagnosis` −0.97, `off` +0.59, `on` +0.48. Magnitudes reflect feature units and Ridge's unequal regularisation of wide-range vs. narrow-range features, not effect sizes.
- **Script:** `experiments/02_ridge.py`
- **Design note:** [journal/02_ridge.md](02_ridge.md)

### 03_ridge_alpha — Ridge alpha sweep

- **Status:** done - 2026-10-14
- **Goal:** Determine whether varying alpha (0.01–100.0) yields a meaningfully lower RMSE than the alpha=1.0 baseline from 02_ridge.
- **Method:** Five pipelines (`SimpleImputer(median)` + `Ridge(alpha=a)`) evaluated jointly via `skore.evaluate(models_dict, X, y, splitter=split)` — same explicit 80/20 holdout, `random_state=42`, 8 918 rows as 02_ridge. No Skore Hub report published; no submission CSV generated.
- **Feature set:** same eight numeric columns as 02_ridge.
- **RMSE by alpha (same holdout as 02_ridge, ref alpha=1.0 = 10.6657):**

| alpha | RMSE | delta vs alpha=1.0 | assessment |
|------:|-----:|-------------------:|-----------|
| 0.01 | 10.6657 | 0.0000 | negligible |
| 0.1 | 10.6657 | 0.0000 | negligible |
| 1.0 | 10.6657 | 0.0000 | negligible |
| 10.0 | 10.6657 | 0.0000 | negligible |
| 100.0 | 10.6656 | −0.0001 | negligible |

- **Conclusion:** RMSE varies negligibly across all five alphas on this holdout (max delta 0.000084, between alpha=100.0 and alpha=1.0). No alpha yields a notably different score in the range tested; further alpha tuning is not worth pursuing here.
- **Script:** `experiments/03_ridge_alpha.py`
- **Design note:** [journal/03_ridge_alpha.md](03_ridge_alpha.md)

### 04_grouped_cv — Patient-grouped 5-fold cross-validation

- **Status:** done - 2026-10-14
- **Goal:** Evaluate dummy and Ridge(alpha=1.0) under GroupKFold(5) on patient_id — no patient's visits can appear in both train and validation of any fold.
- **Method:** `GroupKFold(n_splits=5).split(X, y, groups=visits["patient_id"])` precomputed; same fold list passed to `skore.evaluate({"dummy": dummy, "ridge": ridge}, X, y, splitter=cv_splits)`. `SimpleImputer` fitted on each fold's training data only (pipeline guarantee). Patient-overlap verified explicitly: all 5 folds clean. No Skore Hub report; no submission CSV.
- **Feature set:** same eight numeric columns as 02_ridge.
- **Fold sizes:** ~35 670 train visits / ~8 918 val visits per fold; ~4 461 train patients / ~1 115 val patients.
- **RMSE per fold:**

| Fold | Dummy | Ridge | Delta |
|-----:|------:|------:|------:|
| 0 | 16.5852 | 10.6629 | −5.9223 |
| 1 | 16.8800 | 11.0184 | −5.8616 |
| 2 | 15.9478 | 10.4460 | −5.5018 |
| 3 | 16.4698 | 10.3204 | −6.1493 |
| 4 | 16.6132 | 10.5349 | −6.0783 |
| **mean** | **16.4992** | **10.5965** | **−5.9027** |
| std | 0.3067 | 0.2388 | |

- **Gain (grouped CV):** **+35.78 %** — Ridge beats dummy on all 5 folds.
- **Comparison with 02_ridge (random row holdout):** Dummy Δ = −0.0729, Ridge Δ = −0.0692. Scores remain close and Ridge keeps its advantage across all five grouped folds. This comparison does not isolate the effect of patient overlap in the earlier holdout — comparing a single holdout score to a CV mean does not allow that distinction.
- **Script:** `experiments/04_grouped_cv.py`
- **Design note:** [journal/04_grouped_cv.md](04_grouped_cv.md)

### 05_hgbr — HistGradientBoostingRegressor (native NaN handling)

- **Status:** done - 2026-10-14
- **Goal:** Test whether `HistGradientBoostingRegressor(random_state=0)` with native NaN handling beats Ridge with median imputation under the same grouped CV.
- **Method:** No imputation step for HGBR; NaNs passed as-is. Evaluated alongside dummy and Ridge via `skore.evaluate({"dummy":…, "ridge":…, "hgbr":…}, X, y, splitter=cv_splits)`. Same `GroupKFold(5)` folds as 04_grouped_cv, rebuilt with identical logic. All 5 folds verified clean (zero patient overlap). Permutation importance computed on validation data. No Skore Hub report; no submission CSV.
- **Feature set:** same eight numeric columns as prior experiments.
- **RMSE per fold (GroupKFold-5):**

| Fold | Dummy | Ridge | HGBR | HGBR−Ridge |
|-----:|------:|------:|-----:|-----------:|
| 0 | 16.5852 | 10.6629 | 7.8308 | −2.8321 |
| 1 | 16.8800 | 11.0184 | 7.9314 | −3.0870 |
| 2 | 15.9478 | 10.4460 | 7.5813 | −2.8646 |
| 3 | 16.4698 | 10.3204 | 7.5980 | −2.7224 |
| 4 | 16.6132 | 10.5349 | 7.8184 | −2.7165 |
| **mean** | **16.4992** | **10.5965** | **7.7520** | **−2.8445** |
| std | 0.3067 | 0.2388 | 0.1383 | |

- **Gain HGBR vs Ridge:** **+26.84 %** — HGBR beats Ridge on all 5 folds.
- **Gain HGBR vs Dummy:** **+53.02 %**.
- **Timings (mean ± std, second run):** HGBR fit 0.48 s ± 0.04 s, predict 0.024 s ± 0.003 s; Ridge fit 0.059 s ± 0.010 s, predict 0.004 s ± 0.002 s. HGBR is ≈8× slower to fit, ≈6× slower to predict; timings vary across runs.
- **Permutation importance (neg_root_mean_squared_error, validation data, larger = more important):**
  - HGBR top features: `off` (7.48) > `on` (5.22) > `age` (2.26) > `age_at_diagnosis` (1.90) > `time_since_intake_on` (0.30). Bottom: `ledd`, `sexM`, `time_since_intake_off` near zero.
  - Ridge top features: `age` (10.00) > `age_at_diagnosis` (7.33) > `off` (4.53) > `on` (1.71) > `time_since_intake_on` (0.21). Bottom: similar.
  - The two models use different features most: HGBR relies primarily on `off` and `on`; Ridge (by permutation, not raw coefficient) on `age` and `age_at_diagnosis`. This difference likely reflects how each model handles the 42 %/30 % missingness in `off`/`on`.
- **Key finding:** HGBR with native NaN handling outperforms Ridge with median imputation on all five folds. This experiment changes both the model family (non-linear vs. linear) and the NaN handling simultaneously; the individual contributions cannot be separated from this comparison. The RMSE values are less dispersed across the five folds for HGBR (std 0.138) than for Ridge (std 0.239).
- **Script:** `experiments/05_hgbr.py`
- **Design note:** [journal/05_hgbr.md](05_hgbr.md)

### 06_tabular_pipeline — skrub tabular_pipeline (mixed numeric + categorical)

- **Status:** done - 2026-10-14
- **Goal:** Test whether adding `cohort`, `gene`, `rater_id` via `tabular_pipeline("regressor")` reduces RMSE beyond numeric-only HGBR (05_hgbr, mean 7.7520).
- **Method:** `tabular_pipeline("regressor").set_params(tablevectorizer__high_cardinality__random_state=0, histgradientboostingregressor__random_state=0)` (skrub 0.11.0). Both StringEncoder and HGBR random states fixed; pipeline is reproducible. Feature matrix: 11 columns — 8 numeric (same as 05_hgbr) + `cohort`, `gene`, `rater_id`. Identifiers `Index`, `patient_id` excluded. Evaluated alongside numeric HGBR wrapper (MRO corrected: `RegressorMixin, BaseEstimator`) via single `skore.evaluate` call on same `GroupKFold(5)` folds. All encoding learned on each fold's training data. No Skore Hub report; no submission CSV.
- **Encoder assignments (TableVectorizer, cardinality_threshold=40):**
  - 8 numeric → `PassThrough` (NaNs preserved)
  - `cohort` (2 unique) → `ToCategorical` (HGBR native categorical)
  - `gene` (4 unique, 32.4 % missing) → `ToCategorical` (HGBR native categorical, NaN preserved)
  - `rater_id` (50 unique, above threshold) → `StringEncoder(random_state=0)` → 30 output columns
  - Total: 11 inputs → 40 columns to HGBR
- **RMSE per fold (GroupKFold-5, random_state=0 for both models):**

| Fold | HGBR numeric | Tabular pipeline | Delta (paired) |
|-----:|-------------:|-----------------:|---------------:|
| 0 | 7.8308 | 7.5689 | −0.2619 |
| 1 | 7.9314 | 7.6610 | −0.2704 |
| 2 | 7.5813 | 7.3760 | −0.2054 |
| 3 | 7.5980 | 7.4369 | −0.1612 |
| 4 | 7.8184 | 7.6188 | −0.1996 |
| **mean** | **7.7520** | **7.5323** | **−0.2197** |
| std | 0.1383 | 0.1086 | |

- **Gain tabular vs. numeric HGBR:** **+2.83 %** — tabular pipeline beats numeric HGBR on all 5 folds. Paired deltas range from −0.161 to −0.270, std of deltas ≈ 0.041 (ddof=0). The improvement is consistent in direction across all five folds.
- **Timings (mean across folds):** Tabular fit 2.2 s ± 0.13 s, predict 0.23 s ± 0.04 s; numeric HGBR fit 0.54 s ± 0.12 s, predict 0.03 s ± 0.009 s. Tabular ≈4× slower to fit, ≈8× slower to predict. The overhead likely comes from the encoding step, though this has not been measured individually.
- **Limit:** Two simultaneous changes vs. 05_hgbr — feature set (+3 columns) and encoder type. HGBR `random_state=0` is aligned. Gain cannot be attributed to any single factor.
- **Script:** `experiments/06_tabular_pipeline.py`
- **Design note:** [journal/06_tabular_pipeline.md](06_tabular_pipeline.md)

### 07_dataops — skrub DataOps (GroupKFold baked into the graph)

- **Status:** done - 2026-10-14 (scores corrected after encoding-alignment fix)
- **Goal:** Express the same TableVectorizer + HGBR model as a DataOp graph; verify that baking GroupKFold into the graph produces the same folds as 06_tabular_pipeline and that no identifiers appear in the feature matrix.
- **Method:** `skrub.var("visits", visits)` → drop `["Index", "patient_id", "target"]` → `mark_as_X(cv=GroupKFold(5), split_kwargs={"groups": groups})` → `TableVectorizer(low_cardinality=ToCategorical(), high_cardinality=StringEncoder(random_state=0))` → `HistGradientBoostingRegressor(random_state=0)`. Evaluated via `skore.evaluate(pred, data={"visits": visits})` — no explicit `splitter=`. Three blocking asserts confirm no identifiers in feature matrix; fold count and order-sensitive index equality also asserted. No Skore Hub report; no submission CSV.
- **Encoding note:** The original run used bare `TableVectorizer().set_params(high_cardinality=…)`, which left `low_cardinality` at `OneHotEncoder` — different from `tabular_pipeline`'s `ToCategorical()`. The previous scores and deltas reflected that encoding mismatch, not run-to-run variability. The table below is from the corrected run with `ToCategorical()` aligned.
- **Leakage fix:** Guide example drops only `"target"`, leaving `Index` and `patient_id` in `X`. This experiment drops all three; fix verified programmatically via blocking assert.
- **RMSE per fold (GroupKFold-5, corrected run):**

| Fold | 06_tabular | 07_dataops | Delta (paired) |
|-----:|-----------:|-----------:|---------------:|
| 0 | 7.5689 | 7.5680 | −0.0008 |
| 1 | 7.6610 | 7.6523 | −0.0087 |
| 2 | 7.3760 | 7.3610 | −0.0149 |
| 3 | 7.4369 | 7.4060 | −0.0308 |
| 4 | 7.6188 | 7.6144 | −0.0045 |
| **mean** | **7.5323** | **7.5203** | **−0.0120** |
| std | 0.1086 | 0.1157 | |

- **Observed mean paired delta −0.0120 vs. the historical 06 reference; cause not determined, exact equivalence not demonstrated.** All five fold deltas are negative and the std of deltas is 0.0105. No further attribution is made here.
- **Timings (this run):** DataOps fit 1.12 s ± 0.04 s, predict 0.15 s ± 0.009 s. These are the timings recorded in this execution; no comparison to 06_tabular_pipeline timings is made.
- **Script:** `experiments/07_dataops.py`
- **Design note:** [journal/07_dataops.md](07_dataops.md)

### 08_final_submission — Step 7: final fit + submission CSV

- **Status:** awaiting review - 2026-10-14
- **Goal:** Fit the corrected 07_dataops model on all 44 590 training visits; generate a valid local submission CSV for X_test; prepare the skore CV report for Hub publication (gated).
- **Method:** `pred.skb.make_learner()` freezes the corrected DataOp graph (same as 07_dataops). `learner.fit({"visits": visits})` trains on all data. `learner.predict({"visits": X_test_raw})` runs the same drop/encode path on X_test (no `target` column). `errors="ignore"` in `data.drop(columns=DROPPED_COLS, errors="ignore")` prevents `KeyError` when `target` is absent at predict time. CV re-run via `skore.evaluate(pred, data={"visits": visits})` produces the `CrossValidationReport` for Hub; `project.put` accepts `EstimatorReport | CrossValidationReport` — DataOps evaluate always returns the latter. No Hub put; no Kaggle submission.
- **CV RMSE (this run):** 7.5203 +/- 0.1157, GroupKFold(5) by patient_id. Per-fold values identical to 07_dataops corrected run (delta < 1e-4 on all folds).
- **CSV checks (all passed):**
  - Columns `Index, target`, correct order
  - 11,013 rows == X_test == sample_submission
  - No duplicate or missing Index values
  - All 11,013 predictions finite
  - Index set and row order match sample_submission exactly
  - Predictions within +/-5 std of training mean: min=3.72, max=79.11, mean=36.78, std=14.61
- **CSV path:** `submissions/07_dataops.csv`
- **Proposed Hub key:** `"07_dataops"` (CrossValidationReport — verified accepted by `project.put`)
- **Gated:** Hub put, Kaggle upload, commit, and push withheld pending review.
- **Script:** `experiments/08_final_submission.py`
- **Design note:** [journal/08_final_submission.md](08_final_submission.md)
