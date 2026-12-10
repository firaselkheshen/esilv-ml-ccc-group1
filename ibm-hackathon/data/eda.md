# EDA: Parkinson's Disease True-OFF Motor Score

> Source script: [`data/eda.py`](eda.py) — read-only against raw data.
> Interactive reports: [`data/eda_visits.html`](eda_visits.html) · [`data/eda_test.html`](eda_test.html)

---

## Dataset at a glance

| | Train | Test |
|---|---|---|
| Rows (visits) | 44 590 | 11 013 |
| Columns | 14 (13 features + `target`) | 13 (features only) |
| Distinct patients | 5 576 | 1 395 |
| Visits / patient (mean) | 8.0 | 7.9 |
| Visits / patient (max) | 12 | 12 |

Train and test patients **do not overlap** (patient-level holdout).  
Merging `X_train` + `y_train` on `Index` gives the full training table.

---

## Per-column findings

| Column | dtype | Null % (train) | n unique | Notes |
|---|---|---|---|---|
| `Index` | Int64 | 0 % | 44 590 | Unique row id — **do not use as feature** |
| `patient_id` | String | 0 % | 5 576 | Repeats across visits — **group key** |
| `cohort` | String | 0 % | 2 | Binary cohort label |
| `sexM` | Int64 | 0 % | 2 | Binary (0/1) |
| `gene` | String | **32.4 %** | 4 | ~1 in 3 visits missing |
| `age_at_diagnosis` | Float64 | 5.2 % | 563 | Small missingness |
| `age` | Float64 | 0 % | 1 082 | Age at visit |
| `ledd` | Float64 | **36.6 %** | 1 320 | Levodopa equivalent daily dose — often missing |
| `time_since_intake_on` | Float64 | **46.4 %** | 64 | Hours since ON intake — high missingness |
| `time_since_intake_off` | Float64 | **78.8 %** | 178 | Hours since OFF intake — very high missingness |
| `rater_id` | String | 0 % | 50 | Clinician id — 50 distinct raters, possible bias source |
| `on` | Float64 | **29.6 %** | 83 | Measured ON motor score |
| `off` | Float64 | **42.4 %** | 101 | Measured OFF motor score |
| `target` | Float64 | 0 % | 867 | **True OFF** score — prediction target |

**Three most-missing columns**: `time_since_intake_off` (79 %), `time_since_intake_on` (46 %), `off` (42 %).
**OFF score missingness**: 42 % of visits have no measured OFF score.
**ON score missingness**: 30 % of visits have no measured ON score.
**No visit has both `on` AND `off` missing** (verified: 0 / 44 590 rows) — every visit records at least one motor score.

---

## Target distribution

`target` = debiased true OFF MDS-UPDRS motor score (continuous, 0–132 theoretical range).

| Statistic | Value |
|---|---|
| Min | 0.0 |
| Q1 (25 %) | 25.6 |
| Median | 37.3 |
| Mean | 37.5 |
| Q3 (75 %) | 49.3 |
| Max | 109.5 |
| Std dev | **16.5** |
| IQR | 23.7 |
| Null count | 0 |

The distribution is **roughly bell-shaped and slightly right-skewed** (mean ≈ median, but a long tail toward 110). Most visits concentrate between 20 and 65. The full 0–132 theoretical range is not reached.

**Implication**: RMSE is a natural metric (continuous target, symmetric errors expected). A dummy-mean baseline will have RMSE ≈ std dev ≈ **16.5** — that is the floor to beat.

---

## Structure signals

- **No datetime columns detected** — visits are not timestamped explicitly. There is no obvious ordering column beyond the visit sequence within a patient.
- **`patient_id`** is the clear group column (5 576 unique values, unique-ratio 0.125). Visits within a patient share demographics and disease trajectory — they are **not independent rows**.
- **`Index`** is a unique row id (ratio = 1.0) — must be excluded from features.
- **`rater_id`** has 50 distinct values across all visits — a potential confounder (scorer subjectivity is one of the biases the `target` was estimated to remove).

**Implication**: The Kaggle holdout is by patient. A row-level random split (`train_test_split`) would leak patient data across train/val and overstate performance. Day 2 should use **`GroupKFold`** with `groups = patient_id` for honest cross-validation.

---

## Associations with target

(Pearson correlation / Cramér V from `skrub.column_associations`)

| Feature | Pearson r | Cramér V |
|---|---|---|
| `off` (measured OFF score) | **0.871** | 0.406 |
| `on` (measured ON score) | **0.669** | 0.368 |
| `age` | 0.310 | 0.114 |
| `ledd` | 0.298 | 0.236 |
| `time_since_intake_off` | 0.008 | 0.092 |
| `time_since_intake_on` | 0.000 | 0.177 |
| `cohort` | n/a | 0.090 |
| `gene` | n/a | 0.052 |
| `age_at_diagnosis` | 0.133 | 0.051 |

**Key finding**: `off` (r = 0.871) and `on` (r = 0.669) are both very strongly correlated with `target`. They are **not leakage** — the true OFF target was generated to de-bias exactly these observed scores. Including them is the right thing to do. The Pearson correlation between `on` and `off` is also 0.872, suggesting both measure the same underlying disease severity.

**`age_at_diagnosis` ↔ `age`**: Pearson r = 0.94 — near-perfect collinearity. These encode the same information (age at diagnosis is roughly constant per patient; `age` adds a visit-level increment). Consider using `age - age_at_diagnosis` as a derived `time_since_diagnosis` feature.

**`time_since_intake_on`** has Pearson r ≈ 0 with target but Cramér V = 0.177 — it has a non-linear/categorical relationship, consistent with the pharmacokinetic model (timing effects are threshold-like, not linear).

---

## Modelling implications

| Finding | Implication |
|---|---|
| `patient_id` groups, no overlap in test | Use **GroupKFold** (groups = patient_id) from Day 2 onward; Day 1 random holdout underestimates generalisation error |
| `off` and `on` are strong predictors, not leakage | Include them as features; handle their ~30–42 % missingness explicitly (imputation or a model that handles NaN natively) |
| Missingness is heavy and structured (`time_since_intake_off` 79 %) | Missingness is informative (OFF exam not done = different clinical state). Use a model that handles NaN or add missing indicators |
| `age_at_diagnosis` ↔ `age` collinearity | Drop one or derive `time_since_diagnosis = age - age_at_diagnosis` |
| `Index` and `patient_id` are identifiers | Exclude from features |
| `rater_id` has 50 values | Could encode rater bias; low association with target (Cramér V 0.019) — low priority |
| No explicit visit timestamp | Cannot use TimeSeriesSplit; GroupKFold is the right splitter |
| Target std dev ≈ 16.5 | Dummy-mean RMSE floor = **16.48** (measured, 2025-10-07); any real model must beat this |

---

## Open questions

1. **Visit ordering within a patient**: is there an implicit ordering column (e.g. visit index or disease duration) that would enable temporal modelling within a patient? `age` might serve as a proxy.
2. **OFF exam timing**: `time_since_intake_off` is 79 % missing — is it missing only when the OFF exam was not done, or also when the timing was not recorded?
3. **Cohort meaning**: only 2 cohorts; do they differ systematically in missingness patterns or target distribution?
