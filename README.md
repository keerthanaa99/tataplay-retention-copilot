# Tata Play Subscriber Retention & Support Copilot

## Overview

An end-to-end data, machine learning, segmentation, and LLM support copilot built on synthetic Tata Play DTH subscriber, recharge, support ticket, and policy data (all monetary values in INR). The repository connects four parts:

- **Part A**: Audits and cleans raw subscriber, recharge, and plan exports into `data/clean/` and SQLite (`data/tataplay.db`), plus analytical SQL queries in `sql/queries.sql`.
- **Part B**: Leak-free churn prediction pipeline, cross-validation model selection, and cost-sensitive threshold optimization.
- **Part C**: Subscriber segmentation, next-cycle spend forecasting, and ranked revenue-at-risk prioritization.
- **Part D**: Offline LLM ticket classifier, Pydantic-validated structured extractor, grounded ChromaDB RAG policy assistant, and retention-brief generator.

> **Environment note**: Reference checks were verified on `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, and `joblib==1.6.0` (SQLite `3.45.3`).

## Reproduce

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Generate the synthetic raw dataset and policy files:
   ```bash
   python generate_data.py
   ```
3. Run Part A (audit, clean, store in SQLite, execute SQL queries):
   ```bash
   python src/part_a.py
   ```
4. Run Part B (feature build, split, leakage check, CV tuning, threshold optimization, test scoring):
   ```bash
   python src/part_b.py
   ```
5. Run Part C (K-means segmentation, spend regression, collinearity/stability, revenue at risk):
   ```bash
   python src/part_c.py
   ```
6. Run Part D Tasks 1–3 (LLM client demos, prompt classification, Pydantic ticket extraction):
   ```bash
   python src/part_d.py
   ```
7. Run Part D Task 4 (policy chunking, ChromaDB retrieval evaluation, grounded RAG, chunk-size comparison):
   ```bash
   python policy_rag.py
   ```
8. Run Part D Task 5 (Retention Copilot briefs combining SQLite, churn model, segments, and policy RAG):
   ```bash
   python copilot.py
   ```

## Part A

### Raw Data Audit

- **`data/raw/subscribers.csv`**: **2,415 rows x 17 columns**; **15** exact duplicate rows; **2,400** distinct `subscriber_id`; **99** blank `age`; **6** `age` values outside 10–100; **116** blank `payment_mode`; **22** distinct raw `city` spellings; **6** distinct raw `auto_renew` spellings; **516** blank `next_cycle_recharge_inr`.

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

- **`data/raw/recharges.csv`**: **13,055 rows x 6 columns**; **60** exact duplicate rows; **12,995** distinct `recharge_id`; **366** `amount_inr` values that are not plain numbers; **6** distinct raw `status` spellings; **10** orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

### Cleaning Rules & Counts

> **No missing-value imputation was performed in Part A.** Imputing `age` or `payment_mode` before the train/test split in Part B would leak test-set statistics (such as medians or modes) into training features; imputation belongs strictly inside the Part B scikit-learn pipeline after splitting.

**Subscribers (`data/clean/subscribers.csv`, 2,400 rows):**
1. Removed exact duplicate rows: **15 rows removed** (2,415 → 2,400).
2. Standardised `city` (trimmed whitespace, lowercased, mapped `bangalore→Bengaluru`, `bombay→Mumbai`, `madras→Chennai`, `calcutta→Kolkata`, `new delhi→Delhi`, `hyd→Hyderabad`): **892 values changed**.
   - City counts: Mumbai **524**, Delhi **436**, Chennai **391**, Bengaluru **386**, Hyderabad **262**, Pune **245**, Kolkata **156**.
3. Standardised `auto_renew` (`y`/`yes→Yes`, `n`/`no→No`): **695 values changed**.
   - Counts: No **1,355**, Yes **1,045**.
4. Converted impossible `age` values outside `[10, 100]` to missing (`NaN`): **6 values changed**.
   - Remaining missing values: **104** missing `age`, **114** missing `payment_mode`.
   - Target distribution: **514** churned subscribers (**21.42%**).

**Recharges (`data/clean/recharges.csv`, 12,985 rows) & Plans (`data/clean/plans.csv`, 6 rows copied unchanged):**
1. Removed exact duplicate rows: **60 rows removed** (13,055 → 12,995).
2. Removed rows whose `subscriber_id` is absent from cleaned `subscribers.csv`: **10 rows removed** (12,995 → 12,985).
3. Lowercased `status`: **5,099 values changed**.
   - Status counts: `success` **11,442**, `failed` **1,422**, `pending` **121**.
4. Converted `amount_inr` to integer numbers and rebuilt unparseable text values (e.g., `INR 498`) from each subscriber's `monthly_recharge_inr`: **364 amounts rebuilt**.
5. Parsed `recharge_date` as ISO date (`YYYY-MM-DD`): **12,985 rows parsed**.
   - Total successful recharge amount: **INR 6,457,573**.

### SQLite Database & Query Results (`data/tataplay.db`, `sql/queries.sql`)

**Q1 — Revenue by plan (successful recharges):**

| `plan_name` | `SUM(amount_inr)` | `AVG(amount_inr)` | `COUNT(DISTINCT subscriber_id)` |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` confirmation on `Premium`: `sum = 1,471,199`, `avg = 860.35`, `distinct_subscribers = 339`.

**Q2 — Subscribers who never successfully recharged:**
- **76** subscribers found, of whom **68** have `tenure_months = 0`.
- An `INNER JOIN` only keeps rows where a matching `status = 'success'` recharge exists in `recharges`, so any subscriber with zero successful recharges has no partner row and is silently dropped from the result. Using a `LEFT JOIN` with `r.status = 'success'` in the `ON` clause preserves all subscribers and exposes the non-recharging ones via `WHERE r.recharge_id IS NULL`.

**Q3 — Spend ranking within a city (`RANK`, `DENSE_RANK`, `ROW_NUMBER`):**
- Subscribers with `RANK() = 1` per city: Bengaluru **10**, Chennai **10**, Delhi **5**, Hyderabad **5**, Kolkata **2**, Mumbai **6**, Pune **4** (while `ROW_NUMBER() = 1` is always **1** per city).
- Kolkata first four rows:

| `city` | `subscriber_id` | `total_spend_inr` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
| --- | --- | ---: | ---: | ---: | ---: |
| Kolkata | TP00074 | 6,876 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6,876 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6,582 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6,582 | 3 | 2 | 4 |

- For finding "the top spender per city" (including all tied co-leaders at rank 1), `RANK()` (or `DENSE_RANK()`, which agrees on rank 1) should be used because `ROW_NUMBER()` arbitrarily drops tied top spenders, whereas `DENSE_RANK()` would only differ from `RANK()` when selecting top-N *tiers* below rank 1 by compressing subsequent ranks (e.g., assigning rank 2 instead of 3 after a two-way tie).

**Q4 — Running total of successful recharges for `TP00010`:**
- **5 rows** returned; the running total ends at **INR 2,490** (`498 → 996 → 1,494 → 1,992 → 2,490`).

## Part B

### 1. Problem Framing & Class Balance

| Question | Answer |
| --- | --- |
| What decision does the prediction drive? | Which subscribers should receive a proactive retention intervention before the April 2026 billing cycle. |
| Who acts and what do they do differently? | The retention desk contacts flagged subscribers with a targeted retention offer (or auto-renew setup call) instead of taking no proactive action. |
| Exact target column | `churned` (`1` = cancelled in April 2026, `0` = stayed). |
| Target type | Binary category (`0` / `1`). |
| What a wrong prediction costs | Missing a churning subscriber (FN) costs **INR 1,200** in lost revenue; sending a retention offer to a subscriber who would have stayed (FP) costs **INR 300**. |

- **Class balance**: **514** churned out of **2,400** subscribers (**21.42%**).

### 2. Modelling Table, Three-Way Split & Leakage Proof

- **Observation-window features (as of `2026-03-31`)**: Joined `n_success_6m`, `n_failed_6m` (`0` for subscribers with no matching rows), and `recency_days` (`2026-03-31 - last_success_date`, missing for **76** subscribers).
- **Feature set (16 total)**:
  - **12 numeric**: `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`.
  - **4 categorical**: `city`, `plan_id`, `payment_mode`, `auto_renew`.
- **Stratified three-way split (`random_state=42`)**:
  - **Train**: **1,440** rows (**308** churners) — used to fit all imputers, scalers, encoders, models, and 5-fold cross-validation grids.
  - **Validation**: **480** rows (**103** churners) — used to compare candidate models, inspect overfitting, and pick the cost-optimal probability threshold.
  - **Test**: **480** rows (**103** churners) — held untouched until all model choices and thresholds were locked, then evaluated **once** at the end.
- **Leakage columns excluded**: `closure_request_logged` (logged while a subscriber is leaving, inside the label window) and `next_cycle_recharge_inr` (known only after the next cycle completes).

| Experiment (`RandomForestClassifier(n_estimators=100, random_state=42)`) | Validation Accuracy | Validation Churn F1 |
| --- | ---: | ---: |
| With leakage columns (`closure_request_logged`, `next_cycle_recharge_inr`) | 0.983 | 0.961 |
| Without leakage columns (clean 16-feature set) | 0.823 | 0.514 |

You could not ship the leaky model because neither `closure_request_logged` nor `next_cycle_recharge_inr` exists at prediction time on `2026-03-31`, so the model relies on future/outcome signals that are unavailable when the retention desk must act. In production those columns would be missing or stale, causing real-world performance to collapse far below the illusory `0.983` accuracy / `0.961` F1.

### 3. Leak-Free Preprocessing

- `ColumnTransformer` (fit on **training rows only**): numeric columns use `SimpleImputer(strategy="median")` + `StandardScaler()`; categorical columns use `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`.
- **Output columns**: **31** (`12` numeric + `19` one-hot encoded categorical columns).
- **Learned median `age` (train only)**: **38.0**.
- **Learned mean `tenure_months` (train scaler)** vs **full-data mean**: **22.65** vs **22.46**. They differ because the scaler is fit exclusively on the 1,440 training subscribers rather than all 2,400 rows, preventing validation or test distributions from leaking into feature scaling.
- **Post-transform missing check**: Confirmed in code (`np.isnan(...).any()`) that **0** missing values remain in transformed train, validation, and test matrices.

### 4. Baseline, Simple Models & Overfitting Sweep (Validation Set)

| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority-class baseline (always stays) | — | 0.785 | 0.000 | 0.000 | 0.000 |
| `LogisticRegression(max_iter=1000)` | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier(random_state=42)` | 1.000 | — | — | — | 0.459 |
| Default `RandomForestClassifier(n_estimators=100, random_state=42)` | 1.000 | — | — | — | 0.514 |

**`DecisionTreeClassifier(random_state=42)` `max_depth` sweep (1 to 10):**

| `max_depth` | Train Accuracy | Val Churn F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| **6** | **0.883** | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The widening gap between training accuracy (climbing from `0.815` at depth 1 to `0.957` at depth 10) and validation F1 (peaking at `0.545` at depth 6 before dropping to `0.440` at depth 10) shows classic overfitting beyond depth 6. Because a greedy decision tree keeps splitting to reduce training impurity, deeper branches memorize noise and idiosyncratic training examples rather than generalizable churn signals.

### 5. Cross-Validated Hyperparameter Tuning (Training Set Only)

- **CV scheme**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `scoring="f1"`.
- **Logistic Regression** (`5` parameter combinations, `25` model fits): best `C = 100`, mean CV F1 = **0.507** (std **0.035**).
- **Random Forest** (`45` parameter combinations = `3 × 5 × 3`, `225` model fits): best `n_estimators = 100`, `max_depth = 8`, `max_features = 5`, mean CV F1 = **0.439** (std **0.061**).
- **Fold consistency**: Logistic Regression is more consistent across folds (std `0.035` vs `0.061`), which matters because lower fold-to-fold variance means the model's expected performance is less sensitive to which subset of historical subscribers it happens to be trained on.

### 6. Cost-Based Threshold Selection & Single Test-Set Evaluation

- **Validation threshold search (`0.10` to `0.90`, step `0.05`)**:
  - **Random Forest**: cheapest validation threshold = **0.30** (validation cost **INR 53,100**).
  - **Logistic Regression**: cheapest validation threshold = **0.20** (validation cost **INR 56,400**).

**Test-set comparison (`480` rows, `103` churners, `377` non-churners):**

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No action (predict all stay) | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody (predict all churn) | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| Tuned Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Tuned Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Model selection (made on validation cost, not test result)**: Selected the **tuned Random Forest** pipeline at threshold **0.30** because it achieved the lowest validation cost (**INR 53,100** vs **INR 56,400** for Logistic Regression). On the test set, this choice cuts retention cost to **INR 54,900** (**44.4%** of the INR 123,600 no-action baseline, well under the 60% / INR 74,160 cap), achieves recall **0.718** (bar `>= 0.55`) and F1 **0.607** (bar `>= 0.50`), and avoids flooding 102 loyal subscribers with needless offers (only 67 FP vs 102 for Logistic Regression). While Logistic Regression offers simpler linear sign-and-magnitude explanations to the retention desk, Random Forest's ranked feature importances (`support_calls_90d`, `recency_days`, `tenure_months`) still give agents clear operational drivers while delivering higher precision (`0.525`) and better expected validation savings.

### 7. Model Interpretation, Persistence & Strict Leakage Discipline

- **Top 5 Random Forest features (`get_feature_names_out()`)**:
  1. `num__support_calls_90d` (`0.1961`): Frequent recent support calls signal unresolved frustration and are the strongest churn driver.
  2. `num__recency_days` (`0.0906`): Longer gaps since the last successful recharge indicate lapsing payment engagement.
  3. `num__tenure_months` (`0.0818`): Longer-tenured subscribers are more settled and less likely to leave.
  4. `num__n_success_6m` (`0.0786`): More successful recharges over the past 6 months reflect steady payment habit and retention.
  5. `num__hd_hours_per_week` (`0.0668`): Higher weekly HD viewing reflects deeper product engagement and stickiness.
- **Selected Logistic Regression coefficients**:
  - `num__support_calls_90d` (`+1.0747`, positive): More support calls in the last 90 days sharply increase predicted churn odds.
  - `num__tenure_months` (`-0.5112`, negative): Longer subscriber tenure lowers churn risk.
  - `num__n_failed_6m` (`+0.2111`, positive): Repeated failed recharge attempts increase churn risk.
- **Persistence & Test Scoring**:
  - Saved selected pipeline to `outputs/churn_model.joblib`, reloaded via `joblib.load`, and verified exact prediction match (`max diff = 0.0e+00`).
  - Wrote `outputs/test_scores.csv` (`480` rows, columns `subscriber_id, churn_probability, churned`).
- **Leakage guarantee & dataset usage order**: **No imputer, scaler, encoder, or threshold search ever saw any test rows.** Execution strictly followed: **(1) Train (`1,440` rows)** to fit preprocessing and run 5-fold CV hyperparameter tuning → **(2) Validation (`480` rows)** to evaluate candidate models, inspect depth overfitting, pick cost-optimal probability thresholds, and select the winning model → **(3) Test (`480` rows)** evaluated once with the frozen pipeline and threshold to produce final metrics and `outputs/test_scores.csv`.

## Part C

### 1. K-Means Clustering (`K = 2..8`)

Standardised `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` with `StandardScaler` across all `2,400` clean subscribers and fit `KMeans(n_clusters=K, n_init=10, random_state=42)`:

| `K` | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- **Chosen `K = 4`**: Inertia drops sharply from `K=2` (`3,728.2`) to `K=3` (`2,813.0`) and `K=4` (`2,193.9`), after which marginal reductions flatten (`K=5` is `1,781.1`), while `K=4` preserves competitive silhouette cohesion (`0.340`) and cleanly separates four actionable subscriber personas (`At-Risk`, `Budget Low-Usage`, `Loyal Mid-Tier`, `Premium`).
- `K=8` always has lower inertia than `K=2` because adding centroids strictly shrinks or maintains within-cluster squared distances, reaching zero only when every point has its own centroid. `K=2` achieves the highest silhouette (`0.420`) simply because splitting the data along its single coarsest high-vs-low axis maximizes inter-cluster separation, even though it lumps distinct subscriber tiers together. Consequently, neither minimum inertia (which always picks the largest `K`) nor maximum silhouette (which favors overly coarse splits) can choose `K` alone without looking at the elbow and business interpretability.

### 2. Segment Profiles, Business Naming & Hand Assignment (`K = 4`)

> **Note**: Cluster IDs (`0..3`) are arbitrary unordered labels assigned by K-means; `churned` was used only to profile finished clusters, never to fit them.

| `segment_id` | Segment Name | Size | Mean Tenure (mo) | Mean Hours / wk | Mean Monthly Recharge (INR) | Churn Rate | Recommended Action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Budget Low-Usage | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Offer low-cost regional add-on trials to boost engagement |
| 1 | Loyal Mid-Tier | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Encourage annual/auto-renew lock-in and HD pack upsell |
| 2 | **Premium** | 480 | 34.20 | 33.64 | **942.32** | 10.63% | Provide priority 24h tech support and VIP loyalty perks |
| 3 | **At-Risk** | 784 | **6.32** | 14.85 | 513.51 | **32.78%** | Proactive onboarding check-in, auto-renew setup, and retention desk priority |

- **Hand assignment of new subscriber** (`tenure_months = 4`, `hours_watched_per_week = 15`, `monthly_recharge_inr = 520`):
  - Scaled vector `z = (x - mean) / std = [-1.2063, -0.3226, -0.1429]`.
  - Euclidean distance to each centroid: Cluster 3 (`At-Risk`) = **0.1529**, Cluster 0 (`Budget Low-Usage`) = **1.7083**, Cluster 1 (`Loyal Mid-Tier`) = **2.0937**, Cluster 2 (`Premium`) = **3.1170**.
  - Nearest centroid by hand = Cluster **3 (`At-Risk`)**, which matches `kmeans.predict` (**3**) exactly.
- Wrote `outputs/segments.csv` (`2,400` rows, columns `subscriber_id, segment_id, segment_name`).

### 3. Collinearity, Spend Models (`Ridge` / `Lasso`) & Stability

**(a) Correlation matrix of viewing features:**

| Feature | `hours_watched_per_week` | `hd_hours_per_week` | `sports_hours_per_week` | `channels_watched` |
| --- | ---: | ---: | ---: | ---: |
| `hours_watched_per_week` | 1.000 | 0.979 | 0.947 | 0.938 |
| `hd_hours_per_week` | 0.979 | 1.000 | 0.927 | 0.921 |
| `sports_hours_per_week` | 0.947 | 0.927 | 1.000 | 0.891 |
| `channels_watched` | 0.938 | 0.921 | 0.891 | 1.000 |

- Pairs with `|r| > 0.9`: `hours_watched_per_week`–`hd_hours_per_week` (**0.979**), `hours_watched_per_week`–`sports_hours_per_week` (**0.947**), `hours_watched_per_week`–`channels_watched` (**0.938**), `hd_hours_per_week`–`sports_hours_per_week` (**0.927**), `hd_hours_per_week`–`channels_watched` (**0.921**). (`sports_hours_per_week`–`channels_watched` = `0.891` is below `0.9`.)

**(b) Spend models on non-churners (`churned = 0`: `1,508` train / `378` test rows):**

| Pipeline (`StandardScaler` + Model) | Best `alpha` | 5-Fold CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LinearRegression` | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Ridge` | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Lasso(max_iter=10000)` | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

**(c) Lasso feature selection:**
- Coefficients shrunk to **exact zero**: `tenure_months`, `hours_watched_per_week`, `channels_watched`.
- Because `hours_watched_per_week` and `channels_watched` are strongly collinear with `hd_hours_per_week` and `sports_hours_per_week`, their marginal signal is redundant once HD and sports hours are in the model. Under an L1 penalty, putting all weight on the fewer direct predictors minimizes the sum of absolute coefficients without losing predictive accuracy, so Lasso zeros out the redundant surrogates.

**(d) Coefficient stability across five 80% training subsamples (`hours_watched_per_week`):**
- `LinearRegression` coefficients: `[-5.731, -1.712, -4.839, -7.736, -4.733]` → population std (`ddof=0`) = **1.945** (sample std `ddof=1` = **2.175**).
- `Ridge(alpha=30)` coefficients: `[13.260, 15.554, 13.581, 13.024, 13.786]` → population std (`ddof=0`) = **0.896** (sample std `ddof=1` = **1.001**).
- **Takeaway**: When features are heavily collinear, unregularized OLS coefficients can swing wildly (and even flip sign, e.g., negative weight on `hours_watched_per_week` while `hd_hours_per_week` takes positive weight) across small data perturbations, so individual OLS weights cannot be trusted as causal feature effects; Ridge's L2 shrinkage stabilizes the coefficient variance by more than half.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)

- Scored all `480` test subscribers from `outputs/test_scores.csv` with the tuned `Ridge` (`alpha=0.01`) pipeline and ranked by `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`.
- **Top 15 subscribers**: total `revenue_at_risk_inr` = **INR 8,716.53**; **12 of 15** (`80.0%`, vs `21.4%` base rate) actually churned.
- Wrote `outputs/retention_priority.csv` (`15` rows, columns `subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned`).
- *Methodological note*: This priority table is built from the held-out test-set subscribers whose `churned` outcome is already known, so it illustrates the prioritization method rather than serving as a forward-looking live evaluation.

## Part D

### 1. Reliable LLM Client (`llm_client.py`)

- **Configuration switch**: By default `call_llm(messages, temperature=0.0, max_tokens=300)` routes requests to `mock_llm.post`. Setting `LLM_MODE=live` switches the same client to `requests.post` against `LLM_BASE_URL` (default `https://openrouter.ai/api/v1/chat/completions`), reading the secret key from `OPENROUTER_API_KEY` or `LLM_API_KEY` (stored in `.env`, never in code) and the model from `LLM_MODEL` (default `openai/gpt-4o-mini`).
- **Retry & error policy**: Retries **only** on HTTP `429` up to `3` times with exponential backoff `0.05 × 2^n` seconds (`n = 0, 1, 2`), raises immediately without retrying on `400`, `401`, and `404`, and logs a warning whenever `finish_reason == "length"`.

**Client demonstrations (`mock_llm.reset()` called before each):**
1. **(a) Auth & URL errors**: Missing `Authorization` header raises HTTP **401**; pointing to a wrong URL raises HTTP **404** (both fail immediately without retries).
2. **(b) Truncation detection**: Calling with `max_tokens=3` returns `finish_reason="length"` (`text='I am'`, `truncated_count=1`).
3. **(c) Statelessness / memory**: Asking `"What is my name?"` alone returns `"I do not know your name."`; sending `"My name is Asha."` plus an assistant turn in the same `messages` list returns `"Your name is Asha."`.
4. **(d) Rate-limit recovery**: 30 sequential calls trigger **3** HTTP `429` responses (on calls 9, 18, 27), all recovered via retries using **33** total `post` calls.

### 2. Prompt Design & Few-Shot Ticket Classification (`outputs/ticket_classification.csv`)

Built with LangChain `ChatPromptTemplate.from_messages(...) | lc_to_llm | StrOutputParser()` across the **146** readable tickets in `data/raw/tickets.csv` (excluding the 4 `...` tickets), resetting `mock_llm` before each run:

| Prompt Strategy | Valid Labels (of 146) | Correct (of 146) | Accuracy | Rate Limits Recovered |
| --- | ---: | ---: | ---: | ---: |
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 | 0 | 0.00% | 18 |
| Strong Zero-Shot (role, 4 labels, `only the label`, no new labels) | 146 | 123 | 84.25% | 18 |
| Few-Shot (strong prompt + 13 `few_shot_examples.csv` pairs) | 146 | 142 | 97.26% | 18 |

**The 4 tickets misclassified by few-shot (`outputs/ticket_classification.csv`):**

| `ticket_id` | `true_category` | `few_shot` | Ticket Text |
| --- | --- | --- | --- |
| `T0041` | `plan_change` | `billing` | `Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.` |
| `T0094` | `cancellation` | `signal` | `I want to cancel my subscription because the picture keeps freezing.` |
| `T0110` | `signal` | `cancellation` | `Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.` |
| `T0136` | `signal` | `cancellation` | `Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.` |

- **Common pattern & fix**: All four misclassified tickets mention **two intents** (either a negated intent like `"I do not want to cancel"` or a background status like `"last recharge went through fine"` alongside the primary request). Adding a couple of negated/dual-intent few-shot examples plus an explicit primary-intent disambiguation rule (prioritising what action the subscriber is asking for now, and ignoring negated phrases) would resolve these boundary cases without changing the four-label taxonomy.
- **Chain-of-thought trade-off**: Chain-of-thought prompting is worth its extra completion-token cost on multi-step reasoning, arithmetic, or policy-eligibility checks where intermediate deductions prevent errors. For single-label ticket triage here, few-shot examples already achieve 97.26% accuracy with 1-token outputs, so generating step-by-step rationales would multiply latency and cost for negligible gain.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)

Defined `TicketRecord` (`subscriber_id: Optional[str]`, `category: Literal["billing", "signal", "plan_change", "cancellation", "other"]`, `urgency: int = Field(ge=1, le=5)`, `wants_refund: bool`):
- **Hand-made Pydantic validation checks**:
  1. `urgency="3"` → coerced to integer `3` (`int`).
  2. `urgency=9` → raises `ValidationError` (`field=('urgency',)`, `type=less_than_equal`).
  3. `category="refund"` → raises `ValidationError` (`field=('category',)`, `type=literal_error`).
- **Full 150-ticket extraction run** (`PydanticOutputParser` with up to 2 retries appending `AIMessage` + `HumanMessage("VALIDATION ERROR: ...")`):
  - **Outcomes**: **118** valid on first attempt, **28** valid after one retry, **4** `manual_review` (the four `...` unreadable tickets).
  - **First-attempt failures (32 total)**: **16** non-JSON replies (**12** wrapped in chatty prose + **4** unreadable `...` tickets) and **16** valid JSON replies that violated the schema (**6** with `urgency: 7` outside `1–5` + **10** with `category: "Billing Issue"`).
  - **Rate limits recovered**: **23**.
  - **Valid-record summary (146 records)**: **31** with `wants_refund = true`, **75** with `subscriber_id = null`.
  - **Production handling of `manual_review`**: Tickets that still fail schema validation after two retries are routed to a human support-triage queue with the raw ticket text and error log attached so an agent can inspect or request clarification from the subscriber without blocking automated processing of the remaining batch.

### 4. Retrieval-Augmented Policy Assistant (`policy_rag.py`, `outputs/rag_eval.csv`)

- **Chunking (`size=400, overlap=60`)**: Produced **13 chunks** across the five files in `data/policies/` — `cancellation_policy.txt` (**2**), `plan_change_policy.txt` (**3**), `recharge_and_refund_policy.txt` (**3**), `retention_offers_policy.txt` (**3**), `technical_support_policy.txt` (**2**).
- **Vector store & embeddings**: In-memory `chromadb.Client()` collection configured explicitly with `metadata={"hnsw:space": "cosine"}` (reporting similarity as `1 - distance`), using Chroma's built-in `ONNXMiniLM_L6_V2()` embedding function (runs `all-MiniLM-L6-v2` without requiring PyTorch).

**Retrieval & RAG Evaluation (`16` questions in `data/raw/policy_eval.csv`):**
- **Answerable (`12` questions)**: Top-3 file hits = **12 / 12**, Top-1 file hits = **12 / 12**; Top-1 cosine similarity ranges from **0.334 to 0.637** (mean **0.514**).
- **Unanswerable (`4` questions)**: Top-1 cosine similarities are **0.069** (`cricket world cup`), **-0.047** (`paneer butter masala`), **0.295** (`student discount`), and **0.304** (`international roaming on the mobile app`).
- **Keyword baseline (non-stopword overlap)**: Top-1 accuracy = **9 / 12**. Meaning-based vector search outperforms keyword matching because subscriber questions use everyday paraphrases (such as *"top-up money deducted"*, *"automatic payment"*, and *"cheaper pack"*) that carry the same semantics as policy terms (*"recharge debited"*, *"auto-renew"*, *"downgrade"*) despite sharing few exact words. Among the four unanswerable queries, *"Is international roaming available on the mobile app?"* (`0.304`) comes closest to being mistaken for an answerable question (followed closely by *"student discount"* at `0.295`) because words like *"app"* and *"discount"* closely resemble Tata Play plan and offer vocabulary.
- **Threshold calibration & grounding**: Set the rejection threshold to the midpoint **0.32** (`(0.334 + 0.304) / 2`). The separating window between the lowest answerable question (`0.334`) and the highest unanswerable question (`0.304`) is only **0.030** wide, so a slightly different embedding build or paraphrase could easily flip a borderline query.
  - **Grounded answers**: **12 / 12** answerable questions contain the expected fact; **4 / 4** unanswerable questions return the exact fallback `"I don't have enough information to answer that."` without calling the LLM.
  - **Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`)**: All **16 / 16** questions receive the same confident fabricated answer (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`).

**Chunk-size comparison (`size=200, overlap=30` vs `size=400, overlap=60`):**

| Metric (12 Answerable Questions) | `size=400, overlap=60` | `size=200, overlap=30` |
| --- | ---: | ---: |
| Total chunks indexed | 13 | 25 |
| Expected fact present in top-3 chunks | 12 / 12 | 11 / 12 |
| Grounded answers containing expected fact | 12 / 12 | 8 / 12 |

Smaller 200-character chunks split multi-sentence rules mid-condition and separate qualifying clauses from their corresponding timelines or amounts. As a result, a retrieved snippet can match the question's topic words without retaining the exact answer clause inside the top-3 window, causing both chunk recall (`11/12`) and grounded answer accuracy (`8/12`) to drop.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

For each of the **15** subscribers in `outputs/retention_priority.csv`, `copilot.py` queries `tenure_months` and `n_failed_6m` from `data/tataplay.db`, rebuilds the full feature row via the shared `features.py` (converting SQLite `None` to `NaN` so missing values match Part B), asserts `outputs/churn_model.joblib` re-scoring agrees with `outputs/retention_priority.csv` to 4 decimal places, joins `outputs/segments.csv`, retrieves top-3 chunks from `policy_rag.py`, and validates the `RetentionBrief` JSON with Pydantic plus consistency checks (`subscriber_id`, `risk_band`, and `policy_source` file existence).

- **Validation & consistency**: **15 / 15** briefs valid and consistent (**1** HTTP `429` rate limit recovered); every brief cites `retention_offers_policy.txt`.
- **Risk band counts (`High >= 0.40`, `Medium >= 0.20`)**: **High = 14**, **Medium = 1**, **Low = 0** (with `TP01015` at `p = 0.4021` classified as `High`, and `TP01548` at `p = 0.3662` classified as `Medium`).
- **Distinct `recommended_action` counts**:
  - **6**: `"Offer a free add-on pack for 2 months."`
  - **4**: `"Offer an auto-renew setup call and a 7 day grace extension."`
  - **4**: `"Offer a loyalty discount of 15 percent on the next three recharges."`
  - **1**: `"No retention offer applies; keep monitoring the account."`

**Policy rule verification table (`retention_offers_policy.txt`):**

| Condition | Policy-Mandated Action | Count in `retention_briefs.jsonl` | Verified Subscribers |
| --- | --- | ---: | --- |
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Auto-renew setup call + 7-day grace extension | 4 | `TP00798`, `TP02346`, `TP00188`, `TP02113` |
| `risk_band == "High"`, `failed_recharges_6m < 3`, `tenure_months >= 12` | Loyalty discount of 15% on next 3 recharges | 4 | `TP02228`, `TP00923`, `TP02317`, `TP01015` |
| `risk_band == "High"`, `failed_recharges_6m < 3`, `tenure_months < 12` | Free add-on pack for 2 months | 6 | `TP00986`, `TP00453`, `TP00061`, `TP01620`, `TP00834`, `TP00447` |
| `risk_band` is `Medium` or `Low` | No retention offer applies; monitor account | 1 | `TP01548` |

## Limitations and Next Steps

1. **Synthetic, stationary data**: All subscriber records, viewing metrics, recharges, and support tickets come from a fixed synthetic generator (`generate_data.py`), which does not capture real-world seasonality, competitor promotions, or macro pricing shifts.
2. **Single snapshot and label window**: Features cover only October 2025–March 2026 and churn is measured over a single month (April 2026); production deployment requires rolling out-of-time backtesting across multiple consecutive months to monitor concept drift.
3. **Deterministic offline mock LLM**: Part D was evaluated against `mock_llm.py` rather than a live hosted LLM. While `llm_client.py` supports switching via `LLM_MODE=live`, real models will exhibit higher output variance, prompt-sensitivity, and token latency that need live evaluation before launch.
4. **Test-set-based revenue-at-risk illustration**: `outputs/retention_priority.csv` and `outputs/retention_briefs.jsonl` rank held-out test subscribers whose April 2026 churn outcome is already known, illustrating the prioritization pipeline rather than measuring prospective campaign lift via an A/B test.
5. **Thin RAG similarity margin (`0.030`)**: Only `0.030` cosine similarity separates the lowest answerable query (`0.334`) from the highest out-of-scope query (`0.304`) around the `0.32` gate. Adding a cross-encoder reranker, hybrid BM25 + dense retrieval, or query expansion would widen that safety margin.
6. **Next steps**: Run an out-of-time shadow test on fresh monthly exports, validate live LLM prompts under `LLM_MODE=live` with token/cost logging, and pilot an A/B retention campaign measuring actual save rate and ROI against the INR 300 offer cost.
