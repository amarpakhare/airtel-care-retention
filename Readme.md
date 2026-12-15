# Airtel Care and Retention Desk

## Project Overview

- The project uses synthetic telecom subscriber, support ticket and usage data.
- Its objective is to predict subscriber churn and build a grounded customer care assistant.
- The pipeline includes data ingestion, validation, cleaning, relational analytics, statistical analysis, machine learning and AI-assisted customer support.
- No real Airtel customer data or external AI APIs are used.

## Technology Stack

This project runs 100% offline using open-source Python libraries and local stand-ins (no external APIs, cloud services, or API keys required).

- **Language:** Python 3.12+ (reference environment: `3.15.2`)
- **Data Ingestion & Cleaning (Part A):** `pandas` (3.1.1), `numpy` (2.5.5), `requests` (2.34.2)
- **Database & Querying (Part B):** `sqlite3` (Python standard library), `duckdb` (2.0.1), SQL
- **Statistics & Visualization (Part C):** `scipy` (1.18.1), `matplotlib` (3.11.2, Agg backend), `seaborn` (0.13.2)
- **Machine Learning (Part D):** `scikit-learn` (1.9.1), `imbalanced-learn` (0.14.2)
- **Care Console & Testing (Parts C & E):** `streamlit` (1.67.0, with `AppTest`), `pytest` (9.2.0)
- **Offline Stand-Ins:** `mock_api.py` (paginated, rate-limited REST API), `mock_llm.py` (deterministic LLM extraction, grounded Q&A, and 256-dim hashed bag-of-words embeddings)

## How to Run

```
python -m venv .venv
```

```
.\.venv\Scripts\Activate.ps1
```

```
pip install -r requirements.txt
```

```
python .\generate_data.py
```

### Part A

```
python .\part_a_ingest.py
```

```
python .\part_a_clean.py
```

### Part B

```
python .\build_db.py
```

```
python .\run_queries.py
```

```
Copy-Item .\outputs\sql_q09_features.csv .\outputs\subscriber_features.csv -Force
```

```
python .\part_b_reconcile.py
```

### Part C

#### Part C: Statistical analysis

```
python .\part_c_stats.py
```

#### Part C: Automated chart tests

```
pytest -q tests/test_charts.py 2>&1 | Tee-Object -FilePath .\outputs\pytest_charts.txt
```

## Part A — Ingest, Validate and Clean

### A-1. Data Quality Findings

#### Question:

Name the three audit findings that would distort a churn model the most if left alone, and explain why, citing values from audit_report.csv in three to five sentences.

#### Answer:

| Finding                             | Measured evidence                    | Impact on churn model                                                  |
| ----------------------------------- | ------------------------------------ | ---------------------------------------------------------------------- |
| Duplicate subscribers               | 30 exact and 20 stale duplicates     | Overrepresents certain subscribers and could cause train-test leakage. |
| Missing and invalid tenure          | 90 missing and 6 out-of-range values | Distorts the relationship between customer loyalty and churn.          |
| Missing and invalid monthly charges | 60 missing and 8 non-positive values | Distorts pricing-related churn patterns and model coefficients.        |

These are three defensible choices. Explain why each matters rather than simply listing the numbers.

Source: `outputs/audit_report.csv`

### A-2. Imputation Trade-off

| Measurement                          | Result      |
| ------------------------------------ | ----------- |
| Selected strategy                    | Plan median |
| Plan median MAE                      | ₹50.25      |
| Global mean MAE                      | ₹194.38     |
| Global median MAE                    | ₹187.15     |
| Additional error using global mean   | ₹144.13     |
| Additional error using global median | ₹136.90     |

A situation where global median could be preferable is when a newly introduced subscription plan has too few valid observations to estimate a reliable plan-specific median.

Source: `outputs/imputation_experiment.csv`

## Part B — Relational Layer and SQL Answers

### B-1 — Engine comparison and set operations

- SQLite: q07 took 0.008493 seconds and q08 took 0.032095 seconds.
- Pandas: q07 took 0.005852 seconds and q08 took 0.258857 seconds.
- DuckDB: q07 took 0.020156 seconds and q08 took 0.023251 seconds.
  For a nightly analytical job processing 100 million rows, I would select DuckDB because of its column-oriented execution, parallel processing and ability to handle larger-than-memory analytical workloads.

The trade-off is additional dependency and query initialization overhead. DuckDB was slower than both alternatives for q07 on the current small dataset. A representative large-scale benchmark would be necessary before deploying it.

`Evidence: outputs/engine_comparison.csv`

### UNION vs UNION ALL

| Operation  | Subscribers counted |
| ---------- | ------------------- |
| UNION ALL  | 1,501               |
| UNION      | 1,261               |
| Difference | 240                 |

Use "UNION" when identifying distinct subscribers for retention campaigns, avoiding duplicate contacts.

Use "UNION ALL" when preserving each subscriber's membership in both ticket categories is important. It also avoids the additional deduplication operation.

`Evidence: outputs/sql_q05_set_operations.csv`

### B-2 — Database constraint analysis

| Constraint test       | Mistake prevented                                | Downstream impact without constraint                       |
| --------------------- | ------------------------------------------------ | ---------------------------------------------------------- |
| fk_unknown_plan       | Assigning a nonexistent plan                     | Missing plan attributes and incorrect feature joins        |
| pk_duplicate          | Creating duplicate subscriber records            | Inflated subscriber counts and duplicated training records |
| unique_phone          | Assigning the same phone to multiple subscribers | Duplicate or misdirected retention calls                   |
| not_null_name         | Creating a subscriber without a name             | Incomplete customer records and personalization failures   |
| fk_unknown_subscriber | Creating a ticket for a nonexistent subscriber   | Orphan tickets and incorrect support activity statistics   |

`Evidence: outputs/constraint_tests.csv`

## Part C — Statistical Analysis

### C-1 — Hypothesis testing

Document the null hypothesis, alternative hypothesis, reason for choosing the test and business conclusion.
|Test| H₀| H₁| Reason for choosing|
|---|---|---|---|
T1| Mean = 24 hours| Mean ≠ 24 hours |Compare one mean against a benchmark
T2 |Weekday and weekend means are equal |Means differ| Compare two independent groups
T3 |Mean paired difference = 0| Mean paired difference ≠ 0 |Before and after measurements of the same agents
T4 |All four metro city means are equal |At least one differs| Compare more than two groups
T5 |City and channel are independent| City and channel are associated |Compare categorical frequency counts

Use these measured conclusions:
|Test |p-value| Business conclusion|
|---|---|---|
T1 |3.439 × 10⁻¹³| Average resolution time significantly exceeds the 24-hour benchmark.
T2 |0.179904| Insufficient evidence that weekday and weekend resolution times differ.
T3 |4.195 × 10⁻⁵| Agents show significant improvement after training, but causation is not established.
T4 |4.964 × 10⁻⁸ |At least one metro city has a different average resolution time.
T5 |1.539 × 10⁻⁷| Customer support channel preferences are associated with city.

`Evidence: outputs/hypothesis_tests.csv`

### C-2 — Statistical power trade-off

| Metric                       | Sample size 40 | Sample size 160 |
| ---------------------------- | -------------- | --------------- |
| Type I error                 | 6.85%          | 5.55%           |
| Type II error                | 74.00%         | 10.85%          |
| Statistical power            | 26.00%         | 89.15%          |
| Additional tickets per study | 0              | 120             |

### Recommended choice: Use 160 tickets per study when detecting a four-hour difference is operationally important.

This increases statistical power by 63.15 percentage points and reduces the probability of missing the difference from 74% to 10.85%. The cost is reviewing 120 additional tickets per study.

`Evidence: outputs/error_rates.csv`

### C-3 — Chart communication

| Chart               | Audience               | Key finding                                                                  | Why this chart?                                                      |
| ------------------- | ---------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| City bar chart      | Regional care managers | Hyderabad has the highest mean resolution time of 30.12 hours.               | Bars enable direct comparison between cities.                        |
| Histogram           | Service quality team   | Resolution times are positively skewed, with skewness of 2.06.               | A histogram reveals distribution shape and long tails.               |
| Correlation heatmap | Data science team      | Use the strongest correlation and its value from your generated chart title. | A heatmap reveals relationships across multiple numerical variables. |

### C-4 — Outlier detection trade-off

Recommended choice: IQR with a multiplier of 1.5.

| Rule      | Tickets flagged | Trade-off compared with IQR 1.5 |
| --------- | --------------- | ------------------------------- |
| IQR 1.0   | 254             | 94 additional manual reviews    |
| IQR 1.5   | 160             | Balanced review workload        |
| IQR 3.0   | 34              | 126 fewer slow tickets flagged  |
| Z-score 3 | 64              | 96 fewer tickets flagged        |

IQR 1.5 is suitable because resolution times are positively skewed and the IQR method is less sensitive to extreme observations than mean-based methods.

The flagged tickets should be reviewed, not automatically removed from the dataset.

`Evidence: outputs/outliers.csv`

## Part D — Churn Prediction Model

## Part E — Grounded Care Assistant

## Trade-off Ledger

### Part A

| Answer | Alternatives compared                         | Measured numbers and file                                                                                  | Choice                                | What it costs                                                                         |
| ------ | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------- |
| A-2    | Global mean vs. global median vs. plan median | ₹194.38, ₹187.15 and ₹50.25 MAE respectively; outputs/imputation_experiment.csv                            | Plan median                           | Requires sufficient valid observations within each plan and reliable plan IDs.        |
| B-1    | SQLite, Pandas, DuckDB                        | q07: 0.008493s, 0.005852s, 0.020156s; q08: 0.032095s, 0.258857s, 0.023251s — outputs/engine_comparison.csv | DuckDB for large analytical workloads | Additional dependency, initialization overhead and unverified large-scale performance |
| C-2    | Sample size 40 vs 160                         | Power 26% vs 89.15%; Type I error 6.85% vs 5.55%. error_rates.csv                                          | n = 160                               | 120 additional tickets per study                                                      |
| C-4    | IQR 1.0, 1.5, 3.0 and Z-score 3               | 254, 160, 34 and 64 tickets respectively. outliers.csv                                                     | IQR 1.5                               | 160 manual reviews; misses 94 tickets flagged by IQR 1.0                              |

## Decision Memo
