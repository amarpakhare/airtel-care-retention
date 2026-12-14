# Airtel Care and Retention Desk

## Project Overview

- The project uses synthetic telecom subscriber, support ticket and usage data.
- Its objective is to predict subscriber churn and build a grounded customer care assistant.
- The pipeline includes data ingestion, validation, cleaning, relational analytics, statistical analysis, machine learning and AI-assisted customer support.
- No real Airtel customer data or external AI APIs are used.

## Technology Stack

## How to Run

`python -m venv .venv`

`.\.venv\Scripts\Activate.ps1`

`pip install -r requirements.txt`

`python generate_data.py`

### Part A

`python part_a_ingest.py`

`python part_a_clean.py`

### Part B

`python ./build_db.py`

`python ./run_queries.py`

`Copy-Item .\outputs\sql_q09_features.csv .\outputs\subscriber_features.csv -Force`

`python .\part_b_reconcile.py`

### Part C

Copy-Item .\outputs\sql_q09_features.csv .\outputs\subscriber_features.csv -Force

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

Evidence: outputs/engine_comparison.csv

### UNION vs UNION ALL

| Operation  | Subscribers counted |
| ---------- | ------------------- |
| UNION ALL  | 1,501               |
| UNION      | 1,261               |
| Difference | 240                 |

Use "UNION" when identifying distinct subscribers for retention campaigns, avoiding duplicate contacts.

Use "UNION ALL" when preserving each subscriber's membership in both ticket categories is important. It also avoids the additional deduplication operation.

Evidence: outputs/sql_q05_set_operations.csv

### B-2 — Database constraint analysis

| Constraint test       | Mistake prevented                                | Downstream impact without constraint                       |
| --------------------- | ------------------------------------------------ | ---------------------------------------------------------- |
| fk_unknown_plan       | Assigning a nonexistent plan                     | Missing plan attributes and incorrect feature joins        |
| pk_duplicate          | Creating duplicate subscriber records            | Inflated subscriber counts and duplicated training records |
| unique_phone          | Assigning the same phone to multiple subscribers | Duplicate or misdirected retention calls                   |
| not_null_name         | Creating a subscriber without a name             | Incomplete customer records and personalization failures   |
| fk_unknown_subscriber | Creating a ticket for a nonexistent subscriber   | Orphan tickets and incorrect support activity statistics   |

Evidence: outputs/constraint_tests.csv

## Part C — Statistical Analysis

## Part D — Churn Prediction Model

## Part E — Grounded Care Assistant

## Trade-off Ledger

### Part A

| Alternatives compared                              | Measured numbers and file                                                       | Choice      | What it costs                                                                  |
| -------------------------------------------------- | ------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------ |
| A-2: Global mean vs. global median vs. plan median | ₹194.38, ₹187.15 and ₹50.25 MAE respectively; outputs/imputation_experiment.csv | Plan median | Requires sufficient valid observations within each plan and reliable plan IDs. |

### Part B

| Answer | Alternatives compared  | Measured numbers and file                                                                                  | Choice                                | What it costs                                                                         |
| ------ | ---------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------- |
| B-1    | SQLite, Pandas, DuckDB | q07: 0.008493s, 0.005852s, 0.020156s; q08: 0.032095s, 0.258857s, 0.023251s — outputs/engine_comparison.csv | DuckDB for large analytical workloads | Additional dependency, initialization overhead and unverified large-scale performance |

## Decision Memo
