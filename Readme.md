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

`python part_a_ingest.py`

`python part_a_clean.py`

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

#TODO implement next

## Part C — Statistical Analysis

## Part D — Churn Prediction Model

## Part E — Grounded Care Assistant

## Trade-off Ledger

| Alternatives compared                              | Measured numbers and file                                                       | Choice      | What it costs                                                                  |
| -------------------------------------------------- | ------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------ |
| A-2: Global mean vs. global median vs. plan median | ₹194.38, ₹187.15 and ₹50.25 MAE respectively; outputs/imputation_experiment.csv | Plan median | Requires sufficient valid observations within each plan and reliable plan IDs. |

## Decision Memo
