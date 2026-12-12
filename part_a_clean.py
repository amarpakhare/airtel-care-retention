from pathlib import Path
import numpy as np
import pandas as pd
from schema_check import validate_dataframe
import hashlib
import json
from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
import random

DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

MISSING_VALUES = {"", "NA", "null", "None"}

SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid"
]

def load_raw_data():
    subscribers = pd.read_csv(
        DATA_DIR / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA_DIR / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    return subscribers, plans

def missing_mask(series):
    return series.str.strip().isin(MISSING_VALUES)

def to_numeric(series):
    return pd.to_numeric(
        series.str.strip(),
        errors="coerce"
    )

def audit_subscribers(df, plans):
    audit = {}

    # Total rows
    audit["rows"] = len(df)

    # Exact duplicates
    audit["exact_duplicate_rows"] = int(
        df.duplicated().sum()
    )

    # Duplicate subscriber IDs after exact duplicates
    without_exact = df.drop_duplicates()

    audit["key_duplicate_rows_after_exact"] = int(
        without_exact.duplicated(
            subset=["subscriber_id"]
        ).sum()
    )

    # Missing values
    for column in [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "plan_id"
    ]:
        audit[f"missing_{column}"] = int(
            missing_mask(df[column]).sum()
        )

    # Raw categorical values
    audit["contract_distinct_raw"] = int(
        df["contract"].nunique()
    )

    audit["city_distinct_raw"] = int(
        df["city"].nunique()
    )

    tenure = to_numeric(df["tenure_months"])
    charges = to_numeric(df["monthly_charges_inr"])
    billed = to_numeric(df["total_billed_inr"])

    audit["tenure_out_of_range"] = int(
        ((tenure < 1) | (tenure > 72)).sum()
    )

    audit["monthly_charges_not_positive"] = int(
        (charges <= 0).sum()
    )

    valid_billing = (
        tenure.between(1, 72)
        & (charges > 0)
    )

    expected_billed = tenure * charges

    mismatch = ~np.isclose(
        billed,
        expected_billed,
        atol=0.01,
        rtol=0
    )

    audit["billing_total_mismatch"] = int(
        (valid_billing & mismatch).sum()
    )

    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce",
        format="mixed"
    )

    audit["unparseable_signup_date"] = int(
        parsed_dates.isna().sum()
    )

    valid_plans = set(plans["plan_id"])

    unknown_plan = (
        ~missing_mask(df["plan_id"])
        & ~df["plan_id"].isin(valid_plans)
    )

    audit["unknown_plan_id"] = int(
        unknown_plan.sum()
    )

    return pd.DataFrame(
        audit.items(),
        columns=["check", "value"]
    )

def normalize_subscribers(df):
    df = df.copy()

    # Trim whitespace and collapse repeated spaces
    for column in df.columns:
        df[column] = (
            df[column]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # Convert missing-value placeholders
    for column in df.columns:
        if column != "cancellation_reason":
            df[column] = df[column].replace(
                list(MISSING_VALUES),
                np.nan
            )

    # Normalize names
    df["name"] = df["name"].str.title()

    # Keep the last 10 digits of phone numbers
    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    # Normalize contracts
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace("mnth-to-month", "month-to-month")
    )

    # Normalize cities
    df["city"] = df["city"].str.title()

    return df

def remove_duplicates(df):
    df = df.copy()

    initial_count = len(df)

    # Remove exact duplicates
    df = df.drop_duplicates(keep="first")

    exact_duplicates = initial_count - len(df)

    before_key_dedup = len(df)

    # Stable sorting preserves file order on ties
    df = df.sort_values(
        "last_updated",
        kind="stable"
    )

    # Keep the latest subscriber record
    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    stale_duplicates = before_key_dedup - len(df)

    stats = {
        "exact_duplicates_dropped": exact_duplicates,
        "stale_key_duplicates_dropped": stale_duplicates
    }

    return df, stats

def reject_invalid_plans(df, plans):
    df = df.copy()

    valid_plans = set(plans["plan_id"])

    missing = df["plan_id"].isna()

    unknown = (
        ~missing
        & ~df["plan_id"].isin(valid_plans)
    )

    rejected = []

    for subscriber_id in df.loc[
        missing, "subscriber_id"
    ]:
        rejected.append({
            "entity": "subscriber",
            "record_id": subscriber_id,
            "reason": "missing_plan_id"
        })

    for subscriber_id in df.loc[
        unknown, "subscriber_id"
    ]:
        rejected.append({
            "entity": "subscriber",
            "record_id": subscriber_id,
            "reason": "unknown_plan_id"
        })

    df = df.loc[~(missing | unknown)].copy()

    return df, rejected


def convert_numeric_columns(df):
    df = df.copy()

    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Invalid tenure becomes missing
    invalid_tenure = (
        (df["tenure_months"] < 1)
        | (df["tenure_months"] > 72)
    )

    df.loc[invalid_tenure, "tenure_months"] = np.nan

    # Invalid charges become missing
    invalid_charges = df["monthly_charges_inr"] <= 0

    df.loc[
        invalid_charges,
        "monthly_charges_inr"
    ] = np.nan

    return df

def impute_missing_values(df):
    df = df.copy()

    columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]

    # Record which values require imputation
    for column in columns:
        df[f"{column}_imputed"] = df[column].isna()

    # Global median imputation
    df["tenure_months"] = (
        df["tenure_months"].fillna(
            df["tenure_months"].median()
        )
    )

    df["support_calls_30d"] = (
        df["support_calls_30d"].fillna(
            df["support_calls_30d"].median()
        )
    )

    # Plan-specific median imputation
    plan_medians = df.groupby("plan_id")[
        "monthly_charges_inr"
    ].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    return df

def process_signup_dates(df):
    df = df.copy()

    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce",
        format="mixed"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = (
        parsed_dates
        .dt.strftime("%Y-%m-%d")
        .fillna("")
    )

    return df

def flag_billing_mismatches(df):
    df = df.copy()

    eligible = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )

    expected_billed = (
        df["tenure_months"]
        * df["monthly_charges_inr"]
    )

    mismatch = ~np.isclose(
        df["total_billed_inr"],
        expected_billed,
        atol=0.01,
        rtol=0
    )

    df["billing_mismatch"] = eligible & mismatch

    return df

def clean_subscribers(raw_df, plans):
    df = normalize_subscribers(raw_df)

    df, stats = remove_duplicates(df)

    df, rejected = reject_invalid_plans(df, plans)

    df = convert_numeric_columns(df)

    df = impute_missing_values(df)

    df = process_signup_dates(df)

    df = flag_billing_mismatches(df)

    # Convert required integer columns
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in integer_columns:
        df[column] = df[column].astype(int)

    # Collect cleaning statistics
    stats.update({
        "rejected_subscribers": len(rejected),

        "imputed_tenure_months": int(
            df["tenure_months_imputed"].sum()
        ),

        "imputed_monthly_charges_inr": int(
            df["monthly_charges_inr_imputed"].sum()
        ),

        "imputed_support_calls_30d": int(
            df["support_calls_30d_imputed"].sum()
        ),

        "billing_mismatch_flagged": int(
            df["billing_mismatch"].sum()
        ),

        "signup_date_invalid_flagged": int(
            df["signup_date_invalid"].sum()
        ),

        "subscribers_out": len(df)
    })

    # Select required columns and sort
    df = (
        df[SUBSCRIBER_COLUMNS]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    return df, stats, rejected


def clean_tickets(valid_subscribers):
    api = MockTicketAPI()

    rows, _ = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    df = pd.DataFrame(rows)

    # Identify orphan tickets
    orphan_mask = ~df["subscriber_id"].isin(
        valid_subscribers
    )

    rejected = []

    for ticket_id in df.loc[
        orphan_mask, "ticket_id"
    ]:
        rejected.append({
            "entity": "ticket",
            "record_id": ticket_id,
            "reason": "orphan_subscriber"
        })

    # Remove orphan tickets
    df = df.loc[~orphan_mask].copy()

    # Parse ticket creation timestamps
    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce",
        format="mixed"
    )

    # Ensure deterministic ordering
    df = (
        df.sort_values("ticket_id")
        .reset_index(drop=True)
    )

    stats = {
        "tickets_out": len(df),
        "rejected_tickets": len(rejected)
    }

    return df, stats, rejected


def clean_monthly_usage(valid_subscribers):
    df = pd.read_csv(
        DATA_DIR / "monthly_usage.csv",
        dtype={
            "subscriber_id": str,
            "month": str
        }
    )

    # Identify orphan usage records
    orphan_mask = ~df["subscriber_id"].isin(
        valid_subscribers
    )

    rejected = []

    for row in df.loc[orphan_mask].itertuples(
        index=False
    ):
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                f"{row.subscriber_id}|{row.month}"
            ),
            "reason": "orphan_subscriber"
        })

    # Remove orphan usage records
    df = df.loc[~orphan_mask].copy()

    df = (
        df.sort_values(["subscriber_id", "month"])
        .reset_index(drop=True)
    )

    stats = {
        "usage_rows_out": len(df),
        "rejected_usage_rows": len(rejected)
    }

    return df, stats, rejected


def calculate_sha256(file_path):
    return hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()

def run_cleaning_pipeline(raw_df, plans):
    # Clean subscribers
    subscribers, stats, rejected = clean_subscribers(
        raw_df,
        plans
    )

    valid_subscribers = set(
        subscribers["subscriber_id"]
    )

    # Clean tickets
    tickets, ticket_stats, rejected_tickets = (
        clean_tickets(valid_subscribers)
    )

    # Clean monthly usage
    usage, usage_stats, rejected_usage = (
        clean_monthly_usage(valid_subscribers)
    )

    # Combine statistics
    stats.update(ticket_stats)
    stats.update(usage_stats)

    # Combine rejected records
    rejected.extend(rejected_tickets)
    rejected.extend(rejected_usage)

    # Export clean datasets
    subscribers.to_csv(
        CLEAN_DIR / "subscribers.csv",
        index=False
    )

    tickets.to_csv(
        CLEAN_DIR / "tickets.csv",
        index=False
    )

    usage.to_csv(
        CLEAN_DIR / "monthly_usage.csv",
        index=False
    )

    # Export rejected records
    rejected_df = pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    )

    rejected_df.to_csv(
        OUTPUT_DIR / "rejected_rows.csv",
        index=False
    )

    return stats


def imputation_experiment(clean_df):
    df = clean_df.copy()

    # Keep only originally valid monthly charges
    eligible = df.loc[
        ~df["monthly_charges_inr_imputed"]
    ].copy()

    eligible = (
        eligible
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    # Reproducible random sampling
    rng = random.Random(7)

    hidden_indices = rng.sample(
        range(len(eligible)),
        200
    )

    # Records used for evaluation
    hidden = eligible.iloc[hidden_indices].copy()

    # Remaining records used for imputation
    reference = eligible.drop(
        index=hidden_indices
    ).copy()

    actual = hidden["monthly_charges_inr"]

    global_mean = reference[
        "monthly_charges_inr"
    ].mean()

    mean_predictions = pd.Series(
        global_mean,
        index=hidden.index
    )

    global_median = reference[
        "monthly_charges_inr"
    ].median()

    median_predictions = pd.Series(
        global_median,
        index=hidden.index
    )

    plan_medians = reference.groupby(
        "plan_id"
    )["monthly_charges_inr"].median()

    plan_predictions = hidden[
        "plan_id"
    ].map(plan_medians)

    predictions = {
        "global_mean": mean_predictions,
        "global_median": median_predictions,
        "plan_median": plan_predictions
    }

    results = []

    for strategy, predicted in predictions.items():

        if predicted.isna().any():
            raise ValueError(
                f"Missing predictions for {strategy}"
            )

        mae = (actual - predicted).abs().mean()

        results.append({
            "strategy": strategy,
            "mae_inr": round(float(mae), 2)
        })

    return pd.DataFrame(
        results,
        columns=["strategy", "mae_inr"]
    )



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    subscribers, plans = load_raw_data()

    # 1. Audit raw subscribers
    audit_report = audit_subscribers(
        subscribers,
        plans
    )

    audit_report.to_csv(
        OUTPUT_DIR / "audit_report.csv",
        index=False
    )

    print(audit_report.to_string(index=False))

    # 2. Validate raw subscribers
    raw_validation = validate_dataframe(
        subscribers,
        stage="raw"
    )

    # 3. First complete cleaning run
    stats = run_cleaning_pipeline(
        subscribers,
        plans
    )

    subscriber_path = CLEAN_DIR / "subscribers.csv"

    hash_run1 = calculate_sha256(subscriber_path)

    # 4. Second complete cleaning run
    raw_again, plans_again = load_raw_data()

    run_cleaning_pipeline(
        raw_again,
        plans_again
    )

    hash_run2 = calculate_sha256(subscriber_path)

    # 5. Record reproducibility results
    stats["sha256_run1"] = hash_run1
    stats["sha256_run2"] = hash_run2

    assert hash_run1 == hash_run2, (
        "Cleaning pipeline is not reproducible"
    )

    # 6. Validate clean subscribers
    exported_df = pd.read_csv(
        subscriber_path,
        dtype=str,
        keep_default_na=False
    )

    clean_validation = validate_dataframe(
        exported_df,
        stage="clean"
    )

    validation_report = pd.concat(
        [raw_validation, clean_validation],
        ignore_index=True
    )

    validation_report.to_csv(
        OUTPUT_DIR / "validation_report.csv",
        index=False
    )

    # 7. Save cleaning statistics
    with open(
        OUTPUT_DIR / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stats, file, indent=4)

    # 8. Display results
    print("\nSchema validation:")
    print(validation_report.to_string(index=False))

    print("\nCleaning statistics:")
    print(json.dumps(stats, indent=4))

    print("\nReproducibility check: PASSED")

    # 9. Run the imputation experiment
    clean_df = pd.read_csv(
        CLEAN_DIR / "subscribers.csv"
    )

    experiment_report = imputation_experiment(
        clean_df
    )

    experiment_report.to_csv(
        OUTPUT_DIR / "imputation_experiment.csv",
        index=False
    )

    print("\nImputation experiment:")
    print(
        experiment_report.to_string(index=False)
    )


if __name__ == "__main__":
    main()