# SQLite rounds exact halves away from zero, whereas
# pandas rounds exact halves to the nearest even digit.
# This can cause differences of 0.01.
# An additional 1e-9 accounts for floating-point error.

import sqlite3
import re
import time
from pathlib import Path

import pandas as pd
import numpy as np
import duckdb


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

DB_PATH = DATA_DIR / "care.db"
QUERY_PATH = Path("queries.sql")

TOLERANCE = 0.01 + 1e-9


def load_dataframes():
    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv",
        dtype={"phone": str}
    )

    plans = pd.read_csv(
        DATA_DIR / "plans.csv"
    )

    tickets = pd.read_csv(
        CLEAN_DIR / "tickets.csv"
    )

    monthly_usage = pd.read_csv(
        CLEAN_DIR / "monthly_usage.csv"
    )

    return subscribers, plans, tickets, monthly_usage


def pandas_q02(subscribers, plans):
    merged = plans.merge(
        subscribers,
        on="plan_id",
        how="inner"
    )

    result = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_count=("churned", "sum")
        )
    )

    result["churn_rate_pct"] = (
        100.0 * result["churn_count"]
        / result["subscribers"]
    )

    result = result.drop(columns=["churn_count"])

    result["avg_charges_inr"] = (
        result["avg_charges_inr"].round(2)
    )

    result["churn_rate_pct"] = (
        result["churn_rate_pct"].round(2)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


def pandas_q03(subscribers, plans):
    merged = plans.merge(
        subscribers,
        on="plan_id",
        how="left"
    )

    result = (
        merged.groupby(
            ["plan_id", "plan_name"],
            as_index=False
        )
        .agg(
            subscribers=("subscriber_id", "count")
        )
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(
        tickets.loc[
            tickets["category"] == "billing",
            "subscriber_id"
        ]
    )

    router = set(
        tickets.loc[
            tickets["category"] == "router",
            "subscriber_id"
        ]
    )

    result = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])

    return result


def pandas_q07(subscribers):
    df = subscribers[[
        "city",
        "subscriber_id",
        "monthly_charges_inr"
    ]].copy()

    df = df.sort_values(
        [
            "city",
            "monthly_charges_inr",
            "subscriber_id"
        ],
        ascending=[True, False, True]
    )

    df["row_num"] = (
        df.groupby("city").cumcount() + 1
    )

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    result = df.loc[df["row_num"] <= 3]

    return result.reset_index(drop=True)

def pandas_q08(monthly_usage):
    df = monthly_usage.copy()

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    df["usage_oct_gb"] = df["data_gb"]

    df["usage_sep_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .shift(1)
    )

    df["usage_change_pct"] = (
        100.0
        * (df["usage_oct_gb"] - df["usage_sep_gb"])
        / df["usage_sep_gb"].replace(0, np.nan)
    ).round(2)

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=1
            ).mean()
        )
        .round(2)
    )

    result = df.loc[
        df["month"] == "2026-10",
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    ]

    return result.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


def compare_dataframes(sql_df, other_df):
    if sql_df.shape != other_df.shape:
        return False

    if list(sql_df.columns) != list(other_df.columns):
        return False

    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    for column in sql_df.columns:
        left = sql_df[column]
        right = other_df[column]

        if (
            pd.api.types.is_numeric_dtype(left)
            and pd.api.types.is_numeric_dtype(right)
        ):
            matches = np.isclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                atol=TOLERANCE,
                rtol=0,
                equal_nan=True
            )

            if not matches.all():
                return False

        else:
            left = left.astype("string")
            right = right.astype("string")

            matches = (
                left.eq(right).fillna(False)
                | (left.isna() & right.isna())
            )

            if not matches.all():
                return False

    return True


def load_sql_queries():
    content = QUERY_PATH.read_text(
        encoding="utf-8"
    )

    parts = re.split(
        r"(?m)^-- name:\s*(\w+)[ \t]*$",
        content
    )

    queries = {}

    for i in range(1, len(parts), 2):
        name = parts[i]
        sql = parts[i + 1].strip()

        queries[name] = sql

    return queries

def duckdb_q07(subscribers, queries):
    return duckdb.sql(
        queries["q07_top_per_city"]
    ).df()

def duckdb_q08(monthly_usage, queries):
    return duckdb.sql(
        queries["q08_usage_trend"]
    ).df()

def get_connection():
    conn = sqlite3.connect(DB_PATH)

    conn.execute(
        "PRAGMA foreign_keys = ON"
    )

    return conn

def sqlite_query(conn, sql):
    return pd.read_sql_query(
        sql,
        conn
    )

def generate_unpaged_count(conn, queries):
    original_sql = queries["q01_filter"]

    unpaged_sql = re.sub(
        r"\bLIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$",
        "",
        original_sql,
        flags=re.IGNORECASE
    )

    result = sqlite_query(
        conn,
        unpaged_sql
    )

    count = len(result)

    output_path = (
        OUTPUT_DIR / "q01_unpaged_rows.txt"
    )

    output_path.write_text(
        f"{count}\n",
        encoding="utf-8"
    )

    print("\nUnpaginated q01 rows:", count)

    assert count == 31, (
        f"Unexpected q01 count: {count}"
    )

    return count

def measure_execution(function):
    start = time.perf_counter()

    result = function()

    elapsed = time.perf_counter() - start

    return result, elapsed

def benchmark_engines(
    conn,
    queries,
    subscribers,
    monthly_usage
):
    tasks = [
        (
            "sqlite",
            "q07_top_per_city",
            lambda: sqlite_query(
                conn,
                queries["q07_top_per_city"]
            )
        ),
        (
            "pandas",
            "q07_top_per_city",
            lambda: pandas_q07(subscribers)
        ),
        (
            "duckdb",
            "q07_top_per_city",
            lambda: duckdb_q07(
                subscribers,
                queries
            )
        ),
        (
            "sqlite",
            "q08_usage_trend",
            lambda: sqlite_query(
                conn,
                queries["q08_usage_trend"]
            )
        ),
        (
            "pandas",
            "q08_usage_trend",
            lambda: pandas_q08(monthly_usage)
        ),
        (
            "duckdb",
            "q08_usage_trend",
            lambda: duckdb_q08(
                monthly_usage,
                queries
            )
        )
    ]

    results = []

    for engine, query, function in tasks:
        _, elapsed = measure_execution(
            function
        )

        results.append({
            "engine": engine,
            "query": query,
            "seconds": elapsed
        })

    report = pd.DataFrame(
        results,
        columns=["engine", "query", "seconds"]
    )

    report.to_csv(
        OUTPUT_DIR / "engine_comparison.csv",
        index=False,
        float_format="%.9f"
    )

    return report

def reconcile_engines(
    subscribers,
    plans,
    tickets,
    monthly_usage,
    queries
):
    comparisons = [
        (
            "q02_plan_summary",
            "pandas",
            pandas_q02(subscribers, plans)
        ),
        (
            "q03_plan_leftjoin",
            "pandas",
            pandas_q03(subscribers, plans)
        ),
        (
            "q05_set_operations",
            "pandas",
            pandas_q05(tickets)
        ),
        (
            "q07_top_per_city",
            "pandas",
            pandas_q07(subscribers)
        ),
        (
            "q08_usage_trend",
            "pandas",
            pandas_q08(monthly_usage)
        ),
        (
            "q07_top_per_city",
            "duckdb",
            duckdb_q07(subscribers, queries)
        )
    ]

    results = []

    for query, engine, other_df in comparisons:
        sql_df = pd.read_csv(
            OUTPUT_DIR / f"sql_{query}.csv"
        )

        match = compare_dataframes(
            sql_df,
            other_df
        )

        results.append({
            "query": query,
            "engine": engine,
            "rows_sql": len(sql_df),
            "rows_other": len(other_df),
            "match": match
        })

    report = pd.DataFrame(
        results,
        columns=[
            "query",
            "engine",
            "rows_sql",
            "rows_other",
            "match"
        ]
    )

    report.to_csv(
        OUTPUT_DIR / "sql_pandas_reconciliation.csv",
        index=False
    )

    return report

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    subscribers, plans, tickets, monthly_usage = (
        load_dataframes()
    )

    queries = load_sql_queries()

    conn = get_connection()

    try:
        # Reconcile SQLite, pandas and DuckDB
        reconciliation = reconcile_engines(
            subscribers,
            plans,
            tickets,
            monthly_usage,
            queries
        )

        print("\nEngine reconciliation:")
        print(
            reconciliation.to_string(index=False)
        )

        assert len(reconciliation) == 6

        assert reconciliation["match"].all(), (
            "Engine reconciliation failed"
        )

        print("\nAll six reconciliation tests passed.")

        # Calculate unpaginated q01 count
        generate_unpaged_count(
            conn,
            queries
        )

        # Benchmark all three engines
        benchmark = benchmark_engines(
            conn,
            queries,
            subscribers,
            monthly_usage
        )

        print("\nEngine performance comparison:")
        print(
            benchmark.to_string(index=False)
        )

        assert len(benchmark) == 6

        print("\nPart B reconciliation completed.")

    finally:
        conn.close()


if __name__ == "__main__":
    main()