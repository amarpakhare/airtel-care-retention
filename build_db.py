import sqlite3
from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")
DB_PATH = DATA_DIR / "care.db"
SCHEMA_PATH = Path("schema.sql")

TABLES = [
    "plans",
    "agents",
    "subscribers",
    "tickets",
    "monthly_usage"
]

def get_connection():
    conn = sqlite3.connect(DB_PATH)

    conn.execute("PRAGMA foreign_keys = ON")

    return conn

def initialize_database(conn):
    schema = SCHEMA_PATH.read_text(
        encoding="utf-8"
    )

    conn.executescript(schema)
    conn.commit()


def load_dataframes():
    plans = pd.read_csv(DATA_DIR / "plans.csv")

    agents = pd.read_csv(DATA_DIR / "agents.csv")

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv",
        dtype={"phone": str}
    )

    tickets = pd.read_csv(
        CLEAN_DIR / "tickets.csv"
    )

    monthly_usage = pd.read_csv(
        CLEAN_DIR / "monthly_usage.csv"
    )

    # Remove cleaning bookkeeping columns
    subscribers = subscribers.drop(columns=[
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ])

    # Convert autopay into binary integers
    subscribers["autopay"] = subscribers[
        "autopay"
    ].map({
        "Yes": 1,
        "No": 0
    }).astype(int)

    return {
        "plans": plans,
        "agents": agents,
        "subscribers": subscribers,
        "tickets": tickets,
        "monthly_usage": monthly_usage
    }


def insert_dataframe(conn, table, df):
    if table not in TABLES:
        raise ValueError(f"Unknown table: {table}")

    columns = ", ".join(
        f'"{column}"' for column in df.columns
    )

    placeholders = ", ".join(
        ["?"] * len(df.columns)
    )

    sql = f"""
        INSERT INTO {table} ({columns})
        VALUES ({placeholders})
    """

    # Convert pandas missing values to Python None
    prepared = df.astype(object).where(
        pd.notna(df),
        None
    )

    records = list(
        prepared.itertuples(
            index=False,
            name=None
        )
    )

    conn.executemany(sql, records)


def load_database(conn):
    dataframes = load_dataframes()

    with conn:

        # Delete child records before parent records
        for table in reversed(TABLES):
            conn.execute(f"DELETE FROM {table}")

        # Insert parent records before child records
        for table in TABLES:
            insert_dataframe(
                conn,
                table,
                dataframes[table]
            )

            print(
                f"Loaded {len(dataframes[table])} "
                f"rows into {table}"
            )

def generate_db_counts(conn):
    results = []

    for table in TABLES:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        results.append({
            "table": table,
            "rows": count
        })

    report = pd.DataFrame(
        results,
        columns=["table", "rows"]
    )

    report.to_csv(
        OUTPUT_DIR / "db_counts.csv",
        index=False
    )

    return report


def verify_database(conn):
    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    foreign_key_errors = conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    assert integrity == "ok", integrity

    assert not foreign_key_errors, (
        foreign_key_errors
    )

    print("\nDatabase integrity:", integrity)

    print(
        "Foreign key violations:",
        len(foreign_key_errors)
    )

#Implement constraint testing
def insert_record(conn, table, record):
    if table not in TABLES:
        raise ValueError(f"Unknown table: {table}")

    columns = ", ".join(record.keys())

    placeholders = ", ".join(
        ["?"] * len(record)
    )

    sql = f"""
        INSERT INTO {table} ({columns})
        VALUES ({placeholders})
    """

    conn.execute(
        sql,
        tuple(record.values())
    )


def create_test_subscriber():
    return {
        "subscriber_id": "S_TEST",
        "name": "Test Subscriber",
        "phone": "0000000000",
        "city": "Pune",
        "plan_id": "P01",
        "contract": "month-to-month",
        "tenure_months": 12,
        "monthly_charges_inr": 599.0,
        "support_calls_30d": 2,
        "autopay": 1,
        "signup_date": "2025-10-01",
        "cancellation_reason": None,
        "retention_offer_declined": 0,
        "churned": 0,
        "country": "India"
    }

def run_constraint_test(conn, test_name, action):
    conn.execute("SAVEPOINT constraint_test")

    try:
        message = action()

        result = {
            "test": test_name,
            "raised": False,
            "message": message or ""
        }

    except sqlite3.IntegrityError as error:
        result = {
            "test": test_name,
            "raised": True,
            "message": str(error)
        }

    finally:
        conn.execute(
            "ROLLBACK TO SAVEPOINT constraint_test"
        )

        conn.execute(
            "RELEASE SAVEPOINT constraint_test"
        )

    return result

def test_defaults(conn):
    
    subscriber = create_test_subscriber()

    subscriber.pop("country")
    subscriber.pop("support_calls_30d")

    insert_record(
        conn,
        "subscribers",
        subscriber
    )

    country, support_calls = conn.execute("""
        SELECT country, support_calls_30d
        FROM subscribers
        WHERE subscriber_id = ?
    """, (subscriber["subscriber_id"],)).fetchone()

    return (
        f"country={country};"
        f"support_calls_30d={support_calls}"
    )

def test_constraints(conn):
    results = []

    base = create_test_subscriber()

    existing_phone = conn.execute("""
        SELECT phone
        FROM subscribers
        ORDER BY subscriber_id
        LIMIT 1
    """).fetchone()[0]

    # Test 1: Unknown plan
    results.append(
        run_constraint_test(
            conn,
            "fk_unknown_plan",
            lambda: insert_record(
                conn,
                "subscribers",
                {**base, "plan_id": "P99"}
            )
        )
    )

    # Test 2: Duplicate primary key
    results.append(
        run_constraint_test(
            conn,
            "pk_duplicate",
            lambda: insert_record(
                conn,
                "subscribers",
                {**base, "subscriber_id": "S0001"}
            )
        )
    )

    # Test 3: Duplicate phone
    results.append(
        run_constraint_test(
            conn,
            "unique_phone",
            lambda: insert_record(
                conn,
                "subscribers",
                {**base, "phone": existing_phone}
            )
        )
    )

    # Test 4: NULL subscriber name
    results.append(
        run_constraint_test(
            conn,
            "not_null_name",
            lambda: insert_record(
                conn,
                "subscribers",
                {**base, "name": None}
            )
        )
    )

    # Test 5: Unknown subscriber
    test_ticket = {
        "ticket_id": "T_TEST",
        "subscriber_id": "S9999",
        "created_at": "2026-10-01 10:00:00",
        "category": "billing",
        "channel": "phone",
        "priority": "normal",
        "city": "Pune",
        "agent_id": "A01",
        "resolution_hours": 5.0,
        "text": "Constraint test ticket"
    }

    results.append(
        run_constraint_test(
            conn,
            "fk_unknown_subscriber",
            lambda: insert_record(
                conn,
                "tickets",
                test_ticket
            )
        )
    )

    # Test 6: Default values
    results.append(
        run_constraint_test(
            conn,
            "defaults",
            lambda: test_defaults(conn)
        )
    )

    report = pd.DataFrame(
        results,
        columns=["test", "raised", "message"]
    )

    report.to_csv(
        OUTPUT_DIR / "constraint_tests.csv",
        index=False
    )

    return report

def verify_constraint_tests(report):
    expected_messages = {
        "fk_unknown_plan":
            "FOREIGN KEY constraint failed",

        "pk_duplicate":
            "UNIQUE constraint failed: subscribers.subscriber_id",

        "unique_phone":
            "UNIQUE constraint failed: subscribers.phone",

        "not_null_name":
            "NOT NULL constraint failed: subscribers.name",

        "fk_unknown_subscriber":
            "FOREIGN KEY constraint failed"
    }

    for test_name, expected_message in expected_messages.items():
        row = report.loc[
            report["test"] == test_name
        ].iloc[0]

        assert bool(row["raised"]), (
            f"{test_name} did not raise an error"
        )

        assert expected_message in row["message"], (
            f"{test_name}: unexpected error message"
        )

    defaults = report.loc[
        report["test"] == "defaults"
    ].iloc[0]

    assert not bool(defaults["raised"])

    assert defaults["message"] == (
        "country=India;support_calls_30d=0"
    )

    print("\nAll six constraint tests passed.")

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = get_connection()

    try:
        initialize_database(conn)

        print("Database initialized.\n")

        load_database(conn)

        verify_database(conn)

        counts_before = generate_db_counts(conn)

        print("\nDatabase counts:")
        print(counts_before.to_string(index=False))

        print(
            "\nTotal records:",
            counts_before["rows"].sum()
        )

        # Run constraint tests
        constraint_report = test_constraints(conn)

        print("\nConstraint test results:")
        print(
            constraint_report.to_string(index=False)
        )

        verify_constraint_tests(constraint_report)

        # Verify test inserts were rolled back
        counts_after = generate_db_counts(conn)

        pd.testing.assert_frame_equal(
            counts_before,
            counts_after
        )

        print("\nRollback verification: PASSED")

        verify_database(conn)

        print("\nDatabase build completed.")

    finally:
        conn.close()


if __name__ == "__main__":
    main()