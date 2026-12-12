from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": [
            "P01", "P02", "P03", "P04",
            "P05", "P06", "P07", "P08"
        ]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": [
            "month-to-month",
            "one-year",
            "two-year"
        ]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    },
}

MISSING_VALUES = {"", "NA", "null", "None"}


def is_missing(value):
    return (
        value is None
        or str(value).strip() in MISSING_VALUES
    )


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError, OverflowError):
        return None

def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        # Rule 1: Required
        if is_missing(value):
            if rules.get("required", False):
                violations.append((field, "required"))

            continue

        # Rule 2: Type conversion
        expected_type = rules["type"]

        if expected_type == "int":
            converted = safe_int(value)

        elif expected_type == "float":
            converted = safe_float(value)

        else:
            converted = value if isinstance(value, str) else None

        if converted is None:
            violations.append((field, "type"))
            continue

        # Rule 3: Minimum
        if "min" in rules:
            if converted < rules["min"]:
                violations.append((field, "min"))

        # Rule 4: Maximum
        if "max" in rules:
            if converted > rules["max"]:
                violations.append((field, "max"))

        # Rule 5: Allowed values
        if "allowed" in rules:
            if converted not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations

def validate_dataframe(df, stage):
    counts = Counter()
    rows_with_violations = 0

    for record in df.to_dict(orient="records"):
        violations = validate_record(record, SCHEMA)

        if violations:
            rows_with_violations += 1

        counts.update(violations)

    results = []

    for (field, rule), count in sorted(counts.items()):
        results.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    results.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    return pd.DataFrame(
        results,
        columns=["stage", "field", "rule", "violations"]
    )