import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

ALPHA = 0.05

METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

def load_data():
    tickets = pd.read_csv(
        CLEAN_DIR / "tickets.csv"
    )

    agents = pd.read_csv(
        DATA_DIR / "agents.csv"
    )

    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        format="mixed"
    )

    closed_tickets = tickets.dropna(
        subset=["resolution_hours"]
    ).copy()

    return closed_tickets, agents


def descriptive_statistics(closed_tickets):
    values = closed_tickets["resolution_hours"]

    metrics = {
        "n": values.count(),
        "mean": values.mean(),
        "median": values.median(),
        "std_sample": values.std(ddof=1),
        "std_population": values.std(ddof=0),
        "skew": values.skew(),
        "q1": values.quantile(0.25),
        "q3": values.quantile(0.75)
    }

    report = pd.DataFrame(
        metrics.items(),
        columns=["metric", "value"]
    )

    report["value"] = report["value"].round(2)

    report.to_csv(
        OUTPUT_DIR / "descriptives.csv",
        index=False
    )

    return report


def detect_outliers(closed_tickets):
    values = closed_tickets["resolution_hours"]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    results = []

    # IQR outlier detection
    for k in [1.0, 1.5, 3.0]:
        upper_fence = q3 + k * iqr

        count = int(
            (values > upper_fence).sum()
        )

        results.append({
            "method": "IQR",
            "parameter": k,
            "count": count
        })

    # Z-score outlier detection
    mean = values.mean()
    population_std = values.std(ddof=0)

    z_scores = (
        (values - mean) / population_std
    )

    count = int(
        (z_scores.abs() > 3).sum()
    )

    results.append({
        "method": "z-score",
        "parameter": 3,
        "count": count
    })

    report = pd.DataFrame(
        results,
        columns=[
            "method",
            "parameter",
            "count"
        ]
    )

    report.to_csv(
        OUTPUT_DIR / "outliers.csv",
        index=False
    )

    return report


def calculate_city_tvd(population, sample):
    population_shares = (
        population["city"]
        .value_counts(normalize=True)
    )

    sample_shares = (
        sample["city"]
        .value_counts(normalize=True)
    )

    differences = population_shares.sub(
        sample_shares,
        fill_value=0
    ).abs()

    return float(0.5 * differences.sum())


def sampling_analysis(closed_tickets):
    population_mean = (
        closed_tickets["resolution_hours"].mean()
    )

    srs = closed_tickets.sample(
        400,
        random_state=7
    )

    stratified = (
        closed_tickets
        .groupby("city", group_keys=False)
        .sample(
            frac=400 / len(closed_tickets),
            random_state=7
        )
    )

    convenience = (
        closed_tickets
        .sort_values(["city", "ticket_id"])
        .head(400)
    )

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience
    }

    results = []

    for method, sample in samples.items():

        sample_mean = (
            sample["resolution_hours"].mean()
        )

        mean_error = abs(
            sample_mean - population_mean
        )

        city_tvd = calculate_city_tvd(
            closed_tickets,
            sample
        )

        results.append({
            "method": method,
            "n": len(sample),
            "mean_error": round(mean_error, 4),
            "city_tvd": round(city_tvd, 4)
        })

    report = pd.DataFrame(
        results,
        columns=[
            "method",
            "n",
            "mean_error",
            "city_tvd"
        ]
    )

    report.to_csv(
        OUTPUT_DIR / "sampling.csv",
        index=False
    )

    return report


def central_limit_theorem(closed_tickets):
    values = (
        closed_tickets["resolution_hours"]
        .to_numpy(dtype=float)
    )

    rng = np.random.default_rng(42)

    sample_size = 50
    number_of_samples = 500

    sample_means = []

    for _ in range(number_of_samples):

        sample = rng.choice(
            values,
            size=sample_size,
            replace=True
        )

        sample_means.append(
            np.mean(sample)
        )

    sample_means = np.array(sample_means)

    empirical_sd = np.std(
        sample_means,
        ddof=1
    )

    theoretical_se = (
        np.std(values, ddof=0)
        / np.sqrt(sample_size)
    )

    ratio = empirical_sd / theoretical_se

    skew_of_means = (
        pd.Series(sample_means).skew()
    )

    skew_of_population = (
        pd.Series(values).skew()
    )

    report = {
        "empirical_sd_of_means":
            round(float(empirical_sd), 4),

        "theoretical_se":
            round(float(theoretical_se), 4),

        "ratio":
            round(float(ratio), 4),

        "skew_of_means":
            round(float(skew_of_means), 4),

        "skew_of_population":
            round(float(skew_of_population), 4)
    }

    with open(
        OUTPUT_DIR / "clt.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    return report


def hypothesis_decision(p_value):
    return (
        "reject_H0"
        if p_value < ALPHA
        else "fail_to_reject_H0"
    )


def two_sided_t_pvalue(t_statistic, df):
    return float(
        2 * stats.t.sf(abs(t_statistic), df)
    )


def one_sample_t_statistic(values, null_mean):
    values = np.asarray(values, dtype=float)

    n = len(values)
    sample_mean = np.mean(values)
    sample_std = np.std(values, ddof=1)

    standard_error = sample_std / np.sqrt(n)

    t_statistic = (
        (sample_mean - null_mean)
        / standard_error
    )

    df = n - 1

    return float(t_statistic), df


def test_t1(closed_tickets):
    values = (
        closed_tickets["resolution_hours"]
        .to_numpy(dtype=float)
    )

    statistic, df = one_sample_t_statistic(
        values,
        null_mean=24
    )

    p_value = two_sided_t_pvalue(
        statistic,
        df
    )

    return {
        "test_id": "T1",
        "description": "One-sample t-test: mean vs 24 hours",
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
        "decision": hypothesis_decision(p_value)
    }


def test_t2(closed_tickets):
    day_of_week = (
        closed_tickets["created_at"].dt.dayofweek
    )

    weekday = closed_tickets.loc[
        day_of_week < 5,
        "resolution_hours"
    ].to_numpy(dtype=float)

    weekend = closed_tickets.loc[
        day_of_week >= 5,
        "resolution_hours"
    ].to_numpy(dtype=float)

    n1 = len(weekday)
    n2 = len(weekend)

    mean1 = np.mean(weekday)
    mean2 = np.mean(weekend)

    var1 = np.var(weekday, ddof=1)
    var2 = np.var(weekend, ddof=1)

    standard_error = np.sqrt(
        var1 / n1 + var2 / n2
    )

    statistic = (
        (mean1 - mean2)
        / standard_error
    )

    df = n1 + n2 - 2

    p_value = two_sided_t_pvalue(
        statistic,
        df
    )

    return {
        "test_id": "T2",
        "description": "Weekday vs weekend resolution time",
        "statistic": float(statistic),
        "df": df,
        "p_value": p_value,
        "decision": hypothesis_decision(p_value)
    }


def test_t3(agents):
    before = agents["hours_before"].to_numpy(
        dtype=float
    )

    after = agents["hours_after"].to_numpy(
        dtype=float
    )

    differences = before - after

    statistic, df = one_sample_t_statistic(
        differences,
        null_mean=0
    )

    p_value = two_sided_t_pvalue(
        statistic,
        df
    )

    return {
        "test_id": "T3",
        "description": "Paired agent hours before vs after",
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
        "decision": hypothesis_decision(p_value)
    }



def test_t4(closed_tickets):
    groups = [
        closed_tickets.loc[
            closed_tickets["city"] == city,
            "resolution_hours"
        ].to_numpy(dtype=float)
        for city in METRO_CITIES
    ]

    statistic, p_value = stats.f_oneway(
        *groups
    )

    df_between = len(groups) - 1

    return {
        "test_id": "T4",
        "description": "ANOVA: resolution time across metro cities",
        "statistic": float(statistic),
        "df": df_between,
        "p_value": float(p_value),
        "decision": hypothesis_decision(p_value)
    }



def test_t5(closed_tickets):
    metro_tickets = closed_tickets.loc[
        closed_tickets["city"].isin(METRO_CITIES)
    ]

    contingency_table = pd.crosstab(
        metro_tickets["city"],
        metro_tickets["channel"]
    )

    statistic, p_value, df, expected = (
        stats.chi2_contingency(
            contingency_table
        )
    )

    return {
        "test_id": "T5",
        "description": "Chi-square: metro city vs channel",
        "statistic": float(statistic),
        "df": int(df),
        "p_value": float(p_value),
        "decision": hypothesis_decision(p_value)
    }


def run_hypothesis_tests(closed_tickets, agents):
    results = [
        test_t1(closed_tickets),
        test_t2(closed_tickets),
        test_t3(agents),
        test_t4(closed_tickets),
        test_t5(closed_tickets)
    ]

    report = pd.DataFrame(
        results,
        columns=[
            "test_id",
            "description",
            "statistic",
            "df",
            "p_value",
            "decision"
        ]
    )

    report["statistic"] = (
        report["statistic"].round(4)
    )

    report.to_csv(
        OUTPUT_DIR / "hypothesis_tests.csv",
        index=False
    )

    return report






def calculate_confidence_intervals(closed_tickets):
    results = []

    for city in METRO_CITIES:

        values = closed_tickets.loc[
            closed_tickets["city"] == city,
            "resolution_hours"
        ].to_numpy(dtype=float)

        n = len(values)

        mean = np.mean(values)

        sample_std = np.std(
            values,
            ddof=1
        )

        standard_error = (
            sample_std / np.sqrt(n)
        )

        critical_value = stats.t.ppf(
            1 - ALPHA / 2,
            df=n - 1
        )

        margin_of_error = (
            critical_value * standard_error
        )

        ci_low = mean - margin_of_error
        ci_high = mean + margin_of_error

        results.append({
            "city": city,
            "n": n,
            "mean": round(float(mean), 4),
            "ci_low": round(float(ci_low), 4),
            "ci_high": round(float(ci_high), 4)
        })

    report = pd.DataFrame(
        results,
        columns=[
            "city",
            "n",
            "mean",
            "ci_low",
            "ci_high"
        ]
    )

    report.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    return report



def simulate_error_rates(closed_tickets):
    values = (
        closed_tickets["resolution_hours"]
        .to_numpy(dtype=float)
    )

    population_mean = np.mean(values)

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160)
    ]

    number_of_studies = 2000
    null_mean = 24

    results = []

    for true_mean, sample_size in scenarios:

        # Reset RNG for each scenario
        rng = np.random.default_rng(11)

        # Shift the population
        shifted_population = (
            values - population_mean + true_mean
        )

        critical_value = stats.t.ppf(
            1 - ALPHA / 2,
            df=sample_size - 1
        )

        rejected = 0

        for _ in range(number_of_studies):

            sample = rng.choice(
                shifted_population,
                size=sample_size,
                replace=True
            )

            statistic, _ = one_sample_t_statistic(
                sample,
                null_mean=null_mean
            )

            if abs(statistic) > critical_value:
                rejected += 1

        rejection_rate = (
            rejected / number_of_studies
        )

        results.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(
                rejection_rate,
                4
            )
        })

    report = pd.DataFrame(
        results,
        columns=[
            "true_mean",
            "sample_size",
            "rejection_rate"
        ]
    )

    report.to_csv(
        OUTPUT_DIR / "error_rates.csv",
        index=False
    )

    return report













def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    closed_tickets, agents = load_data()

    print("Closed tickets:", len(closed_tickets))
    print("Agents:", len(agents))

    assert len(closed_tickets) == 3492
    assert len(agents) == 30

    # Task 1: Descriptive statistics
    descriptives = descriptive_statistics(
        closed_tickets
    )

    print("\nDescriptive statistics:")
    print(descriptives.to_string(index=False))

    # Task 1: Outlier detection
    outliers = detect_outliers(
        closed_tickets
    )

    print("\nOutlier detection:")
    print(outliers.to_string(index=False))

    # Task 2: Sampling analysis
    sampling = sampling_analysis(
        closed_tickets
    )

    print("\nSampling analysis:")
    print(sampling.to_string(index=False))

    # Task 2: Central Limit Theorem
    clt = central_limit_theorem(
        closed_tickets
    )

    print("\nCentral Limit Theorem:")
    print(json.dumps(clt, indent=4))


    # Task 3: Hypothesis testing
    hypothesis_tests = run_hypothesis_tests(
        closed_tickets,
        agents
    )

    print("\nHypothesis testing:")
    print(
        hypothesis_tests.to_string(index=False)
    )

    assert len(hypothesis_tests) == 5


    # Task 4: Confidence intervals
    confidence_intervals = (
        calculate_confidence_intervals(
            closed_tickets
        )
    )

    print("\n95% confidence intervals:")
    print(
        confidence_intervals.to_string(
            index=False
        )
    )

    # Task 4: Error rates and statistical power
    error_rates = simulate_error_rates(
        closed_tickets
    )

    print("\nError rates and statistical power:")
    print(
        error_rates.to_string(index=False)
    )

    assert len(confidence_intervals) == 4
    assert len(error_rates) == 4

    print("\nPart C Tasks 1 to 4 completed.")

        # Task 4: Confidence intervals
    confidence_intervals = (
        calculate_confidence_intervals(
            closed_tickets
        )
    )

    print("\n95% confidence intervals:")
    print(
        confidence_intervals.to_string(
            index=False
        )
    )

    # Task 4: Error rates and statistical power
    error_rates = simulate_error_rates(
        closed_tickets
    )

    print("\nError rates and statistical power:")
    print(
        error_rates.to_string(index=False)
    )

    assert len(confidence_intervals) == 4
    assert len(error_rates) == 4


if __name__ == "__main__":
    main()