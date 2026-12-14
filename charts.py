import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.figure import Figure


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

def chart_city_bar(tickets: pd.DataFrame) -> Figure:

    closed = tickets.dropna(
        subset=["resolution_hours"]
    )

    metro_tickets = closed.loc[
        closed["city"].isin(METRO_CITIES)
    ]

    city_means = (
        metro_tickets
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    highest_city = city_means.idxmax()
    highest_mean = city_means.max()

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        city_means.index,
        city_means.values
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    ax.set_title(
        f"{highest_city} has the highest mean "
        f"resolution time: {highest_mean:.2f} hours"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")

    ax.set_ylim(bottom=0)
    ax.margins(y=0.15)

    fig.tight_layout()

    return fig


def chart_resolution_hist(
    tickets: pd.DataFrame
) -> Figure:

    values = (
        tickets["resolution_hours"]
        .dropna()
    )

    mean = values.mean()
    median = values.median()
    skewness = values.skew()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30,
        edgecolor="black",
        alpha=0.75
    )

    ax.axvline(
        mean,
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean:.2f} hours"
    )

    ax.axvline(
        median,
        linestyle=":",
        linewidth=2,
        label=f"Median: {median:.2f} hours"
    )

    ax.set_title(
        f"Resolution times are right-skewed "
        f"(skewness: {skewness:.2f})"
    )

    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")

    ax.legend()

    fig.tight_layout()

    return fig

def chart_corr_heatmap(
    features: pd.DataFrame
) -> Figure:

    numeric_features = features.select_dtypes(
        include="number"
    )

    correlation = numeric_features.corr(
        method="pearson"
    )

    # Exclude self-correlations and duplicate pairs
    upper_mask = np.triu(
        np.ones(correlation.shape, dtype=bool),
        k=1
    )

    pairs = correlation.where(
        upper_mask
    ).stack()

    strongest_pair = pairs.abs().idxmax()

    feature1, feature2 = strongest_pair

    strongest_corr = correlation.loc[
        feature1,
        feature2
    ]

    fig, ax = plt.subplots(figsize=(12, 10))

    image = ax.imshow(
        correlation.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    labels = correlation.columns

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(labels)

    # Display correlation values inside cells
    for i in range(len(labels)):
        for j in range(len(labels)):

            value = correlation.iloc[i, j]

            if pd.notna(value):

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if abs(value) > 0.65
                        else "black"
                    )
                )

    ax.set_title(
        f"Strongest correlation: {feature1} "
        f"vs {feature2}\n"
        f"Pearson r = {strongest_corr:.2f}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Pearson correlation"
    )

    fig.tight_layout()

    return fig

