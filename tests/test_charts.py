import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from matplotlib.figure import Figure

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap
)


@pytest.fixture
def tickets():

    return pd.read_csv(
        "data/clean/tickets.csv"
    )


@pytest.fixture
def features():

    return pd.read_csv(
        "outputs/subscriber_features.csv"
    )

def test_city_bar_returns_figure(tickets):

    fig = chart_city_bar(tickets)

    try:
        assert isinstance(fig, Figure)

    finally:
        plt.close(fig)


def test_city_bar_title_has_a_digit(tickets):

    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]

        assert any(
            ch.isdigit()
            for ch in ax.get_title()
        )

    finally:
        plt.close(fig)


def test_city_bar_y_axis_starts_at_zero(tickets):

    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]

        assert ax.get_ylim()[0] == 0

    finally:
        plt.close(fig)


def test_city_bar_has_no_legend(tickets):

    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]

        assert ax.get_legend() is None

    finally:
        plt.close(fig)

def test_city_bar_has_four_bars(tickets):

    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]

        assert len(ax.patches) == 4

    finally:
        plt.close(fig)



def test_histogram_returns_figure(tickets):

    fig = chart_resolution_hist(tickets)

    try:
        assert isinstance(fig, Figure)

    finally:
        plt.close(fig)


def test_histogram_title_has_a_digit(tickets):

    fig = chart_resolution_hist(tickets)

    try:
        ax = fig.axes[0]

        assert any(
            ch.isdigit()
            for ch in ax.get_title()
        )

    finally:
        plt.close(fig)


def test_histogram_has_more_than_five_bars(
    tickets
):

    fig = chart_resolution_hist(tickets)

    try:
        ax = fig.axes[0]

        assert len(ax.patches) > 5

    finally:
        plt.close(fig)



def test_heatmap_returns_figure(features):

    fig = chart_corr_heatmap(features)

    try:
        assert isinstance(fig, Figure)

    finally:
        plt.close(fig)


def test_heatmap_title_has_a_digit(features):

    fig = chart_corr_heatmap(features)

    try:
        ax = fig.axes[0]

        assert any(
            ch.isdigit()
            for ch in ax.get_title()
        )

    finally:
        plt.close(fig)


def test_heatmap_has_image(features):

    fig = chart_corr_heatmap(features)

    try:
        ax = fig.axes[0]

        assert len(ax.images) == 1

    finally:
        plt.close(fig)


