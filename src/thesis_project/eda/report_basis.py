"""Descriptive and archived stationarity reports for the gross basis."""

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from thesis_project import config
from thesis_project.dataset.data import feature_path
from thesis_project.eda import stationarity
from thesis_project.utils.io import load_filtered_parquet


def daily_stationarity(ticker: config.FutTicker, frequencies: list[str]) -> pd.DataFrame:
    """Summarise the saved joint ADF and KPSS outcomes by frequency and trend."""
    results = stationarity.load_results(
        ticker=ticker, name="basis", window="daily", frequencies=frequencies
    )
    return stationarity.summarize_results(stationarity.classify_results(results))


def plot_distribution(ticker: config.FutTicker) -> None:
    """Describe the stored gross basis and plot its distribution in price points."""
    basis = load_filtered_parquet(feature_path("basis", ticker)).astype("float32")
    display(basis.describe())
    ax = basis.plot.hist(bins=60, title="Gross basis distribution")
    ax.set_xlabel("Gross basis (price points)")
    plt.show()
