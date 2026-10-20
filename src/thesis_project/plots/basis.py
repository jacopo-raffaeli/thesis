import datetime

import matplotlib.pyplot as plt
import pandas as pd

from thesis_project import config
from thesis_project.dataset.data import BASE_FEATURES
from thesis_project.utils.io import load_filtered_parquet
from thesis_project.utils.plots import add_fut_switch_dates, format_ax


def basis_ts(
    ticker: config.FutTicker,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
):
    path = BASE_FEATURES["basis"].path
    s = load_filtered_parquet(path, time_window=window, dates_to_exclude=dates)
    s = s.resample(resample_freq).last()
    assert isinstance(s.index, pd.DatetimeIndex)

    fig, ax = plt.subplots(figsize=config.PLT_SIZE)
    ax.plot(
        s,
        label="Basis",
        linewidth=0.7,
    )

    add_fut_switch_dates(
        ax,
        ticker,
        s.index,
    )

    ax.legend(loc="upper right")

    format_ax(ax)
    fig.tight_layout()
    plt.show()


def basis_hist(
    ticker: config.FutTicker,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
):
    path = BASE_FEATURES["basis"].path
    s = load_filtered_parquet(path, time_window=window, dates_to_exclude=dates)
    s = s.resample(resample_freq).last()
    assert isinstance(s.index, pd.DatetimeIndex)

    fig, ax = plt.subplots(figsize=config.PLT_SIZE)
    ax.hist(
        s,
        label="Basis",
        bins=500,
        density=True,
    )

    ax.set_xlabel("Basis")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right")

    format_ax(ax)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    # LOB config
    ticker: config.FutTicker = "fbtp"

    # Time settings
    min_time = datetime.time(9, 0, 0)
    max_time = datetime.time(17, 30, 0)
    window = (min_time, max_time)
    resample_freq = "10min"

    # Dates settings
    min_date = datetime.date(2022, 8, 1)
    max_date = datetime.date(2022, 8, 1)
    dates = [min_date + datetime.timedelta(days=i) for i in range((max_date - min_date).days + 1)]

    basis_ts(ticker, window, resample_freq=resample_freq)
    basis_hist(ticker, window, resample_freq=resample_freq)
