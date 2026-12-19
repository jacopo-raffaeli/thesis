import datetime
from typing import get_args

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from thesis_project import config, utils
from thesis_project.dataset.data import BASE_FEATURES
from thesis_project.utils.misc import naive_dates
from thesis_project.utils.plots import (
    add_ctd_switch_dates,
    add_fut_switch_dates,
    format_legend,
    format_spines,
)

# ==============================================================================
# Mid Prices
# ==============================================================================


def mid_price_plot(
    ticker: config.FutTicker,
    role: config.AssetRole,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
    save: bool = False,
):
    name = f"{role}_mid_price"
    path = BASE_FEATURES[name].path

    data = utils.io.load_filtered_parquet(
        path,
        time_window=window,
        dates_to_include=dates,
    )
    data = data.resample(resample_freq).last()

    config.default_plt()
    fig, ax = plt.subplots(figsize=config.PLT_SIZE)
    ax.plot(data, label=name.replace("_", " ").title(), **config.PLOT_DEFAULTS)

    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    # ax.set_title(f"{ticker.upper()} {role.upper()} Mid Price")

    if role == "ctd":
        assert isinstance(data.index, pd.DatetimeIndex)
        add_ctd_switch_dates(ax, ticker, data.index)

    if role == "fut":
        assert isinstance(data.index, pd.DatetimeIndex)
        add_fut_switch_dates(ax, ticker, data.index)

    format_spines(ax)
    format_legend(ax)
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save:
        root = config.RES_FIG_DIR / ticker
        name = f"{role}_mid_price_plot.pdf"
        path = root / name
        fig.savefig(path)

    plt.show()


# ==============================================================================
# Sizes
# ==============================================================================


# ==============================================================================
# Spreads
# ==============================================================================


def spread_plot(
    ticker: config.FutTicker,
    role: config.AssetRole,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
    save: bool = False,
):
    config.default_plt()
    fig, ax = plt.subplots(figsize=config.PLT_SIZE)

    name = f"{role}_spread"
    path = BASE_FEATURES[name].path
    data = utils.io.load_filtered_parquet(
        path,
        time_window=window,
        dates_to_include=dates,
    )
    data = data.resample(resample_freq).last()
    # data = data * 100

    ax.plot(data, label=name.replace("_", " ").title(), **config.PLOT_DEFAULTS)

    ax.set_xlabel("Time")
    ax.set_ylabel("Spread")
    # ax.set_title(f"{ticker.upper()} {role.upper()} Spread")

    format_spines(ax)
    format_legend(ax)
    ax.legend(loc="best")
    fig.tight_layout()

    if save:
        root = config.RES_FIG_DIR / ticker
        name = f"{role}_spread_plot.pdf"
        path = root / name
        fig.savefig(path)

    plt.show()


def spread_plot_mean(
    ticker: config.FutTicker,
    role: config.AssetRole,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
):
    name = f"{role}_spread"
    path = BASE_FEATURES[name].path

    data = utils.io.load_filtered_parquet(
        path,
        time_window=window,
        dates_to_include=dates,
    )

    assert isinstance(data.index, pd.DatetimeIndex)
    normalized = naive_dates(data.index)
    data = data.groupby(normalized).resample(resample_freq).last().droplevel(0)

    assert isinstance(data.index, pd.DatetimeIndex)
    data.index = data.index.time
    grouped = data.groupby(data.index)

    mean = grouped.mean()
    std = grouped.std()

    x = pd.to_datetime(
        [t.strftime("%H:%M:%S") for t in mean.index],
        format="%H:%M:%S",
    )

    config.default_plt()
    fig, ax = plt.subplots(figsize=config.PLT_SIZE)

    ax.plot(
        x,
        mean.values,  # type: ignore
        label=name.replace("_", " ").title(),
        color="tab:blue",
    )

    ax.fill_between(
        x,
        mean.values - std.values,  # type: ignore
        mean.values + std.values,  # type: ignore
        alpha=0.2,
    )

    # x-axis
    ax.set_xlabel("Time")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))

    # y-axis
    ax.set_ylabel("Spread")

    # figure
    # ax.set_title(f"{ticker.upper()} {role.upper()} Spread")
    format_spines(ax)
    format_legend(ax)
    ax.legend(loc="best")
    fig.tight_layout()

    plt.show()


def spread_hist(
    ticker: config.FutTicker,
    role: config.AssetRole,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
):
    fig, ax = plt.subplots(figsize=(8, 4))

    name = f"{role}_spread"
    path = BASE_FEATURES[name].path
    data = utils.io.load_filtered_parquet(
        path,
        time_window=window,
        dates_to_include=dates,
    )
    data = data.resample(resample_freq).last()

    config.default_plt()
    ax.hist(data, label=name.replace("_", " ").title(), bins="fd", density=True)

    ax.set_xlabel("Price")
    ax.set_ylabel("Count")
    ax.set_title(f"{ticker.upper()} {role.upper()} Spread")

    ax.spines[["top", "right"]].set_visible(False)

    plt.legend(loc="best")
    plt.tight_layout()
    plt.show()


def spread_bp(
    ticker: config.FutTicker,
    role: config.AssetRole,
    window: tuple[datetime.time, datetime.time] | None = None,
    dates: list[datetime.date] | None = None,
    resample_freq: str = "1h",
    save: bool = False,
):
    # Load data
    name = f"{role}_spread"
    path = BASE_FEATURES[name].path

    data = utils.io.load_filtered_parquet(
        path,
        time_window=window,
        dates_to_include=dates,
    )
    data.round(2)
    data = data * 100

    assert isinstance(data.index, pd.DatetimeIndex)

    # Group observations by intraday time bucket
    bucket = data.index.tz_localize(None).floor(resample_freq).time
    grouped = data.groupby(bucket, sort=True)

    times = []
    values = []

    for time, group in grouped:
        v = group.to_numpy().ravel()
        v = v[np.isfinite(v)]

        if len(v) > 0:
            times.append(time)
            values.append(v)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 4))

    ax.boxplot(
        values,
        positions=range(len(values)),
        widths=0.6,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": "black"},
        medianprops={
            "color": "black",
            # "linewidth": 1
        },
    )

    # x-axis
    ax.set_xlabel("Time")

    major_pos = [i for i, t in enumerate(times) if t.minute == 0]
    minor_pos = [i for i, t in enumerate(times) if t.minute != 0]

    ax.set_xticks(major_pos)
    ax.set_xticklabels([times[i].strftime("%H:%M") for i in major_pos])

    ax.set_xticks(minor_pos, minor=True)
    ax.tick_params(axis="x", which="major", length=6)
    ax.tick_params(axis="x", which="minor", length=3, labelbottom=False)

    # y-axis
    ax.set_ylabel("Spread (ticks)")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Figure
    format_spines(ax)

    if save:
        root = config.RES_FIG_DIR / ticker
        name = f"{role}_spread_bp.pdf"
        path = root / name
        fig.savefig(path)

    fig.tight_layout()
    plt.show()


# ==============================================================================
# Main
# ==============================================================================

if __name__ == "__main__":
    # LOB config
    ticker: config.FutTicker = "fbtp"
    levels = (1, 2)

    # Time settings
    min_time = datetime.time(9, 0, 0)
    max_time = datetime.time(19, 0, 0)
    window = (min_time, max_time)
    resample_freq = "30min"

    # Dates settings
    min_date = datetime.date(2022, 8, 1)
    max_date = datetime.date(2022, 8, 1)
    dates = [min_date + datetime.timedelta(days=i) for i in range((max_date - min_date).days + 1)]

    for role in get_args(config.AssetRole):
        spread_bp(ticker, role, window, resample_freq=resample_freq, save=True)
        # break

    # for role in get_args(config.AssetRole):
    #     spread_bp(ticker, role, window=None, dates=None, resample_freq="5min")
    #     break
