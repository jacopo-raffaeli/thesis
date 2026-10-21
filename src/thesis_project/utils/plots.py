import pandas as pd
from matplotlib.axes import Axes

from thesis_project import config
from thesis_project.utils.io import load_ctd_switch_dates, load_fut_rollover_dates

SWITCH_DATES = {
    "linestyle": "--",
    "linewidth": 0.3,
    "color": "black",
    "zorder": 1,
}


def add_ctd_switch_dates(ax: Axes, ticker: config.FutTicker, index: pd.DatetimeIndex):
    dates = load_ctd_switch_dates(ticker)
    labeled = False
    min_date = index.min().date()
    max_date = index.max().date()
    for date in dates:
        if min_date <= date <= max_date:
            label = "CTD Switch Date" if not labeled else "_nolegend_"
            labeled = True
            ax.axvline(date, label=label, **SWITCH_DATES)  # type: ignore


def add_fut_switch_dates(ax: Axes, ticker: config.FutTicker, index: pd.DatetimeIndex):
    dates = load_fut_rollover_dates(ticker)
    labeled = False
    min_date = index.min().date()
    max_date = index.max().date()
    for date in dates:
        if min_date <= date <= max_date:
            label = f"{ticker.upper()} Switch Date" if not labeled else "_nolegend_"
            labeled = True
            ax.axvline(date, label=label, **SWITCH_DATES)  # type: ignore


def format_ax(ax: Axes):
    format_legend(ax)
    format_spines(ax)


def format_legend(ax: Axes):
    ax.legend(**config.PLT_LEGEND)


def format_spines(ax: Axes):
    ax.spines[["top", "right"]].set_visible(False)
