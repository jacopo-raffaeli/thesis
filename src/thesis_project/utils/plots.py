import datetime

from matplotlib.axes import Axes

from thesis_project import config
from thesis_project.utils.io import load_ctd_switch_dates, load_fut_rollover_dates


def _add_ctd_switch_dates(
    ax: Axes, ticker: config.FutTicker, min_date: datetime.date, max_date: datetime.date
):
    dates = load_ctd_switch_dates(ticker)
    labeled = False

    for date in dates:
        if min_date <= date <= max_date:
            label = "CTD Switch Date" if not labeled else "_nolegend_"
            labeled = True
            ax.axvline(date, linestyle="--", linewidth=0.5, color="black", label=label)  # type: ignore


def _add_fut_switch_dates(
    ax: Axes, ticker: config.FutTicker, min_date: datetime.date, max_date: datetime.date
):
    dates = load_fut_rollover_dates(ticker)
    labeled = False

    for date in dates:
        if min_date <= date <= max_date:
            label = f"{ticker.upper()} Switch Date" if not labeled else "_nolegend_"
            labeled = True
            ax.axvline(date, linestyle="--", linewidth=0.5, color="black", label=label)  # type: ignore
