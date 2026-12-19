import datetime
import warnings
from pathlib import Path
from typing import Any, Literal, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch.unitroot import ADF, KPSS
from arch.unitroot.unitroot import kpss_crit, mackinnoncrit
from arch.utility.exceptions import InfeasibleTestException
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from tqdm.auto import tqdm

from thesis_project import config, utils
from thesis_project.dataset.data import feature_path
from thesis_project.utils.io import load_filtered_parquet

Trend = Literal["c", "ct"]
Confidence = Literal["1%", "5%", "10%"]


DEFAULT_TRENDS: list[Trend] = ["c", "ct"]
MIN_NOBS = 30


def adf(
    data: pd.Series,
    *,
    trend: Trend = "c",
) -> dict[str, Any]:
    """
    Run the Augmented Dickey-Fuller test.

    ## Args:
    * data: The data to test for a unit root
    * trend: The trend component to include in the test

    ## Returns:
    * results: dict of relevant ADF outputs
    """
    try:
        res = ADF(y=data, trend=trend, lags=None, method="bic")
        return {
            "nobs": res.nobs,
            "pvalue": res.pvalue,
            "lags": res.lags,
            "stat": res.stat,
            "critical_values": res.critical_values,
        }
    except InfeasibleTestException:
        return {
            "nobs": len(data),
            "pvalue": np.nan,
            "lags": np.nan,
            "stat": np.nan,
            "critical_values": np.nan,
        }


def kpss(
    data: pd.Series,
    *,
    trend: Trend = "c",
) -> dict[str, Any]:
    """
    Run the ADF test.

    ## Args:
    * data: The data to test for a unit root
    * trend: The trend component to include in the test

    ## Returns:
    * results: dict of relevant KPSS outputs
    """
    warnings.filterwarnings(
        "ignore",
        message="Lag selection has changed to use a data-dependent method.*",
        category=DeprecationWarning,
    )
    res = KPSS(y=data, trend=trend, lags=None)

    try:
        return {
            "nobs": res.nobs,
            "pvalue": res.pvalue,
            "lags": res.lags,
            "stat": res.stat,
            "critical_values": res.critical_values,
        }

    except InfeasibleTestException:
        return {
            "nobs": res.nobs,
            "pvalue": np.nan,
            "lags": np.nan,
            "stat": np.nan,
            "critical_values": np.nan,
        }


def adf_critical_values(
    *,
    nobs: int,
    trend: Trend,
) -> dict[Confidence, float]:
    """
    Return ADF MacKinnon critical values for a given sample size and trend.

    ## Args:
    * nobs: Number of observation
    * trend: The trend component to include in the test

    ## Returns:
    * crit_values: three critical values, for 1%, 5% and 10% cut-offs.
    """
    values = mackinnoncrit(
        num_unit_roots=1,
        regression=trend,
        nobs=nobs,
        dist_type="adf-t",
    )

    return {
        "1%": values[0],
        "5%": values[1],
        "10%": values[2],
    }


def kpss_critical_values(
    *,
    stat: float,
    trend: Trend,
) -> dict[Confidence, float]:
    """
    Return KPSS critical values for a given statistic and trend.

    ## Args:
    * stat:The KPSS test statistic.
    * trend: The trend component to include in the test

    ## Returns:
    * crit_values: three critical values, for 1%, 5% and 10% cut-offs.
    """
    _, values = kpss_crit(stat, trend)

    return {
        "1%": values[2],
        "5%": values[1],
        "10%": values[0],
    }


def critical_values(
    test: Literal["ADF", "KPSS"],
    *,
    nobs: int,
    stat: float,
    trend: Trend,
) -> dict[Confidence, float]:
    """
    Retrieve critical values for a previously computed test result.

    ## Args:
    * nobs: Number of observation
    * trend: The trend component to include in the test

    ## Returns:
    * crit_values: three critical values, for 1%, 5% and 10% cut-offs.
    """
    if test == "ADF":
        return adf_critical_values(nobs=nobs, trend=trend)

    if test == "KPSS":
        return kpss_critical_values(stat=stat, trend=trend)

    raise ValueError(f"Unknown test: {test}")


def split_daily(s: pd.Series) -> list[tuple[datetime.date, datetime.time, pd.Series]]:
    """
    Split a series into one observation window per day.

    ## Args:
    * s: Series to split

    ## Returns:
    * split: list of (date, time, series)
    """
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("Series index must be a DatetimeIndex.")

    s = s.copy()
    s.index = s.index.tz_localize(None)  # type: ignore
    normalized = utils.misc.naive_dates(s.index)  # type: ignore

    result = []

    for date, group in s.groupby(normalized):
        result.append((date.date(), group.index[0].time(), group))

    return result


def split_hourly(
    s: pd.Series,
) -> list[tuple[datetime.date, datetime.time, pd.Series]]:
    """
    Split a series into non-overlapping, one hour long windows.

    ## Args:
    * s: Series to split

    ## Returns:
    * split: list of (date, time, series)
    """
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("Series index must be a DatetimeIndex.")

    s = s.copy()
    s.index = s.index.tz_localize(None)  # type: ignore
    normalized = utils.misc.naive_dates(s.index)  # type: ignore

    result = []

    for date, group in s.groupby(normalized):
        min_hour = group.index.min().hour
        max_hour = group.index.max().hour

        for hour in range(min_hour, max_hour + 1):
            start = date + pd.Timedelta(hours=hour)
            end = start + pd.Timedelta(hours=1)

            window = group.between_time(
                start_time=start.time(),
                end_time=end.time(),
                inclusive="left",
            )

        if (
            len(window) > 0
            and window.index.min() <= start
            and window.index.max() >= end - pd.Timedelta(seconds=1)
        ):
            result.append((date.date(), start.time(), window))

    return result


def prepare_series(
    data: pd.Series,
    *,
    frequency: str,
) -> pd.Series:
    """
    Resample a window and prepare it for unit-root testing.

    Resampling uses the last available observation in each bin.
    Missing observations are interpolated forward in time.
    Remaining leading NaNs are removed.

    ## Args:
    * data: The data to prepare
    * frequency: Pandas valid resampling frequency

    # Returns:
    * data: Resampled and cleaned Series
    """
    data = data.resample(frequency).last()

    data = data.interpolate(
        method="time",
        limit_direction="forward",
    )

    data = data.dropna()

    return data


def run_tests(
    data: pd.Series,
    *,
    date: datetime.date,
    window_start: datetime.time,
    frequency: str,
    trends: list[Trend],
) -> list[dict[str, Any]]:
    """
    Run ADF and KPSS for one observation window.

    ## Args:
    * data: The data to test for a unit root
    * date: date the data belongs to
    * window_start: first timestamp of the time window to test
    * frequency: Pandas valid resampling frequency
    * trend: The trend component to include in the test

    ## Returns:
    * records: list of records of the tests
    """
    records = []

    for trend in trends:
        result = adf(data, trend=trend)

        records.append(
            {
                "date": date,
                "window_start": window_start,
                "frequency": frequency,
                "test": "ADF",
                "trend": trend,
                "nobs": result["nobs"],
                "lags": result["lags"],
                "stat": result["stat"],
                "pvalue": result["pvalue"],
            }
        )

        result = kpss(data, trend=trend)

        records.append(
            {
                "date": date,
                "window_start": window_start,
                "frequency": frequency,
                "test": "KPSS",
                "trend": trend,
                "lags": result["lags"],
                "nobs": result["nobs"],
                "stat": result["stat"],
                "pvalue": result["pvalue"],
            }
        )

    return records


def run_stationarity_tests(
    s: pd.Series,
    *,
    window: Literal["daily", "hourly"] = "daily",
    trends: list[Trend] = DEFAULT_TRENDS,
    frequencies: list[str],
) -> pd.DataFrame:
    """
    Run ADF and KPSS tests over daily or hourly windows.

    ## Args:
    *

    ## Returns:
    * records: DataFrame containing all test results.
    """
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("Series index must be a DatetimeIndex.")

    if window == "daily":
        windows = split_daily(s)
    elif window == "hourly":
        windows = split_hourly(s)
    else:
        raise ValueError(f"Unknown window type: {window}")

    records = []

    for frequency in tqdm(frequencies, desc="frequency"):
        for date, window_start, data in tqdm(windows, desc="date", leave=False):
            prepared = prepare_series(
                data,
                frequency=frequency,
            )

            if len(prepared) < MIN_NOBS:
                continue

            records.extend(
                run_tests(
                    prepared,
                    date=date,
                    window_start=window_start,
                    frequency=frequency,
                    trends=trends,
                )
            )

    return pd.DataFrame.from_records(records)


def save(
    results: pd.DataFrame,
    *,
    ticker: config.FutTicker,
    name: str,
    window: Literal["daily", "hourly"],
) -> None:
    """
    Save each combination to its own parquet file.

    ## Args:
    *

    ## Returns:
    *
    """
    required = {"frequency"}

    if not required.issubset(results.columns):
        raise ValueError(f"Missing columns: {required - set(results.columns)}")

    root = config.RES_EXP_DIR / ticker / "stationarity"

    for frequency, group in results.groupby(
        "frequency",
        sort=False,
    ):
        filename = f"{name}_stationarity_{window}_freq_{frequency}.parquet"
        path = root / filename

        path.parent.mkdir(parents=True, exist_ok=True)
        group.drop(columns=["frequency"]).to_parquet(path, index=False)


def load(
    *,
    ticker: config.FutTicker,
    name: str,
    window: Literal["daily", "hourly"],
    frequency: str,
) -> pd.DataFrame:
    """
    Load one frequency stationarity result.

    ## Args:
    *

    ## Returns:
    *
    """
    root = config.RES_EXP_DIR / ticker / "stationarity"
    filename = f"{name}_stationarity_{window}_freq_{frequency}.parquet"

    df = pd.read_parquet(root / filename)
    df = df.set_index(["date"])

    return df


def main(
    ticker: config.FutTicker,
    name: str,
    *,
    window: Literal["daily", "hourly"],
    frequencies: list[str],
    dates_to_exclude: list[datetime.date],
):
    s = load_filtered_parquet(
        feature_path(name, ticker),
        dates_to_exclude=dates_to_exclude,
    )

    results = run_stationarity_tests(s, window=window, frequencies=frequencies)

    save(
        results,
        ticker=ticker,
        name=name,
        window=window,
    )


Window = Literal["daily", "hourly"]
OUTCOMES = ("Stationary", "Nonstationary", "Conflicting", "Inconclusive")
OUTCOME_COLORS = {
    "Stationary": "tab:green",
    "Nonstationary": "tab:red",
    "Conflicting": "yellow",
    "Inconclusive": "grey",
}


def _frequency_sort_key(frequency: str) -> float:
    return pd.Timedelta(frequency).total_seconds()


def load_results(
    *,
    ticker: config.FutTicker,
    name: str,
    window: Window,
    frequencies: Sequence[str],
) -> pd.DataFrame:
    """Load the exact files saved by the stationarity experiment script."""
    frames = []
    for frequency in frequencies:
        df = load(
            ticker=ticker,
            name=name,
            window=window,
            frequency=frequency,
        )
        df = df.reset_index()
        df["frequency"] = frequency
        frames.append(df)
    if not frames:
        raise ValueError("No frequencies supplied")
    return pd.concat(frames, ignore_index=True)


def classify_results(results: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Pair ADF/KPSS tests on identical windows and classify joint outcomes.

    Classification considers both p-values jointly.
    ADF H0: unit root.
    KPSS H0: level/trend stationarity.
    Missing values are marked Missing.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    keys = ["date", "window_start", "frequency", "trend"]
    required = set(keys + ["test", "pvalue", "stat", "nobs"])
    missing = required - set(results.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = results.copy()
    if df.duplicated(keys + ["test"]).any():
        raise ValueError("Duplicate results for a date, window, frequency, trend, test")
    unknown = set(df["test"].dropna().unique()) - {"ADF", "KPSS"}
    if unknown:
        raise ValueError(f"Unknown tests: {sorted(unknown)}")

    fields = ["pvalue", "stat", "nobs"]
    if "lags" in df.columns:
        fields.append("lags")
    parts = []
    for test in ("ADF", "KPSS"):
        part = df.loc[df["test"].eq(test), keys + fields].copy()
        part = part.rename(columns={k: f"{test.lower()}_{k}" for k in fields})
        parts.append(part)
    # Outer join makes unpaired tests explicit rather than silently dropping them.
    paired = parts[0].merge(parts[1], on=keys, how="outer", validate="one_to_one")
    paired["date"] = pd.to_datetime(paired["date"]).dt.normalize()
    paired["timestamp"] = pd.to_datetime(
        paired["date"].dt.strftime("%Y-%m-%d") + " " + paired["window_start"].astype(str)
    )
    paired["adf_pvalue"] = pd.to_numeric(paired["adf_pvalue"], errors="coerce")
    paired["kpss_pvalue"] = pd.to_numeric(paired["kpss_pvalue"], errors="coerce")
    a = paired["adf_pvalue"]
    k = paired["kpss_pvalue"]
    valid = a.notna() & k.notna() & np.isfinite(a) & np.isfinite(k)
    paired["outcome"] = np.select(
        [
            valid & a.le(alpha) & k.gt(alpha),
            valid & a.gt(alpha) & k.le(alpha),
            valid & a.le(alpha) & k.le(alpha),
            valid & a.gt(alpha) & k.gt(alpha),
        ],
        OUTCOMES,
        default="Missing",
    )
    paired["hour"] = paired["timestamp"].dt.hour
    return paired.sort_values(["timestamp", "frequency", "trend"]).reset_index(drop=True)


def summarize_results(classified: pd.DataFrame, *, by_hour: bool = False) -> pd.DataFrame:
    """One row per configuration; proportions use only paired, valid tests."""
    keys = ["trend", "frequency"] + (["hour"] if by_hour else [])
    df = classified.copy()
    rows = []
    for label, group in df.groupby(keys, sort=False, dropna=False):
        if not isinstance(label, tuple):
            label = (label,)
        row = dict(zip(keys, label))
        valid = group.loc[group["outcome"].isin(OUTCOMES)]
        row["n_total"] = len(group)
        row["n_valid"] = len(valid)
        row["n_missing"] = len(group) - len(valid)
        counts = valid["outcome"].value_counts()
        for outcome in OUTCOMES:
            row[f"n_{outcome.lower()}"] = int(counts.get(outcome, 0))
            row[f"pct_{outcome.lower()}"] = (
                100 * counts.get(outcome, 0) / len(valid) if len(valid) else np.nan
            )
        rows.append(row)
    output = pd.DataFrame(rows)
    if not output.empty:
        output["_order"] = output["frequency"].map(_frequency_sort_key)
        output = output.sort_values(["trend", "_order"] + (["hour"] if by_hour else []))
        output = output.drop(columns="_order").reset_index(drop=True)
    return output


def individual_test_summary(classified: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Legacy-style ADF and KPSS acceptance/rejection rates, as numerical percentages."""
    rows = []
    for (trend, frequency), group in classified.groupby(["trend", "frequency"]):
        adf = group["adf_pvalue"].dropna()
        kpss = group["kpss_pvalue"].dropna()
        rows.append(
            {
                "trend": trend,
                "frequency": frequency,
                "n_adf": len(adf),
                "n_kpss": len(kpss),
                "pct_adf_reject_unit_root": 100 * adf.le(alpha).mean() if len(adf) else np.nan,
                "pct_kpss_not_reject_stationarity": 100 * kpss.gt(alpha).mean()
                if len(kpss)
                else np.nan,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["trend", "frequency"],
            key=lambda col: col.map(_frequency_sort_key) if col.name == "frequency" else col,
        )
        .reset_index(drop=True)
    )


def _frequencies(df: pd.DataFrame) -> list[str]:
    return sorted(df["frequency"].dropna().unique(), key=_frequency_sort_key)


def _axes_grid(n: int, ncols: int = 3, width: float = 4.3, height: float = 2.8):
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * width, nrows * height), squeeze=False)
    axes = axs.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def _finish(fig, out: Path | None):
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_pvalue_distributions(classified: pd.DataFrame, trend: str, *, out: Path | None = None):
    data = classified.loc[classified["trend"].eq(trend)]
    freqs = _frequencies(data)
    fig, axes = _axes_grid(len(freqs))
    bins = np.linspace(0, 1, 51)
    for frequency, ax in zip(freqs, axes):
        group = data.loc[data["frequency"].eq(frequency)]
        for test, color in (("adf", "#4773a5"), ("kpss", "#d59a48")):
            values = group[f"{test}_pvalue"].dropna().to_numpy()
            if len(values):
                ax.hist(
                    values,
                    bins=bins,
                    weights=np.full(len(values), 100 / len(values)),
                    alpha=0.5,
                    label=test.upper(),
                    color=color,
                )
        ax.axvline(0.05, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(frequency)
        ax.set_xlim(0, 1)
        ax.set_xlabel("p-value")
        ax.set_ylabel("Share of windows (%)")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle(f"ADF / KPSS p-value distributions ({trend})")
    fig.tight_layout()
    return _finish(fig, out)


def plot_pvalue_timeseries(
    classified: pd.DataFrame,
    trend: str,
    *,
    out: Path | None = None,
    hourly_aggregation: Literal["daily_median", "raw"] = "daily_median",
):
    """Adapted time-series grid. Hourly results can be reduced to daily medians for clarity."""
    data = classified.loc[classified["trend"].eq(trend)]
    freqs = _frequencies(data)
    fig, axes = _axes_grid(len(freqs))
    is_hourly = data.duplicated(["date", "frequency"]).any()
    for frequency, ax in zip(freqs, axes):
        group = data.loc[data["frequency"].eq(frequency)].sort_values("timestamp")
        if is_hourly and hourly_aggregation == "daily_median":
            group = group.groupby("date", as_index=False)[["adf_pvalue", "kpss_pvalue"]].median()
            x = group["date"]
        else:
            x = group["timestamp"]
        ax.plot(x, group["adf_pvalue"], lw=0.65, alpha=0.85, label="ADF")
        ax.plot(x, group["kpss_pvalue"], lw=0.65, alpha=0.85, label="KPSS")
        ax.axhline(0.05, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(frequency)
        ax.set_xlabel("Date")
        ax.set_ylabel("p-value")
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    suffix = (
        " (daily medians of hourly tests)"
        if is_hourly and hourly_aggregation == "daily_median"
        else ""
    )
    fig.suptitle(f"ADF / KPSS p-values over time ({trend}){suffix}")
    fig.tight_layout()
    return _finish(fig, out)


def plot_frequency_sensitivity(summary: pd.DataFrame, *, out: Path | None = None):
    """100% stacked bars by frequency, with separate panels for c and ct."""
    if "hour" in summary.columns:
        raise ValueError("Pass overall summary, not hourly summary")
    trends = list(summary["trend"].unique())
    fig, axes = plt.subplots(
        1, len(trends), figsize=(max(6, 5.5 * len(trends)), 4.2), squeeze=False
    )
    for ax, trend in zip(axes.ravel(), trends):
        group = summary.loc[summary["trend"].eq(trend)].copy()
        group = group.sort_values("frequency", key=lambda s: s.map(_frequency_sort_key))
        bottom = np.zeros(len(group))
        for outcome in OUTCOMES:
            values = group[f"pct_{outcome.lower()}"].fillna(0).to_numpy()
            ax.bar(
                group["frequency"],
                values,
                bottom=bottom,
                color=OUTCOME_COLORS[outcome],
                label=outcome,
                width=0.75,
            )
            bottom += values
        ax.set_title(f"Trend: {trend}")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of valid windows (%)")
        ax.tick_params(axis="x", rotation=45)
    fig.legend(
        handles=[Patch(facecolor=OUTCOME_COLORS[k], label=k) for k in OUTCOMES],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.21)
    return _finish(fig, out)


def plot_hourly_profile(
    hourly_summary: pd.DataFrame, *, trend: str, frequency: str, out: Path | None = None
):
    """New intraday stacked bar chart from hourly stationarity windows."""
    data = hourly_summary.loc[
        hourly_summary["trend"].eq(trend) & hourly_summary["frequency"].eq(frequency)
    ].sort_values("hour")
    if data.empty:
        raise ValueError(f"No hourly data for {trend=}, {frequency=}")
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(data))
    for outcome in OUTCOMES:
        values = data[f"pct_{outcome.lower()}"].fillna(0).to_numpy()
        ax.bar(
            data["hour"],
            values,
            bottom=bottom,
            color=OUTCOME_COLORS[outcome],
            width=0.7,
            label=outcome,
        )
        bottom += values
    ax.set(
        ylim=(0, 100),
        xlabel="Hour (window start)",
        ylabel="Share of valid windows (%)",
        title=f"Intraday stationarity outcomes ({trend}, {frequency})",
    )
    ax.set_xticks(data["hour"])
    ax.legend(ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    return _finish(fig, out)


def plot_temporal_heatmap(
    classified: pd.DataFrame, *, trend: str, hour: int | None = None, out: Path | None = None
):
    """Day × frequency categorical heatmap. For hourly results, choose one hour."""
    data = classified.loc[classified["trend"].eq(trend)].copy()
    if hour is not None:
        data = data.loc[data["hour"].eq(hour)]
    if data.duplicated(["date", "frequency"]).any():
        raise ValueError("Multiple windows per day/frequency. Specify hour for hourly results.")
    freqs = _frequencies(data)
    days = sorted(data["date"].unique())
    if not days or not freqs:
        raise ValueError("No observations available for heatmap")
    category_codes = {x: i for i, x in enumerate(OUTCOMES)}
    grid = np.full((len(freqs), len(days)), np.nan)
    day_to_col = {d: i for i, d in enumerate(days)}
    freq_to_row = {freq: i for i, freq in enumerate(freqs)}
    for row in data.itertuples(index=False):
        if row.outcome in category_codes:
            grid[freq_to_row[row.frequency], day_to_col[row.date]] = category_codes[row.outcome]  # type: ignore
    cmap = ListedColormap([OUTCOME_COLORS[x] for x in OUTCOMES])
    cmap.set_bad("white")
    norm = BoundaryNorm(np.arange(-0.5, len(OUTCOMES) + 0.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=(12, max(2.8, 0.55 * len(freqs) + 1.4)))
    ax.imshow(grid, aspect="auto", interpolation="none", cmap=cmap, norm=norm)
    ax.set_yticks(range(len(freqs)), freqs)
    positions = np.linspace(0, len(days) - 1, min(8, len(days)), dtype=int)
    ax.set_xticks(
        positions, [pd.Timestamp(days[i]).strftime("%Y-%m") for i in positions], rotation=35
    )
    ax.set(
        xlabel="Trading date",
        ylabel="Sampling frequency",
        title=f"Stationarity outcomes ({trend})" + (f", {hour:02d}:00" if hour is not None else ""),
    )
    ax.legend(
        handles=[Patch(facecolor=OUTCOME_COLORS[x], label=x) for x in OUTCOMES],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout()
    return _finish(fig, out)


def export_tables(
    classified: pd.DataFrame, output_dir: Path, *, alpha: float = 0.05
) -> dict[str, pd.DataFrame]:
    """Export joint, individual and intraday summaries to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "joint_summary": summarize_results(classified),
        "individual_tests": individual_test_summary(classified, alpha=alpha),
        "hourly_summary": summarize_results(classified, by_hour=True),
    }
    for filename, frame in tables.items():
        frame.to_csv(output_dir / f"{filename}.csv", index=False)
    return tables
