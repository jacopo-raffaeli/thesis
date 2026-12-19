"""Data loading and preprocessing functions for feature engineering analysis."""

import datetime
import logging
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from thesis_project import config, utils
from thesis_project.dataset.features_transforms import Delta, Ratio, Rolling
from thesis_project.importance_mi.settings import AnalysisConfig

logger = logging.getLogger(__name__)


def preprocess_series(
    data_dict: Dict[str, Path],
    ticker: config.FutTicker,
    transform_configs: Dict[str, Dict],
    min_time: str = "09:00:00",
    max_time: str = "17:00:00",
    drop_base: bool = False,
    date_filters_offsets: dict[config.DateType, tuple[int, int] | None] | None = None,
) -> pd.DataFrame:
    """Apply transforms, filters, and feature engineering to series data."""
    start = datetime.time.fromisoformat(min_time)
    end = datetime.time.fromisoformat(max_time)
    columns = list(data_dict)

    # Determine buffer from rolling windows in transforms
    buffer_seconds = 0
    for transform_name, params in transform_configs.items():
        if transform_name == "delta" and "time_deltas" in params:
            buffer_seconds = max(buffer_seconds, max(params["time_deltas"]))
        elif transform_name == "rolling" and "windows" in params:
            buffer_seconds = max(buffer_seconds, max(params["windows"]))

    window = (utils.misc.sub_seconds_to_time(start, buffer_seconds), end)
    excluded = utils.misc.get_dates_to_exclude(ticker, date_filters_offsets or {})
    df = pd.concat(
        [
            utils.io.load_filtered_parquet(
                path, time_window=window, dates_to_exclude=excluded
            ).rename(name)
            for name, path in data_dict.items()
        ],
        axis=1,
        join="outer",
    ).sort_index()

    # Compute session grouping once
    assert isinstance(df.index, pd.DatetimeIndex)
    sessions = utils.misc.naive_dates(df.index)
    grouped_by_session = df.groupby(sessions)

    # Retain the experiment's configured column and window order.
    deltas = transform_configs.get("delta", {}).get("time_deltas", [])
    rolling = transform_configs.get("rolling", {})
    stats = rolling.get("stats", ["mean", "std"])
    derived = {}
    for name in columns:
        for delta in deltas:
            derived.update(Delta(deltas=delta).compute(df[name], grouped_by_session[name], name))
    for name in columns:
        for window in rolling.get("windows", []):
            transform = Rolling(windows=window, stats=stats)
            derived.update(transform.compute(df[name], grouped_by_session[name], name))

    blocks = [df, pd.DataFrame(derived, index=df.index)]
    references = transform_configs.get("ratio", {}).get("references", [])
    if references:
        names = {"day_start": "day", "hour_start": "hour"}
        transform = Ratio(references=[names[reference] for reference in references])
        ratios = {}
        for name in columns:
            values = transform.compute(df[name], grouped_by_session[name], name)
            for reference in references:
                ratios[f"{name}_ratio_{reference}"] = values[f"{name}_{names[reference]}_ratio"]
        blocks.append(pd.DataFrame(ratios, index=df.index))
    df = pd.concat(blocks, axis=1)
    df = df.between_time(start, end)

    if drop_base:
        logger.info("Dropping base columns: %s", columns)
        df = df.drop(columns=columns, errors="ignore")

    return df


def prepare_analysis_data(
    config_obj: AnalysisConfig,
    ticker: config.FutTicker,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare targets and features DataFrames for analysis."""
    from thesis_project.importance_mi.data_paths import get_data_paths

    # Get data paths for the ticker
    data_paths = get_data_paths(ticker)

    # Preprocess targets with target-specific transforms
    print()
    logger.info("Preprocessing target data")
    targets_df = preprocess_series(
        data_paths.targets,
        ticker,
        transform_configs=config_obj.target_transforms,
        min_time=config_obj.min_time,
        max_time=config_obj.max_time,
        drop_base=config_obj.drop_base_targets,
        date_filters_offsets=config_obj.date_filters_offsets,
    )
    logger.info("Preprocessing target data completed, data shape: %s", targets_df.shape)

    # Preprocess features with feature-specific transforms
    print()
    logger.info("Preprocessing feature data")
    features_df = preprocess_series(
        data_paths.features,
        ticker,
        transform_configs=config_obj.feature_transforms,
        min_time=config_obj.min_time,
        max_time=config_obj.max_time,
        drop_base=config_obj.drop_base_features,
        date_filters_offsets=config_obj.date_filters_offsets,
    )
    logger.info("Preprocessing feature data completed, data shape: %s", features_df.shape)

    return targets_df, features_df
