import datetime
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from thesis_project import config as global_config
from thesis_project import utils
from thesis_project.dataset import features_temporal
from thesis_project.importance_xgb import (
    data_paths,
    registry,
    sampling,
    settings,
)

logger = logging.getLogger(__name__)


def get_sampling_window(config_obj: settings.AnalysisConfig) -> Tuple[str, str]:
    """
    Get valid sampling window

    # Args:
    - config_obj: Analysis configuration file

    # Return:
    - Tuple of 2 strings in the format hh:mm:ss
    """
    min_time = config_obj.min_time

    max_time = pd.Timedelta(config_obj.max_time)
    max_time = max_time - pd.Timedelta(config_obj.horizon, unit="seconds")
    max_time = str(max_time).split()[-1]

    return (min_time, max_time)


def get_feature_window(config_obj: settings.AnalysisConfig) -> Tuple[str, str]:
    """
    Get valid preprocessing window for features

    # Args:
    - config_obj: Analysis configuration file

    # Return:
    - Tuple of 2 strings in the format hh:mm:ss
    """
    lookback = get_lookback_buffer(config_obj.feature_transforms)
    min_time = pd.Timedelta(config_obj.min_time)
    min_time = min_time - pd.Timedelta(lookback, unit="seconds")
    min_time = str(min_time).split()[-1]

    max_time = pd.Timedelta(config_obj.max_time)
    max_time = max_time - pd.Timedelta(config_obj.horizon, unit="seconds")
    max_time = str(max_time).split()[-1]

    return (min_time, max_time)


def get_target_window(config_obj: settings.AnalysisConfig) -> Tuple[str, str]:
    """
    Get valid preprocessing window for target

    # Args:
    - config_obj: Analysis configuration file

    # Return:
    - Tuple of 2 strings in the format hh:mm:ss
    """
    lookback = get_lookback_buffer(config_obj.target_transform)
    min_time = pd.Timedelta(config_obj.min_time)
    min_time = min_time - pd.Timedelta(lookback, unit="seconds")
    min_time = str(min_time).split()[-1]

    max_time = config_obj.max_time

    return (min_time, max_time)


def get_lookback_buffer(transforms: settings.TransformSpec | List[settings.TransformSpec]) -> int:
    """
    Get the lookback necessary for a certain set of transforms

    # Args:
    - transforms: List or single object of type TransformSpec

    # Return
    - int representing the lookback in seconds
    """

    if isinstance(transforms, settings.TransformSpec):
        transforms = [transforms]

    max_lag = 0
    max_delta = 0
    max_window = 0

    for transform in transforms:
        if transform.lags:
            max_lag = max(max_lag, max(transform.lags))

        if transform.name == "delta":
            deltas = transform.params["deltas"]
            max_delta = max(deltas) if deltas is not None else 0

        if transform.name == "rolling":
            windows = transform.params["windows"]
            max_window = max(windows) if windows is not None else 0

    offset = max(max_delta, max_window) + max_lag

    return offset


def load_data(name: str, path: Path) -> pd.DataFrame:
    return utils.io.load_filtered_parquet(path).to_frame(name)


def build_transforms(
    transform_specs: List[settings.TransformSpec] | settings.TransformSpec, feature_name: str
) -> List[Tuple[Any, settings.TransformSpec]]:
    if isinstance(transform_specs, settings.TransformSpec):
        transform_specs = [transform_specs]

    transforms = []
    for spec in transform_specs:
        # Apply filters
        if spec.apply_to is not None and feature_name not in spec.apply_to:
            continue

        transform_cls = registry.TRANSFORM_REGISTRY[spec.name]
        transforms.append((transform_cls, spec))

    return transforms


def compute_market_transform(transform_cls, spec, df: pd.DataFrame, grouped) -> pd.DataFrame:
    name = df.columns[0]
    if spec.name == "ratio":
        transform = transform_cls(**spec.params)
        return pd.DataFrame(transform.compute(df[name], grouped[name], name), index=df.index)

    # Model inputs follow the order provided in the experiment settings.
    series = df[name]
    outputs = {}
    if spec.name == "delta":
        for delta in spec.params["deltas"]:
            outputs.update(transform_cls(deltas=delta).compute(series, grouped[name], name))
    else:
        for window in spec.params["windows"]:
            transform = transform_cls(windows=window, stats=spec.params["stats"])
            outputs.update(transform.compute(series, grouped[name], name))
    return pd.DataFrame(outputs, index=df.index)


def apply_lags(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    assert isinstance(df.index, pd.DatetimeIndex)
    grouped = df.groupby(df.index.normalize())

    blocks = []
    for lag in lags:
        lagged = grouped.shift(lag)
        lagged.columns = [f"{col}_lag_{lag}" for col in df.columns]
        blocks.append(lagged)

    return pd.concat(blocks, axis=1)


def preprocess_timestamps(
    config_obj: settings.AnalysisConfig, idx: pd.DatetimeIndex
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """
    Preprocess timestamp series. Filter days and time, sample subset.

    # Args:
    - config_obj: Analysis configuration object
    - idx: pd.DatetimeIndex to process

    # Return:
    - Sampled timestamps series
    """
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError("Index must be a pd.DatetimeIndex")

    min_time, max_time = get_sampling_window(config_obj)

    # Filter timestamp series
    start = datetime.time.fromisoformat(min_time)
    end = datetime.time.fromisoformat(max_time)
    idx_filtered = idx[(idx.time >= start) & (idx.time <= end)]
    excluded = utils.misc.get_dates_to_exclude(config_obj.ticker, config_obj.date_filters_offsets)
    idx_filtered = idx_filtered[~pd.Index(idx_filtered.date).isin(excluded)]

    # Sample timestamps
    idx_sampled = sampling.sample_timestamps(
        idx_filtered,
        strategy=config_obj.sampling_strategy,
        sampling_params=config_obj.sampling_params,
    )
    idx_sampled = idx_sampled.sort_values()
    dates_sampled = idx_sampled.normalize().unique()

    return idx_sampled, dates_sampled


def preprocess_target(
    config_obj: settings.AnalysisConfig,
    target_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Preprocess target:
    - Filter between valid time window
    - Group by day
    - Compute transform if enabled
    - Drop NaNs
    - Shift target by horizon

    # Args:
    - config_obj: Analysis configuration object
    - target_df: Single column dataframe

    # Return:
    - Preprocessed target dataframe
    """
    # Restrict target to valid preprocess window
    min_time, max_time = get_target_window(config_obj)
    target_df = target_df.between_time(min_time, max_time)

    # Group by day
    assert isinstance(target_df.index, pd.DatetimeIndex)
    target_idx_norm = target_df.index.normalize()
    grouped = target_df.groupby(target_idx_norm)

    # Compute target transform if enabled
    if not config_obj.use_base_target:
        columns = target_df.columns[0]
        transform, spec = build_transforms(config_obj.target_transform, columns)[0]
        target_df = compute_market_transform(transform, spec, target_df, grouped)
        assert isinstance(target_df.index, pd.DatetimeIndex)
        target_idx_norm = target_df.index.normalize()
        grouped = target_df.groupby(target_idx_norm)

    # Shift target
    target_shifted_df = grouped.shift(-config_obj.horizon)
    mask = target_shifted_df.notna().all(axis=1)
    target_shifted_df = target_shifted_df[mask]

    return target_shifted_df


def preprocess_market_feature(
    config_obj: settings.AnalysisConfig,
    feat_name: str,
    feat_path: Path,
    idx_sampled: pd.DatetimeIndex,
    dates_sampled: pd.DatetimeIndex,
) -> pd.DataFrame:
    min_time, max_time = map(datetime.time.fromisoformat, get_feature_window(config_obj))
    feat_df = utils.io.load_filtered_parquet(feat_path, time_window=(min_time, max_time)).to_frame(
        feat_name
    )

    # Filter for dates sampled
    assert isinstance(feat_df.index, pd.DatetimeIndex)
    feat_idx_norm = feat_df.index.normalize()
    mask = feat_idx_norm.isin(dates_sampled)
    feat_df = feat_df.loc[mask]
    feat_idx_norm = feat_idx_norm[mask]

    # Group by day
    grouped = feat_df.groupby(feat_idx_norm)
    transforms = build_transforms(config_obj.feature_transforms, feat_name)

    # Compute transforms
    derived_blocks = []
    for transform, spec in transforms:
        derived_df = compute_market_transform(transform, spec, feat_df, grouped)

        # Apply lags if any
        if spec.lags:
            derived_df = apply_lags(derived_df, spec.lags)

        derived_blocks.append(derived_df)

    if derived_blocks:
        derived_df = pd.concat(
            derived_blocks,
            axis=1,
        )

        if not feat_df.index.equals(derived_df.index):
            raise ValueError(
                f"Indexes of base and derived features do not match for feature '{feat_name}'"
            )

        feat_df = feat_df.join(derived_df)

    feat_df = feat_df.loc[idx_sampled]

    return feat_df


def preprocess_market_features(
    config_obj: settings.AnalysisConfig,
    idx_sampled: pd.DatetimeIndex,
    dates_sampled: pd.DatetimeIndex,
) -> pd.DataFrame:
    paths = data_paths.get_data_paths(config_obj.ticker)
    market_features = Parallel(
        n_jobs=config_obj.n_jobs_preprocessing,
        backend="loky",
        verbose=10,
    )(
        delayed(preprocess_market_feature)(
            config_obj=config_obj,
            feat_name=feat_name,
            feat_path=feat_path,
            idx_sampled=idx_sampled,
            dates_sampled=dates_sampled,
        )
        for feat_name, feat_path in paths.features.items()
    )

    market_features_df = pd.concat(
        market_features,
        axis=1,
    )

    return market_features_df


def preprocess_temporal_features(
    config_obj: settings.AnalysisConfig,
    idx_sampled: pd.DatetimeIndex,
    dates_sampled: pd.DatetimeIndex,
) -> pd.DataFrame:
    temporal_features_df = pd.concat(
        [
            features_temporal.compute_calendar_features(idx_sampled, config_obj.calendar_features),
            features_temporal.compute_calendar_features_enc(
                idx_sampled, config_obj.calendar_features_encoded
            ),
        ],
        axis=1,
    )

    # Event based features
    base_path = global_config.DATA_RAW_DIR / config_obj.ticker
    for name, metadata in config_obj.event_based_features.items():
        path = base_path / metadata["file"]
        column = metadata["column"]
        dates = pd.read_csv(path, parse_dates=[column])[column]

        for transform_key in metadata["transforms"]:
            transform = features_temporal.EVENT_BASED_FEATURES_REGISTRY[transform_key]
            temporal_features_df[f"{transform_key}_{name}"] = transform(idx_sampled, dates)

    # Daily event based features
    for name, metadata in config_obj.daily_event_based_features.items():
        for unit in metadata.get("units", []):
            temporal_features_df[f"{name}_{unit}"] = features_temporal.time_to_daily_event(
                idx_sampled,
                metadata["event_time"],
                metadata["event_tz"],
                unit,
            )

    return temporal_features_df


def preprocess_features(
    config_obj: settings.AnalysisConfig,
    idx_sampled: pd.DatetimeIndex,
    dates_sampled: pd.DatetimeIndex,
) -> pd.DataFrame:
    logger.info("Preprocessing market features")
    mrkt_df = preprocess_market_features(config_obj, idx_sampled, dates_sampled)
    logger.info("Market features preprocessed (%d, %d)", len(mrkt_df), len(mrkt_df.columns))
    logger.debug("List of market features:")
    for col in mrkt_df.columns:
        data = mrkt_df[col]
        n_data = len(data)
        n_nan = data.isna().sum(axis=0)
        perc_nan = data.isna().mean() * 100
        logger.debug("  - '%s': samples = %d, nans = %d (%.2f%%)", col, n_data, n_nan, perc_nan)

    logger.info("Preprocessing temporal features")
    temp_df = preprocess_temporal_features(config_obj, idx_sampled, dates_sampled)
    logger.info("Temporal features preprocessed (%d, %d)", len(temp_df), len(temp_df.columns))
    logger.debug("List of temporal features:")
    for col in temp_df.columns:
        data = temp_df[col]
        n_data = len(data)
        n_nan = data.isna().sum(axis=0)
        perc_nan = data.isna().mean() * 100
        logger.debug("  - '%s': samples = %d, nans = %d (%.2f%%)", col, n_data, n_nan, perc_nan)

    if not temp_df.index.equals(mrkt_df.index):
        raise ValueError("Indexes of market and temporal features dataframes do not match")

    feat_df = temp_df.join(mrkt_df)
    logger.info("Market and temporal features joined")

    return feat_df


def match_X_y(
    config_obj: settings.AnalysisConfig, X: pd.DataFrame, y: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not X.index.equals(y.index):
        raise ValueError("Indexes of features and target dataframes do not match")

    # Drop nans
    mask = y.notna().all(axis=1)
    if not config_obj.keep_features_nan:
        mask &= X.notna().all(axis=1)
    X = X[mask]
    y = y[mask]

    return X, y


def split_data(
    config_obj: settings.AnalysisConfig, X: pd.DataFrame, y: pd.DataFrame
) -> Dict[str, Dict[str, pd.DataFrame]]:
    idx = y.index
    assert isinstance(idx, pd.DatetimeIndex)
    idx_norm = idx.normalize()
    dates = idx_norm.unique()
    n_dates = len(dates)

    perc_train = config_obj.perc_train
    perc_val = config_obj.perc_val

    end_train = int(n_dates * perc_train)
    end_val = int(n_dates * (perc_train + perc_val))

    dates_train = dates[:end_train]
    dates_val = dates[end_train:end_val]
    dates_test = dates[end_val:]

    if len(dates_train) == 0:
        raise ValueError("Dates list for training is empty")
    if len(dates_val) == 0:
        raise ValueError("Dates list for validation is empty")
    if len(dates_test) == 0:
        raise ValueError("Dates list for testing is empty")

    mask_train = idx_norm.isin(dates_train)
    mask_val = idx_norm.isin(dates_val)
    mask_test = idx_norm.isin(dates_test)

    data_dict = {
        "train": {"features": X[mask_train], "target": y[mask_train]},
        "validation": {"features": X[mask_val], "target": y[mask_val]},
        "test": {"features": X[mask_test], "target": y[mask_test]},
    }

    return data_dict


def compute_bins(y: pd.Series, n_quantile: int):
    # Compute bins
    _, bins = pd.qcut(y, n_quantile, labels=False, retbins=True, duplicates="raise")

    # Extend bins
    bins[0] = -np.inf
    bins[-1] = np.inf

    return bins


def classify_target(y: pd.DataFrame, bins) -> pd.DataFrame:
    col = y.columns[0]
    y_cls = pd.cut(y[col], bins, labels=False, include_lowest=True, duplicates="raise")

    return pd.DataFrame({col: y_cls}, index=y.index)
