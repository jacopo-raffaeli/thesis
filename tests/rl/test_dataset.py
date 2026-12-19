from datetime import time

import pandas as pd
import pytest

from thesis_project.dataset.features_market import FeatureSpec, validate_feature_specs
from thesis_project.dataset.features_transforms import Identity
from thesis_project.utils.checks import check_s, check_sampling_freq
from thesis_project.utils.io import load_filtered_parquet


def test_validate_feature_specs_duplicate_base():
    specs = [
        FeatureSpec("basis", [Identity()]),
        FeatureSpec("basis", [Identity()]),
    ]

    with pytest.raises(ValueError):
        validate_feature_specs(specs)


def test_load_filtered_parquet(tmp_path):
    indexes = [
        pd.date_range(day + " 08:59:59", periods=5, freq="1s", tz="Europe/Rome")
        for day in ("2024-01-01", "2024-01-02")
    ]
    frame = pd.DataFrame({"value": range(10)}, index=indexes[0].append(indexes[1]))
    frame.index.name = "timestamp"
    path = tmp_path / "series.parquet"
    frame.to_parquet(path)
    actual = load_filtered_parquet(
        path,
        time_window=(time(9), time(9, 0, 2)),
        dates_to_exclude=[indexes[1][0].date()],
    )
    pd.testing.assert_series_equal(actual, frame["value"].iloc[1:4], check_freq=False)


def test_validate_series_ok():
    s = pd.Series(
        [1, 2, 3],
        index=pd.date_range(
            "2024-01-01",
            periods=3,
            freq="1s",
        ),
    )

    check_s(s)


def test_validate_series_duplicate_index():
    idx = pd.DatetimeIndex(
        [
            "2024-01-01",
            "2024-01-01",
        ]
    )

    s = pd.Series([1, 2], index=idx)

    with pytest.raises(ValueError):
        check_s(s)


def test_validate_series_nan_index():
    idx = pd.DatetimeIndex(
        [
            "2024-01-01",
            pd.NaT,
        ]
    )

    s = pd.Series([1, 2], index=idx)

    with pytest.raises(ValueError):
        check_s(s)


def test_validate_grouped_ok():
    s = pd.Series(
        range(5),
        index=pd.date_range(
            "2024-01-01 09:00:00",
            periods=5,
            freq="1s",
        ),
    )

    # Should not raise
    check_sampling_freq(s.index)


def test_validate_grouped_gap():
    idx = pd.DatetimeIndex(
        [
            "2024-01-01 09:00:00",
            "2024-01-01 09:00:01",
            "2024-01-01 09:00:03",  # missing 09:00:02
            "2024-01-01 09:00:04",
        ]
    )

    s = pd.Series(range(len(idx)), index=idx)

    with pytest.raises(ValueError, match="invalid interval"):
        check_sampling_freq(s.index)
