import numpy as np
import pandas as pd
import pytest

from thesis_project.dataset.features_transforms import (
    Delta,
    Identity,
    Ratio,
    Rolling,
)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def sample_series() -> pd.Series:
    idx = pd.date_range(
        "2024-01-01 09:00:00",
        periods=10,
        freq="1min",
    )

    s = pd.Series(
        np.arange(10, dtype=float),
        index=idx,
        name="basis",
    )

    return s


def grouped(series: pd.Series):
    return series.groupby(pd.Grouper(freq="D"))


# ---------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------


def test_identity_default():
    t = Identity()

    assert t.lags == []
    assert t.keep_original
    assert not t.has_lags


def test_single_lag_becomes_list():
    t = Identity(lags=60)

    assert t.lags == [60]


def test_lags_are_sorted():
    t = Identity(lags=[300, 60])

    assert t.lags == [60, 300]


def test_duplicate_lags_raise():
    with pytest.raises(ValueError):
        Identity(lags=[60, 60])


def test_negative_lag_raises():
    with pytest.raises(ValueError):
        Identity(lags=[-1])


def test_keep_original_false_without_lags_raises():
    with pytest.raises(ValueError):
        Identity(
            keep_original=False,
            lags=[],
        )


# ---------------------------------------------------------------------
# Delta validation
# ---------------------------------------------------------------------


def test_delta_requires_positive_values():
    with pytest.raises(ValueError):
        Delta(deltas=0)


def test_delta_requires_non_empty():
    with pytest.raises(ValueError):
        Delta(deltas=[])


def test_delta_sorts_values():
    t = Delta(deltas=[300, 60])

    assert t.deltas == [60, 300]


# ---------------------------------------------------------------------
# Rolling validation
# ---------------------------------------------------------------------


def test_invalid_stat():
    with pytest.raises(ValueError):
        Rolling(
            stats=["median"],
            windows=[60],
        )


def test_invalid_window():
    with pytest.raises(ValueError):
        Rolling(
            stats=["mean"],
            windows=[0],
        )


# ---------------------------------------------------------------------
# Ratio validation
# ---------------------------------------------------------------------


def test_invalid_reference():
    with pytest.raises(ValueError):
        Ratio(references=["week"])


# ---------------------------------------------------------------------
# Feature counting
# ---------------------------------------------------------------------


def test_outputs_without_lags():
    t = Delta(deltas=[60, 120])

    assert t.n_base_outputs == 2
    assert t.n_outputs == 2


def test_outputs_with_lags():
    t = Delta(
        deltas=[60, 120],
        lags=[30, 60],
    )

    # 2 deltas × (original + 2 lags)
    assert t.n_outputs == 6


def test_outputs_only_lagged():
    t = Delta(
        deltas=[60],
        keep_original=False,
        lags=[60, 120],
    )

    assert t.n_outputs == 2


# ---------------------------------------------------------------------
# Identity transform
# ---------------------------------------------------------------------


def test_identity_compute():
    s = sample_series()
    base_id = "basis"

    out = Identity().compute(
        s,
        grouped(s),
        base_id,
    )

    assert list(out.keys()) == ["basis"]

    pd.testing.assert_series_equal(
        out["basis"],
        s,
    )


# ---------------------------------------------------------------------
# Delta transform
# ---------------------------------------------------------------------


def test_delta_compute():
    s = sample_series()
    base_id = "basis"

    out = Delta(deltas=1).compute(s, grouped(s), base_id)

    expected = grouped(s).diff(1)

    pd.testing.assert_series_equal(
        out["basis_delta_1s"],
        expected,
    )


# ---------------------------------------------------------------------
# Rolling transform
# ---------------------------------------------------------------------


def test_rolling_compute_mean():
    s = sample_series()
    base_id = "basis"

    out = Rolling(
        stats="mean",
        windows=3,
    ).compute(
        s,
        grouped(s),
        base_id,
    )

    assert "basis_roll_mean_3s" in out
    assert len(out["basis_roll_mean_3s"]) == len(s)


# ---------------------------------------------------------------------
# Ratio transform
# ---------------------------------------------------------------------


def test_day_ratio():
    s = sample_series() + 1
    base_id = "basis"

    out = Ratio(
        references="day",
    ).compute(
        s,
        grouped(s),
        base_id,
    )

    ratio = out["basis_day_ratio"]

    assert ratio.iloc[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------
# Lags
# ---------------------------------------------------------------------


def test_apply_lags():
    s = sample_series()
    g = grouped(s)

    t = Identity(lags=[1])

    lagged = t._apply_lags(
        s,
        g,
        "basis",
    )

    expected = grouped(s).shift(1)

    pd.testing.assert_series_equal(
        lagged["basis_lag_1s"],
        expected,
    )


def test_apply_lags_without_lags_raises():
    s = sample_series()
    g = grouped(s)

    with pytest.raises(ValueError):
        Identity()._apply_lags(
            s,
            g,
            "basis",
        )


# ---------------------------------------------------------------------
# Full transform()
# ---------------------------------------------------------------------


def test_transform_returns_original_and_lags():
    s = sample_series()
    base_id = "basis"

    t = Identity(lags=[1])

    out = t.transform(
        s,
        grouped(s),
        base_id,
    )

    assert set(out.keys()) == {
        "basis",
        "basis_lag_1s",
    }


def test_transform_only_lags():
    s = sample_series()
    base_id = "basis"

    t = Identity(
        keep_original=False,
        lags=[1],
    )

    out = t.transform(
        s,
        grouped(s),
        base_id,
    )

    assert set(out.keys()) == {
        "basis_lag_1s",
    }


# ---------------------------------------------------------------------
# Output counts
# ---------------------------------------------------------------------


def test_identity_output_counts():
    transform = Identity()

    assert transform.n_base_outputs == 1
    assert transform.n_outputs == 1


def test_delta_output_counts():
    transform = Delta(
        deltas=[60, 120],
        lags=[60, 180],
    )

    assert transform.n_base_outputs == 2
    assert transform.n_outputs == 6


def test_rolling_output_counts():
    transform = Rolling(
        stats=["mean", "std"],
        windows=[60, 120],
    )

    assert transform.n_base_outputs == 4
    assert transform.n_outputs == 4


def test_ratio_output_counts():
    transform = Ratio(
        references=["day", "hour"],
        lags=60,
        keep_original=False,
    )

    assert transform.n_base_outputs == 2
    assert transform.n_outputs == 2


# ---------------------------------------------------------------------
# Output names
# ---------------------------------------------------------------------


def test_identity_output_names():
    transform = Identity()

    assert transform.base_output_names("basis") == [
        "basis",
    ]

    assert transform.output_names("basis") == [
        "basis",
    ]


def test_identity_output_names_with_lags():
    transform = Identity(
        lags=[60, 120],
    )

    assert transform.output_names("basis") == [
        "basis",
        "basis_lag_60s",
        "basis_lag_120s",
    ]


def test_delta_output_names():
    transform = Delta(
        deltas=[60, 120],
    )

    assert transform.base_output_names("basis") == [
        "basis_delta_60s",
        "basis_delta_120s",
    ]


def test_delta_output_names_with_lags():
    transform = Delta(
        deltas=60,
        lags=[60, 120],
    )

    assert transform.output_names("basis") == [
        "basis_delta_60s",
        "basis_delta_60s_lag_60s",
        "basis_delta_60s_lag_120s",
    ]


def test_delta_output_names_without_original():
    transform = Delta(
        deltas=60,
        lags=[60, 120],
        keep_original=False,
    )

    assert transform.output_names("basis") == [
        "basis_delta_60s_lag_60s",
        "basis_delta_60s_lag_120s",
    ]


def test_rolling_output_names():
    transform = Rolling(
        stats=["mean", "std"],
        windows=[60],
    )

    assert transform.base_output_names("obi") == [
        "obi_roll_mean_60s",
        "obi_roll_std_60s",
    ]


def test_ratio_output_names():
    transform = Ratio(
        references=["day", "hour"],
    )

    assert transform.base_output_names("price") == [
        "price_day_ratio",
        "price_hour_ratio",
    ]


# ---------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------


def test_has_lags_false():
    assert not Identity().has_lags


def test_has_lags_true():
    assert Identity(lags=60).has_lags


def test_keep_original_affects_output_names():
    t1 = Identity(lags=60)

    t2 = Identity(
        lags=60,
        keep_original=False,
    )

    assert t1.output_names("basis") == [
        "basis",
        "basis_lag_60s",
    ]

    assert t2.output_names("basis") == [
        "basis_lag_60s",
    ]


def test_identity_max_lookback():
    transform = Identity()

    assert transform.max_lookback == 0


def test_identity_max_lookback_with_lags():
    transform = Identity(lags=[60, 120])

    # Lags do not affect lookback
    assert transform.max_lookback == 0


def test_delta_max_lookback_single():
    transform = Delta(deltas=60)

    assert transform.max_lookback == 60


def test_delta_max_lookback_multiple():
    transform = Delta(deltas=[30, 60, 180])

    assert transform.max_lookback == 180


def test_rolling_max_lookback_single():
    transform = Rolling(
        stats="mean",
        windows=120,
    )

    assert transform.max_lookback == 120


def test_rolling_max_lookback_multiple():
    transform = Rolling(
        stats=["mean", "std"],
        windows=[30, 60, 300],
    )

    assert transform.max_lookback == 300


def test_ratio_max_lookback_day():
    transform = Ratio(references="day")

    assert transform.max_lookback == 0


def test_ratio_max_lookback_hour():
    transform = Ratio(references="hour")

    assert transform.max_lookback == 0


def test_lags_do_not_change_max_lookback():
    transform = Rolling(
        stats="mean",
        windows=120,
        lags=[60, 300],
    )

    assert transform.max_lookback == 120
