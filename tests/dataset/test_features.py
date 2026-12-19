import pytest

from thesis_project.dataset.features_market import FeatureSpec
from thesis_project.dataset.features_transforms import (
    Delta,
    Identity,
    Ratio,
    Rolling,
)


def test_feature_spec_requires_existing_base():
    with pytest.raises(ValueError):
        FeatureSpec(
            base_id="not_existing",
            transforms=[Identity()],
        )


def test_feature_spec_requires_at_least_one_transform():
    with pytest.raises(ValueError):
        FeatureSpec(
            base_id="basis",
            transforms=[],
        )


def test_n_outputs():
    feature = FeatureSpec(
        base_id="basis",
        transforms=[
            Identity(lags=60),
            Delta(
                deltas=[60],
                lags=[60, 120],
            ),
        ],
    )

    # Identity: basis + lag60
    # Delta: delta60 + lag60 + lag120
    assert feature.n_outputs == 5


def test_output_names():
    feature = FeatureSpec(
        base_id="basis",
        transforms=[
            Identity(lags=60),
            Delta(
                deltas=[60],
                lags=[60],
            ),
        ],
    )

    assert feature.output_names == [
        "basis",
        "basis_lag_60s",
        "basis_delta_60s",
        "basis_delta_60s_lag_60s",
    ]


def test_duplicate_output_names_raise():
    with pytest.raises(ValueError, match="Duplicate outputs"):
        FeatureSpec(
            base_id="basis",
            transforms=[
                Identity(),
                Identity(),
            ],
        )


def test_feature_spec_max_lag_no_lags():
    spec = FeatureSpec(
        base_id="basis",
        transforms=[
            Identity(),
            Delta(deltas=60),
            Rolling(stats="mean", windows=120),
        ],
    )

    assert spec.max_lag == 0


def test_feature_spec_max_lag():
    spec = FeatureSpec(
        base_id="basis",
        transforms=[
            Identity(lags=60),
            Delta(deltas=60, lags=[120, 180]),
            Rolling(stats="mean", windows=300, lags=90),
        ],
    )

    assert spec.max_lag == 180


def test_feature_spec_max_lookback_identity_only():
    spec = FeatureSpec(
        base_id="basis",
        transforms=[
            Identity(),
        ],
    )

    assert spec.max_lookback == 0


def test_feature_spec_max_lookback():
    spec = FeatureSpec(
        base_id="basis",
        transforms=[
            Identity(),
            Delta(deltas=[30, 120]),
            Rolling(
                stats=["mean", "std"],
                windows=[60, 300],
            ),
            Ratio(references="day"),
        ],
    )

    assert spec.max_lookback == 300


def test_feature_spec_max_lookback_ignores_lags():
    spec = FeatureSpec(
        base_id="basis",
        transforms=[
            Delta(
                deltas=60,
                lags=[600],
            ),
            Rolling(
                stats="mean",
                windows=120,
                lags=[30],
            ),
        ],
    )

    assert spec.max_lookback == 120
