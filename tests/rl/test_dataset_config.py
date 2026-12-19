from datetime import time

import pandas as pd
import pytest

from thesis_project.rl.dataset_config import (
    DatasetConfig,
)
from thesis_project.utils.misc import expand_dates, get_dates_to_exclude


def test_expand_dates_no_offset():
    d = pd.Timestamp("2024-01-10")

    out = expand_dates({d}, (0, 0))

    assert out == {d}


def test_expand_dates_symmetric():
    d = pd.Timestamp("2024-01-10")

    out = expand_dates({d}, (1, 1))

    assert out == {
        pd.Timestamp("2024-01-09"),
        pd.Timestamp("2024-01-10"),
        pd.Timestamp("2024-01-11"),
    }


def test_invalid_ticker():
    with pytest.raises(ValueError):
        DatasetConfig(
            ticker="invalid",
            contract_mode="round",
            min_time=time(9, 0),
            max_time=time(17, 0),
        )


def test_invalid_offset_key():
    with pytest.raises(ValueError):
        get_dates_to_exclude("fbtp", {"does_not_exist": (1, 1)})


def test_preprocessing_interval():
    cfg = DatasetConfig(
        ticker="fbtp",
        contract_mode="round",
        min_time=time(9, 0),
        max_time=time(17, 0),
    )

    start, end = cfg.preprocessing_interval(120)

    assert start == time(8, 58)
    assert end == time(17, 0)


def test_min_after_max():
    with pytest.raises(ValueError):
        DatasetConfig(
            ticker="fbtp",
            contract_mode="round",
            min_time=time(17, 0),
            max_time=time(9, 0),
        )
