"""Data file paths configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from thesis_project import config
from thesis_project.dataset.data import feature_path


@dataclass
class DataPathsConfig:
    """Data file paths for a given ticker."""

    ticker: str
    target: Tuple[str, Path]
    features: Dict[str, Path]


def get_data_paths(ticker: config.FutTicker) -> DataPathsConfig:
    features = {
        name: feature_path(name, ticker)
        for name in (
            "basis",
            "irr",
            "fut_micro_price",
            "ctd_micro_price",
            "fut_spread",
            "ctd_spread",
        )
    }
    features.update(
        {
            f"{role}_{family}_lvl_{level}": feature_path(f"{role}_{family}_{level}", ticker)
            for family in ("obi", "ofi")
            for level in (1, 2, 3)
            for role in ("fut", "ctd")
        }
    )
    return DataPathsConfig(ticker=ticker, target=("basis", features["basis"]), features=features)
