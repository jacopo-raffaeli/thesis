"""Data file paths configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from thesis_project import config
from thesis_project.dataset.data import feature_path


@dataclass
class DataPathsConfig:
    """Data file paths for a given ticker."""

    ticker: str
    targets: Dict[str, Path]
    features: Dict[str, Path]


def get_data_paths(ticker: config.FutTicker) -> DataPathsConfig:
    targets = {name: feature_path(name, ticker) for name in ("basis", "irr")}
    features = {
        f"{role}_aof_lvl_{level}": feature_path(f"{role}_aof_{level}", ticker)
        for level in (2, 3)
        for role in ("fut", "ctd")
    }
    return DataPathsConfig(ticker=ticker, targets=targets, features=features)
