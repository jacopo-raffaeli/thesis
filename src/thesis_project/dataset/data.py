from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import pandas as pd

from thesis_project import config, utils
from thesis_project.dataset import lob_microstructure

FBTP_DIR = config.DATA_PRO_DIR / "fbtp" / "microstructure"


@dataclass(frozen=True)
class BaseFeature:
    base_id: str
    filename: str
    directory: Path
    description: str | None = None

    @property
    def path(self) -> Path:
        return (self.directory / self.filename).with_suffix(".parquet")


# fmt: off
BASE_FEATURES: dict[str, BaseFeature] = {
    # Price levels
    **{
        f"{role}_{side}_price_{level}": BaseFeature(
            base_id=f"{role}_{side}_price_{level}",
            filename=f"{role}_{side}_price_{level}",
            directory=FBTP_DIR / "price",
        )
        for role in get_args(config.AssetRole)
        for side in get_args(config.LobSide)
        for level in range(1, config.LOB.n_levels + 1)
    },

    # Size levels
    **{
        f"{role}_{side}_size_{level}": BaseFeature(
            base_id=f"{role}_{side}_size_{level}",
            filename=f"{role}_{side}_size_{level}",
            directory=FBTP_DIR / "size",
        )
        for role in get_args(config.AssetRole)
        for side in get_args(config.LobSide)
        for level in range(1, config.LOB.n_levels + 1)
    },

    # Cross asset
    "basis": BaseFeature(
        base_id="basis",
        filename="basis",
        directory=FBTP_DIR / "basis",
    ),
    "irr": BaseFeature(
        base_id="irr",
        filename="irr",
        directory=FBTP_DIR / "irr",
    ),

    # Mid prices
    **{
        f"{role}_mid_price": BaseFeature(
            base_id=f"{role}_mid_price",
            filename=f"{role}_mid_price",
            directory=FBTP_DIR / "mid-price",
        )
        for role in get_args(config.AssetRole)
    },

    # Micro prices
    **{
        f"{role}_micro_price": BaseFeature(
            base_id=f"{role}_micro_price",
            filename=f"{role}_micro_price",
            directory=FBTP_DIR / "micro-price",
        )
        for role in get_args(config.AssetRole)
    },

    # Spreads
    **{
        f"{role}_spread": BaseFeature(
            base_id=f"{role}_spread",
            filename=f"{role}_spread",
            directory=FBTP_DIR / "spread",
        )
        for role in get_args(config.AssetRole)
    },

    # Order Book Imbalance
    **{
        f"{role}_obi_{max_level}": BaseFeature(
            base_id=f"{role}_obi_{max_level}",
            filename=f"{role}_obi_{max_level}",
            directory=FBTP_DIR / "obi",
        )
        for role in get_args(config.AssetRole)
        for max_level in [1, 2, 3]
    },

    # Bid/Ask Order Flow
    **{
        f"{role}_{str(side)[0]}of_{level}": BaseFeature(
            base_id=f"{role}_{str(side)[0]}of_{level}",
            filename=f"{role}_{str(side)[0]}of_{level}",
            directory=FBTP_DIR / "ofi",
        )
        for role in get_args(config.AssetRole)
        for side in get_args(config.LobSide)
        for level in [1, 2, 3]
    },

    # Order Flow Imbalance
    **{
        f"{role}_ofi_{level}": BaseFeature(
            base_id=f"{role}_ofi_{level}",
            filename=f"{role}_ofi_{level}",
            directory=FBTP_DIR / "ofi",
        )
        for role in get_args(config.AssetRole)
        for level in [1, 2, 3]
    },

    # Slope
    **{
        f"{role}_{side}_slope_{max_level}_{lob_microstructure.SLOPE_DICT[slope_type]}": BaseFeature(
            base_id=f"{role}_{side}_slope_{max_level}_{lob_microstructure.SLOPE_DICT[slope_type]}",
            filename=f"{role}_{side}_slope_{max_level}_{lob_microstructure.SLOPE_DICT[slope_type]}",
            directory=FBTP_DIR / "slope",
        )
        for role in get_args(config.AssetRole)
        for side in get_args(config.LobSide)
        for max_level in [1, 2, 3]
        for slope_type in get_args(lob_microstructure.SlopeType)
    },
}
# fmt: on


def feature_path(base_id: str, ticker: config.FutTicker) -> Path:
    """Resolve a registered feature for the requested ticker."""
    if ticker not in get_args(config.FutTicker):
        raise ValueError(f"Unsupported futures ticker: {ticker!r}")
    relative = BASE_FEATURES[base_id].path.relative_to(FBTP_DIR)
    return config.DATA_PRO_DIR / ticker / "microstructure" / relative


def load_base_feature(base: BaseFeature, ticker: config.FutTicker | None = None) -> pd.Series:
    """
    Load a base feature and perform preliminary checks.
    """
    path = base.path if ticker is None else feature_path(base.base_id, ticker)
    s = utils.io.load_filtered_parquet(path)

    if s.empty:
        raise ValueError(f"BaseFeature '{base.base_id}': empty DataFrame")

    utils.checks.check_s(s)

    s = s.rename(base.base_id)

    return s
