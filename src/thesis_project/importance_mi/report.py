"""Rank features from the archived mutual information experiments."""

import pandas as pd

from thesis_project import config


def load_results(ticker: config.FutTicker, runs: list[int]) -> pd.DataFrame:
    """Read the selected historical runs without recomputing scores."""
    root = config.RES_EXP_DIR / ticker / "importance-mi"
    return pd.concat(
        [pd.read_parquet(root / f"run-{run:03d}" / "results.parquet") for run in runs],
        ignore_index=True,
    )


def rank_features(
    results: pd.DataFrame, *, target: str, horizon: int, n: int = 15, metric: str = "cmi"
) -> pd.DataFrame:
    """Rank one target and horizon, retaining Pearson, MI and CMI scores."""
    selected = results.loc[(results["target"] == target) & (results["horizon"] == horizon)]
    ranked = (
        selected.sort_values(metric, ascending=False)
        .loc[:, ["feature", "pc", "mi", "cmi"]]
        .head(n)
        .reset_index(drop=True)
    )
    ranked.index = pd.RangeIndex(1, len(ranked) + 1, name="rank")
    return ranked
