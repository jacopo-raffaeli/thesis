"""Report test metrics and split gain from saved XGBoost importance runs."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from IPython.display import display

from thesis_project.importance_xgb import evaluation

_CLASS_LABELS = ["Low", "Medium", "High"]


def report(path: Path, *, n_features: int = 15) -> None:
    """Display historical test performance and importance across seeds."""
    with (path / "config.yaml").open(encoding="utf-8") as file:
        analysis = yaml.safe_load(file)["analysis"]
    with (path / "metadata.yaml").open(encoding="utf-8") as file:
        seeds = yaml.safe_load(file)["seeds"]

    probabilities = {}
    match analysis:
        case "importance_cls":
            task = "cls"
            target = pd.read_parquet(path / "y_cls_test.parquet").iloc[:, 0]
            probabilities = {
                seed: pd.read_parquet(path / f"y_cls_proba_test_seed_{seed}.parquet")
                for seed in seeds
            }
            predictions = {seed: np.argmax(proba, axis=1) for seed, proba in probabilities.items()}
        case "importance_reg":
            task = "reg"
            target = pd.read_parquet(path / "y_test.parquet").iloc[:, 0]
            predictions = {
                seed: pd.read_parquet(path / f"y_pred_test_seed_{seed}.parquet") for seed in seeds
            }
        case _:
            raise ValueError(f"Unknown importance analysis: {analysis!r}")

    metrics = evaluation.model_metrics(target, predictions, probabilities, task)
    display(evaluation.mean_model_metrics(metrics))
    if task == "cls":
        evaluation.plot_mean_cm(target, predictions, _CLASS_LABELS)

    importances = {seed: pd.read_csv(path / f"importance_xgb_seed_{seed}.csv") for seed in seeds}
    evaluation.importance_xgb_mean_ranking(importances, n_features, "gain")
