import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def metrics_cls_single(y_true, y_pred, y_proba) -> dict:
    return {
        "logloss": log_loss(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro"),
        "recall": recall_score(y_true, y_pred, average="macro"),
        "f1": f1_score(y_true, y_pred, average="macro"),
        "auc": roc_auc_score(y_true, y_proba, average="macro", multi_class="ovo"),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def metrics_cls(y_true, y_pred_dict: dict, y_proba_dict: dict):
    metrics = {}
    for seed in y_pred_dict.keys():
        metrics[seed] = metrics_cls_single(y_true, y_pred_dict[seed], y_proba_dict[seed])

    df = pd.DataFrame.from_dict(metrics, orient="index")
    df.index.name = "seed"
    df.columns.name = "metrics"

    return df


def metrics_reg_single(y_true, y_pred) -> dict:
    return {
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def metrics_reg(y_true, y_pred_dict: dict):
    metrics = {}
    for seed in y_pred_dict.keys():
        metrics[seed] = metrics_reg_single(y_true, y_pred_dict[seed])

    df = pd.DataFrame.from_dict(metrics, orient="index")
    df.index.name = "seed"
    df.columns.name = "metrics"

    return df


def model_metrics(y_true, y_pred_dict: dict, y_proba_dict: dict, exp: str) -> pd.DataFrame:
    match exp:
        case "reg":
            df = metrics_reg(y_true, y_pred_dict)
        case "cls":
            df = metrics_cls(y_true, y_pred_dict, y_proba_dict)
        case _:
            raise ValueError("Unknown importance analysis")

    return df


def mean_model_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([df.mean().rename("mean"), df.std().rename("std")], axis=1).T


def plot_mean_cm(y_true, y_pred_dict, labels):
    cms = []

    for _, y_pred in y_pred_dict.items():
        cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)), normalize="true")
        cms.append(cm)

    mean_cm = np.mean(cms, axis=0)

    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=mean_cm, display_labels=labels)
    disp.plot(
        ax=ax,
        values_format=".4f",
        cmap="Blues",
        colorbar=False,
    )
    fig.colorbar(disp.im_, ax=ax, shrink=0.7)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    fig.tight_layout()

    plt.show()


def importance_xgb_mean_ranking(importance_xgb_dict, n_features, metric):
    dfs = []

    for seed, df in importance_xgb_dict.items():
        tmp = df[["feature", metric]].copy()
        tmp["seed"] = seed
        dfs.append(tmp)

    all_importances = pd.concat(dfs, ignore_index=True)
    all_importances["feature"] = all_importances["feature"].str.replace("_lag_0", "")

    summary = (
        all_importances.groupby("feature")[metric]
        .agg(mean="mean", std="std")
        .fillna(0)
        .sort_values("mean", ascending=False)
        .head(n_features)
        .reset_index()
    )

    summary.index += 1
    summary.index.name = "rank"

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        summary["feature"],
        summary["mean"],
        xerr=summary["std"],
        capsize=3,
    )

    ax.invert_yaxis()
    ax.set_xlabel(f"Mean {metric.title()}")
    ax.set_ylabel("Feature")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    plt.show()


def optuna_study_best_params(study_dict, model_dict):
    params_dict = {}
    for seed, study in study_dict.items():
        params = study.best_trial.params
        params["n_trees"] = model_dict[seed].get_booster().num_boosted_rounds()
        params_dict[seed] = params

    df = pd.DataFrame().from_dict(params_dict, orient="index")
    df.index.name = "seed"
    df.columns.name = "params"

    return df
