import logging
from itertools import product
from pathlib import Path

from joblib import Parallel, delayed
from sb3_contrib import MaskablePPO

from thesis_project import config, rl, utils
from thesis_project.rl import dataset
from thesis_project.rl.env_config import BasisTradingEnvConfig, ExecutionEnvConfig
from thesis_project.rl.env_factory_trading_execution import (
    make_evaluation_env,
    make_training_env,
)
from thesis_project.rl.evaluation_trading import evaluate_model_sb3
from thesis_project.rl.experiment_config import ExperimentConfig
from thesis_project.utils.io import dump_configs
from thesis_project.utils.misc import generate_seeds

logger = logging.getLogger(__name__)


def train_model(
    env,
    *,
    batch_size: int,
    clip_range: float,
    seed: int,
    total_timesteps: int,
    tensorboard_log: str | None = None,
    tb_log_name: str = "MaskablePPO",
) -> MaskablePPO:
    model = MaskablePPO(
        policy="MultiInputPolicy",
        env=env,
        seed=seed,
        batch_size=batch_size,
        clip_range=clip_range,
        tensorboard_log=tensorboard_log,
    )
    model.learn(
        total_timesteps=total_timesteps,
        progress_bar=True,
        tb_log_name=tb_log_name,
    )
    return model


def train_evaluate(
    dataset_train: dataset.RLDataset,
    dataset_test: dataset.RLDataset,
    execution_dataset_train: dataset.RLDataset,
    execution_dataset_test: dataset.RLDataset,
    env_config_random: BasisTradingEnvConfig,
    env_config_serial: BasisTradingEnvConfig,
    execution_config: ExecutionEnvConfig,
    experiment: ExperimentConfig,
    path: Path,
    batch_size: int,
    clip_range: float,
    seed: int,
    *,
    bid_model_path: Path,
    ask_model_path: Path,
    bid_vecnormalize_path: Path | None,
    ask_vecnormalize_path: Path | None,
) -> None:
    filename = f"bs_{batch_size}_cr_{clip_range}_{seed}"
    execution_kwargs = dict(
        execution_config=execution_config,
        bid_model_path=bid_model_path,
        ask_model_path=ask_model_path,
        bid_vecnormalize_path=bid_vecnormalize_path,
        ask_vecnormalize_path=ask_vecnormalize_path,
    )

    env_train = make_training_env(
        dataset_train,
        execution_dataset_train,
        env_config_random,
        normalize=experiment.normalize_market_obs,
        **execution_kwargs,  # type: ignore
    )
    try:
        model = train_model(
            env_train,
            batch_size=batch_size,
            clip_range=clip_range,
            seed=seed,
            total_timesteps=experiment.total_timesteps,
            tensorboard_log=str(path / "tensorboard"),
            tb_log_name=filename,
        )
        model.save(path / f"{filename}.zip")

        path_vec_norm = None
        if experiment.normalize_market_obs:
            path_vec_norm = path / f"{filename}_vecnormalize.pkl"
            env_train.save(str(path_vec_norm))  # type: ignore
    finally:
        env_train.close()

    for label, trading_data, execution_data in (
        ("train", dataset_train, execution_dataset_train),
        ("test", dataset_test, execution_dataset_test),
    ):
        env_eval = make_evaluation_env(
            trading_data,
            execution_data,
            env_config_serial,
            normalize=experiment.normalize_market_obs,
            path=path_vec_norm,
            **execution_kwargs,  # type: ignore
        )
        records = evaluate_model_sb3(model, env_eval)
        records.to_parquet(path / f"{filename}_{label}.parquet")

    del model


def main() -> None:
    experiment_config = ExperimentConfig(
        split_month="2023-01",
        normalize_market_obs=True,
        # n_seeds=1,
        # total_timesteps=10_000,
        # batch_sizes=(64,),
        # clip_ranges=(0.2,),
    )

    trading_dataset_config = rl.dataset.DatasetConfig(
        ticker="fbtp",
        ctd_contracts=1.0,
        contract_mode="round",
        market_set="xgb_cls",
        calendar_set="default",
        calendar_enc_set="default",
    )

    execution_dataset_config = rl.dataset.DatasetConfig(
        ticker="fbtp",
        ctd_contracts=1.0,
        contract_mode="round",
        market_set="xgb_cls",
        calendar_set="default",
        calendar_enc_set="default",
    )

    persistence_min = 10
    env_config_random = BasisTradingEnvConfig(
        reset_mode="random",
        price_mode="quoted",
        persistence_min=persistence_min,
    )
    env_config_serial = BasisTradingEnvConfig(
        reset_mode="serial",
        price_mode="quoted",
        persistence_min=persistence_min,
        trajectory_min=0,
    )
    execution_config = ExecutionEnvConfig(
        reset_mode=None,
        horizon_min=10,
        step_sec=10,
        max_n_tick=10,
        tick_size=0.01,
    )

    run = 4
    run_str = str(run).zfill(3)
    folder = f"run-{run_str}"
    bs = 64
    cr = 0.2
    seed = 892
    root = config.RES_EXP_DIR / "fbtp" / "rl-execution" / folder
    filename = f"bs_{bs}_cr_{cr}_{seed}"

    bid_model_path = root / f"bid_{filename}.zip"
    ask_model_path = root / f"ask_{filename}.zip"
    bid_vecnormalize_path: Path | None = root / f"bid_{filename}_vecnormalize.pkl"
    ask_vecnormalize_path: Path | None = root / f"ask_{filename}_vecnormalize.pkl"

    for model_path in (bid_model_path, ask_model_path):
        if not model_path.is_file():
            raise FileNotFoundError(f"Execution model not found: {model_path}")

    logger.debug("Building trading and execution datasets")
    trading_data = rl.dataset.build_rl_dataset(trading_dataset_config)
    execution_data = rl.dataset.build_rl_dataset(execution_dataset_config)

    dataset_train, dataset_test = rl.dataset.split_rl_dataset(
        trading_data, experiment_config.split_month
    )
    execution_dataset_train, execution_dataset_test = rl.dataset.split_rl_dataset(
        execution_data, experiment_config.split_month
    )
    del trading_data, execution_data

    root = config.RES_EXP_DIR / trading_dataset_config.ticker / "rl-trading-execution"
    path = utils.io.create_run_path(root)
    seeds = generate_seeds(
        experiment_config.n_seeds,
        seed=experiment_config.seed,
    )
    dump_configs(
        path / "config.json",
        experiment=experiment_config,
        dataset=trading_dataset_config,
        execution_dataset=execution_dataset_config,
        env_random=env_config_random,
        env_serial=env_config_serial,
        execution_env=execution_config,
        bid_model_path=str(bid_model_path),
        ask_model_path=str(ask_model_path),
        bid_vecnormalize_path=str(bid_vecnormalize_path) if bid_vecnormalize_path else None,
        ask_vecnormalize_path=str(ask_vecnormalize_path) if ask_vecnormalize_path else None,
        seeds=seeds,
    )

    for batch_size, clip_range in product(
        experiment_config.batch_sizes,
        experiment_config.clip_ranges,
    ):
        Parallel(
            n_jobs=len(seeds),
            backend="loky",
        )(
            delayed(train_evaluate)(
                dataset_train,
                dataset_test,
                execution_dataset_train,
                execution_dataset_test,
                env_config_random,
                env_config_serial,
                execution_config,
                experiment_config,
                path,
                batch_size,
                clip_range,
                seed,
                bid_model_path=bid_model_path,
                ask_model_path=ask_model_path,
                bid_vecnormalize_path=bid_vecnormalize_path,
                ask_vecnormalize_path=ask_vecnormalize_path,
            )
            for seed in seeds
        )


if __name__ == "__main__":
    main()
