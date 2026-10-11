from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize

from thesis_project.rl.dataset import RLDataset
from thesis_project.rl.env_config import BasisTradingEnvConfig, ExecutionEnvConfig
from thesis_project.rl.env_execution import AskExecutionEnv, BidExecutionEnv
from thesis_project.rl.env_trading_execution import BasisTradingExecutionEnv


def _make_execution_env(
    dataset: RLDataset,
    env_config: ExecutionEnvConfig,
    *,
    side: str,
    model_path: Path,
    vecnormalize_path: Path | None,
) -> tuple[VecEnv, PPO]:
    if side == "bid":
        env_class = BidExecutionEnv
    elif side == "ask":
        env_class = AskExecutionEnv
    else:
        raise ValueError(f"Invalid execution side: {side}")

    vec_env: VecEnv = DummyVecEnv([lambda: Monitor(env_class(dataset, env_config))])

    if vecnormalize_path is not None:
        vec_env = VecNormalize.load(str(vecnormalize_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False

    policy = PPO.load(str(model_path), device="cpu")
    return vec_env, policy


def make_gym_env(
    dataset: RLDataset,
    execution_dataset: RLDataset,
    env_config: BasisTradingEnvConfig,
    execution_config: ExecutionEnvConfig,
    *,
    bid_model_path: Path,
    ask_model_path: Path,
    bid_vecnormalize_path: Path | None = None,
    ask_vecnormalize_path: Path | None = None,
) -> gym.Env:
    bid_env, bid_policy = _make_execution_env(
        execution_dataset,
        execution_config,
        side="bid",
        model_path=bid_model_path,
        vecnormalize_path=bid_vecnormalize_path,
    )
    ask_env, ask_policy = _make_execution_env(
        execution_dataset,
        execution_config,
        side="ask",
        model_path=ask_model_path,
        vecnormalize_path=ask_vecnormalize_path,
    )

    env = BasisTradingExecutionEnv(
        dataset=dataset,
        env_config=env_config,
        bid_execution_env=bid_env,
        ask_execution_env=ask_env,
        bid_execution_policy=bid_policy,
        ask_execution_policy=ask_policy,
    )
    return Monitor(env)


def make_vec_env(
    dataset: RLDataset,
    execution_dataset: RLDataset,
    env_config: BasisTradingEnvConfig,
    execution_config: ExecutionEnvConfig,
    *,
    bid_model_path: Path,
    ask_model_path: Path,
    bid_vecnormalize_path: Path | None = None,
    ask_vecnormalize_path: Path | None = None,
) -> DummyVecEnv:
    return DummyVecEnv(
        [
            lambda: make_gym_env(
                dataset,
                execution_dataset,
                env_config,
                execution_config,
                bid_model_path=bid_model_path,
                ask_model_path=ask_model_path,
                bid_vecnormalize_path=bid_vecnormalize_path,
                ask_vecnormalize_path=ask_vecnormalize_path,
            )
        ]
    )


def make_training_env(
    dataset: RLDataset,
    execution_dataset: RLDataset,
    env_config: BasisTradingEnvConfig,
    execution_config: ExecutionEnvConfig,
    *,
    normalize: bool,
    bid_model_path: Path,
    ask_model_path: Path,
    bid_vecnormalize_path: Path | None = None,
    ask_vecnormalize_path: Path | None = None,
) -> VecEnv:
    vec_env = make_vec_env(
        dataset,
        execution_dataset,
        env_config,
        execution_config,
        bid_model_path=bid_model_path,
        ask_model_path=ask_model_path,
        bid_vecnormalize_path=bid_vecnormalize_path,
        ask_vecnormalize_path=ask_vecnormalize_path,
    )
    if not normalize:
        return vec_env
    return VecNormalize(
        vec_env,
        training=True,
        norm_obs=True,
        norm_reward=False,
        norm_obs_keys=["market"],
    )


def make_evaluation_env(
    dataset: RLDataset,
    execution_dataset: RLDataset,
    env_config: BasisTradingEnvConfig,
    execution_config: ExecutionEnvConfig,
    *,
    normalize: bool,
    bid_model_path: Path,
    ask_model_path: Path,
    bid_vecnormalize_path: Path | None = None,
    ask_vecnormalize_path: Path | None = None,
    path: Path | None = None,
) -> VecEnv:
    vec_env = make_vec_env(
        dataset,
        execution_dataset,
        env_config,
        execution_config,
        bid_model_path=bid_model_path,
        ask_model_path=ask_model_path,
        bid_vecnormalize_path=bid_vecnormalize_path,
        ask_vecnormalize_path=ask_vecnormalize_path,
    )
    if not normalize:
        return vec_env
    if path is None:
        raise ValueError("'path' is required when trading market normalization is enabled")

    vec_env = VecNormalize.load(str(path), vec_env)
    vec_env.training = False
    vec_env.norm_obs = True
    vec_env.norm_reward = False
    vec_env.norm_obs_keys = ["market"]
    return vec_env
