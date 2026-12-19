"""Synthetic checks for the CTD execution environments."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from thesis_project.rl.dataset import EpDataset, RLDataset
from thesis_project.rl.env_config import BasisTradingEnvConfig, ExecutionEnvConfig
from thesis_project.rl.env_execution import (
    AskExecutionEnv,
    BidExecutionEnv,
    ExecutionEnv,
)
from thesis_project.rl.env_trading_execution import BasisTradingExecutionEnv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENV_CONFIG = ExecutionEnvConfig(
    reset_mode="random",
    horizon_min=10,
    step_sec=10,
    max_n_tick=50,
    tick_size=0.01,
)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset():
    idx = pd.date_range("2024-01-02 09:00", periods=601, freq="1s", tz="Europe/Rome")
    quotes = pd.Series(100.0, index=idx)
    spreads = pd.Series(0.02, index=idx)
    return RLDataset(
        market_features=pd.DataFrame({"basis": 0.0}, index=idx),
        calendar_features=pd.DataFrame(index=idx),
        calendar_enc_features=pd.DataFrame(index=idx),
        ctd_mid=quotes,
        fut_mid=quotes,
        ctd_contracts=1.0,
        fut_contracts=pd.Series([1.0], index=[pd.Timestamp("2024-01-02")]),
        ctd_spread=spreads,
        fut_spread=spreads,
    )


def build_envs(dataset):
    return (
        BidExecutionEnv(dataset, ENV_CONFIG),
        AskExecutionEnv(dataset, ENV_CONFIG),
    )


def reset_at_first_valid_opening(env: ExecutionEnv):
    opening = env._random_openings[0]
    observation, info = env.reset(options={"opening_time": opening})
    return opening, observation, info


@pytest.mark.parametrize(
    ("previous", "target", "gross", "adjustment"),
    [(0, 1, 400, 210), (1, -1, -400, 420), (-1, 0, 0, 210), (1, 1, 400, 0)],
)
def test_combined_reward_uses_signed_position_change(dataset, previous, target, gross, adjustment):
    class MarketPolicy:
        def predict(self, observation, *, deterministic=True):
            return 0, None

    mid = dataset.ctd_mid.copy()
    mid.iloc[-1] += 0.02
    dataset = replace(dataset, ctd_mid=mid)
    trading = BasisTradingEnvConfig("serial", "quoted", persistence_min=10, trajectory_min=0)
    execution = replace(ENV_CONFIG, reset_mode=None)
    env = BasisTradingExecutionEnv(
        dataset,
        trading,
        bid_execution_env=DummyVecEnv([lambda: BidExecutionEnv(dataset, execution)]),
        ask_execution_env=DummyVecEnv([lambda: AskExecutionEnv(dataset, execution)]),
        bid_execution_policy=MarketPolicy(),
        ask_execution_policy=MarketPolicy(),
    )
    try:
        env.reset()
        env.curr_position = previous
        _, reward, _, _, info = env.step(target + 1)
        assert reward == pytest.approx(gross - adjustment)
        assert info["gross_reward"] == pytest.approx(gross)
        assert info["cost"] == pytest.approx(adjustment)
        assert info["execution_requested"] == (previous != target)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_close(
    actual: float,
    expected: float,
    message: str,
) -> None:
    actual_float = float(actual)
    expected_float = float(expected)

    check(
        bool(np.isclose(actual_float, expected_float)),
        message,
    )


# ---------------------------------------------------------------------------
# Environment behavior with constant synthetic quotes
# ---------------------------------------------------------------------------


def check_reset_and_initial_state(
    env: ExecutionEnv,
    name: str,
) -> None:
    opening, observation, info = reset_at_first_valid_opening(env)

    check(
        env._current_time == opening,
        f"{name}: current time != opening time",
    )
    check(env.t == 0, f"{name}: initial t must be 0")
    check(
        env.steps_remaining == ENV_CONFIG.n_steps,
        f"{name}: incorrect initial steps_remaining",
    )
    check(
        env.limit_price is None,
        f"{name}: initial limit_price must be None",
    )
    check(
        env.last_action is None,
        f"{name}: initial last_action must be None",
    )
    check(
        env.result is None,
        f"{name}: initial result must be None",
    )
    check(
        not env.terminated,
        f"{name}: environment must not be terminated",
    )
    check(
        not env.truncated,
        f"{name}: environment must not be truncated",
    )

    expected_benchmark = env._get_market_price(opening)

    check_close(
        env.benchmark_price,
        expected_benchmark,
        f"{name}: benchmark is not the opening executable market price",
    )

    check(
        info["timestamp"] == opening,
        f"{name}: reset info timestamp is incorrect",
    )
    check(
        info["benchmark_price"] == env.benchmark_price,
        f"{name}: reset info benchmark is incorrect",
    )
    check(
        info["quantity"] == env.quantity,
        f"{name}: reset info quantity is incorrect",
    )

    # check(
    #     set(observation) == set(env.observation_space.spaces),
    #     f"{name}: observation keys do not match observation_space",
    # )


def check_market_execution(
    env: ExecutionEnv,
    name: str,
) -> None:
    opening, _, _ = reset_at_first_valid_opening(env)

    market_price = env._get_market_price(opening)

    observation, reward, terminated, truncated, info = env.step(0)

    check(
        terminated,
        f"{name}: market order must terminate the episode",
    )
    check(
        not truncated,
        f"{name}: market order must not truncate the episode",
    )
    check(
        env.result is not None,
        f"{name}: market order produced no result",
    )

    result = env.result
    if result is None:
        raise AssertionError(f"{name}: result unexpectedly None")

    check(
        result.status == "market",
        f"{name}: wrong market status",
    )
    check(
        result.limit_price is None,
        f"{name}: market limit_price must be None",
    )
    check_close(
        result.execution_price,
        market_price,
        f"{name}: market execution price is incorrect",
    )
    check(
        result.execution_time == opening,
        f"{name}: market execution time is wrong",
    )
    check(
        result.quantity == env.quantity,
        f"{name}: market quantity is wrong",
    )

    if isinstance(env, BidExecutionEnv):
        expected_reward = env.benchmark_price - result.execution_price
    else:
        expected_reward = result.execution_price - env.benchmark_price

    check_close(
        reward,
        round(expected_reward / ENV_CONFIG.tick_size),
        f"{name}: market reward is incorrect",
    )

    check(
        info["status"] == "market",
        f"{name}: market status missing from info",
    )
    check(
        info["execution_price"] == result.execution_price,
        f"{name}: execution price missing from info",
    )


def check_intermediate_no_fill_bookkeeping(
    env: ExecutionEnv,
    name: str,
) -> None:
    """
    Find an action whose first 10-second interval does not fill.

    This checks the bookkeeping after a no-fill interval. It does not require
    every passive action to remain unfilled.
    """
    opening, _, _ = reset_at_first_valid_opening(env)

    found = False

    for action in range(1, ENV_CONFIG.n_actions):
        limit_price = env._get_limit_price(
            env._get_market_price(opening),
            action,
        )

        fill_time = env._find_fill_time(
            opening,
            opening + pd.Timedelta(seconds=ENV_CONFIG.step_sec),
            limit_price,
        )

        if fill_time is None:
            found = True

            observation, reward, terminated, truncated, info = env.step(action)

            check(
                not terminated,
                f"{name}: no-fill interval must not terminate",
            )
            check(
                not truncated,
                f"{name}: no-fill interval must not truncate",
            )
            check(
                reward == 0.0,
                f"{name}: intermediate no-fill reward must be zero",
            )
            check(
                env._current_time == opening + pd.Timedelta(seconds=ENV_CONFIG.step_sec),
                f"{name}: current time did not advance by one decision interval",
            )
            check(
                env.t == 1,
                f"{name}: t did not advance to 1",
            )
            check(
                env.steps_remaining == ENV_CONFIG.n_steps - 1,
                f"{name}: incorrect steps_remaining after no-fill interval",
            )
            check(
                env.limit_price is None,
                f"{name}: passive order was not cancelled after no fill",
            )
            check(
                info["timestamp"] == env._current_time,
                f"{name}: info timestamp is incorrect after no fill",
            )

            # Keep this assignment explicit because the variable is otherwise
            # only used to document that an observation was returned.
            _ = observation

            break

    check(
        found,
        f"{name}: could not find a passive action with no fill in the first interval",
    )


# ---------------------------------------------------------------------------
# Synthetic deterministic mechanics
# ---------------------------------------------------------------------------


def make_synthetic_ep_dataset(
    timestamps: pd.DatetimeIndex,
    bid: list[float],
    ask: list[float],
) -> EpDataset:
    check(
        len(bid) == len(ask) == len(timestamps),
        "Synthetic bid, ask, and timestamp lengths must match",
    )

    mid = [(bid_price + ask_price) / 2 for bid_price, ask_price in zip(bid, ask)]
    spread = [ask_price - bid_price for bid_price, ask_price in zip(bid, ask)]

    n = len(timestamps)

    market_features = pd.DataFrame(
        {"dummy": np.zeros(n)},
        index=timestamps,
    )
    calendar_features = pd.DataFrame(index=timestamps)
    calendar_enc_features = pd.DataFrame(index=timestamps)

    return EpDataset(
        market_features=market_features,
        calendar_features=calendar_features,
        calendar_enc_features=calendar_enc_features,
        ctd_mid=pd.Series(mid, index=timestamps, dtype=float),
        fut_mid=pd.Series(
            np.full(n, 100.0),
            index=timestamps,
            dtype=float,
        ),
        ctd_contracts=1.0,
        fut_contracts=1.0,
        ctd_spread=pd.Series(spread, index=timestamps, dtype=float),
        fut_spread=pd.Series(
            np.full(n, 0.01),
            index=timestamps,
            dtype=float,
        ),
    )


def prepare_synthetic_env(
    env: ExecutionEnv,
    ep_dataset: EpDataset,
    opening: pd.Timestamp,
) -> None:
    env._opening_time = opening
    env._current_time = opening
    env.ep_dataset = ep_dataset
    env.quantity = ep_dataset.ctd_contracts
    env.benchmark_price = env._get_market_price(opening)

    env.t = 0
    env.steps_remaining = 1
    env.limit_price = None
    env.last_action = None

    env.terminated = False
    env.truncated = False
    env._result = None


def check_first_hit_price(
    env: ExecutionEnv,
    name: str,
) -> None:
    """
    Verify that the first chronological hit is used, and that the actual
    execution price is the observed opposite quote at that first hit.

    Bid:
        limit = 99.95
        ask = 100.00, 99.93, 99.90
        first hit = 99.93

    Ask:
        limit = 100.05
        bid = 100.00, 100.07, 100.10
        first hit = 100.07
    """
    timestamps = pd.date_range(
        "2024-01-02 09:00:00",
        periods=4,
        freq="1s",
        tz="Europe/Rome",
    )

    if isinstance(env, BidExecutionEnv):
        bid = [99.98, 99.91, 99.88, 99.83]
        ask = [100.00, 99.93, 99.90, 99.85]

        limit_price = 99.95
        expected_fill_time = timestamps[1]
        expected_execution_price = 99.93

    else:
        bid = [100.00, 100.07, 100.10, 100.15]
        ask = [100.02, 100.09, 100.12, 100.17]

        limit_price = 100.05
        expected_fill_time = timestamps[1]
        expected_execution_price = 100.07

    ep_dataset = make_synthetic_ep_dataset(
        timestamps,
        bid,
        ask,
    )

    prepare_synthetic_env(
        env,
        ep_dataset,
        timestamps[0],
    )

    fill_time = env._find_fill_time(
        timestamps[0],
        timestamps[3],
        limit_price,
    )

    check(
        fill_time == expected_fill_time,
        f"{name}: first fill timestamp is incorrect",
    )

    env.limit_price = limit_price

    _, reward, terminated, truncated, _ = env._step_limit_fill(
        fill_time,  # type: ignore
    )

    check(
        terminated,
        f"{name}: limit fill must terminate",
    )
    check(
        not truncated,
        f"{name}: limit fill must not truncate",
    )
    check(
        env.result is not None,
        f"{name}: no execution result after fill",
    )

    result = env.result
    if result is None:
        raise AssertionError(f"{name}: result unexpectedly None")

    check(
        result.status == "limit",
        f"{name}: wrong limit status",
    )

    if result.limit_price is None:
        raise AssertionError(
            f"{name}: limit execution result has no limit price",
        )

    check_close(
        result.limit_price,
        limit_price,
        f"{name}: proposed limit price was not preserved",
    )
    check_close(
        result.execution_price,
        expected_execution_price,
        f"{name}: actual first-hit execution price is incorrect",
    )
    check(
        result.execution_time == expected_fill_time,
        f"{name}: execution time is not the first hit",
    )

    if isinstance(env, BidExecutionEnv):
        expected_reward = env.benchmark_price - limit_price
    else:
        expected_reward = limit_price - env.benchmark_price

    check_close(
        reward,
        round(expected_reward / ENV_CONFIG.tick_size),
        f"{name}: limit reward is incorrect",
    )


def check_fill_exactly_at_limit(
    env: ExecutionEnv,
    name: str,
) -> None:
    """
    Verify that equality counts as a fill:

        ask <= bid limit
        bid >= ask limit
    """
    timestamps = pd.date_range(
        "2024-01-02 09:00:00",
        periods=3,
        freq="1s",
        tz="Europe/Rome",
    )

    if isinstance(env, BidExecutionEnv):
        # ask = 100.00, 99.95, 99.90
        bid = [99.98, 99.93, 99.88]
        ask = [100.00, 99.95, 99.90]

        limit_price = 99.95
        expected_price = 99.95

    else:
        # bid = 100.00, 100.05, 100.10
        bid = [100.00, 100.05, 100.10]
        ask = [100.02, 100.07, 100.12]

        limit_price = 100.05
        expected_price = 100.05

    ep_dataset = make_synthetic_ep_dataset(
        timestamps,
        bid,
        ask,
    )

    prepare_synthetic_env(
        env,
        ep_dataset,
        timestamps[0],
    )

    fill_time = env._find_fill_time(
        timestamps[0],
        timestamps[2],
        limit_price,
    )

    check(
        fill_time == timestamps[1],
        f"{name}: equality at the limit should count as a fill",
    )

    env.limit_price = limit_price

    check(
        isinstance(fill_time, pd.Timestamp),
        f"{name}: fill_time is None",
    )

    _, _, terminated, _, _ = env._step_limit_fill(fill_time)  # type: ignore

    check(
        terminated,
        f"{name}: exact-limit fill must terminate",
    )
    check(
        env.result is not None,
        f"{name}: no result after exact-limit fill",
    )

    result = env.result
    if result is None:
        raise AssertionError(f"{name}: result unexpectedly None")

    check_close(
        result.execution_price,
        expected_price,
        f"{name}: exact-limit execution price is incorrect",
    )


def check_fill_at_closing_is_excluded(
    env: ExecutionEnv,
    name: str,
) -> None:
    """
    The passive order is searched on [current_time, closing_time), so a hit
    exactly at closing_time must not count as a passive fill.
    """
    timestamps = pd.date_range(
        "2024-01-02 09:00:00",
        periods=4,
        freq="1s",
        tz="Europe/Rome",
    )

    if isinstance(env, BidExecutionEnv):
        # At closing (timestamp 3), ask reaches the limit.
        bid = [99.99, 99.99, 99.99, 99.95]
        ask = [100.01, 100.01, 100.01, 99.95]
        limit_price = 99.95

    else:
        # At closing (timestamp 3), bid reaches the limit.
        bid = [99.99, 99.99, 99.99, 100.05]
        ask = [100.01, 100.01, 100.01, 100.05]
        limit_price = 100.05

    ep_dataset = make_synthetic_ep_dataset(
        timestamps,
        bid,
        ask,
    )

    prepare_synthetic_env(
        env,
        ep_dataset,
        timestamps[0],
    )

    fill_time = env._find_fill_time(
        timestamps[0],
        timestamps[-1],
        limit_price,
    )

    check(
        fill_time is None,
        f"{name}: a hit exactly at closing must not be a limit fill",
    )


def check_forced_execution(
    env: ExecutionEnv,
    name: str,
) -> None:
    """
    Verify that forced execution:

    - executes at the closing executable market price,
    - terminates the episode,
    - keeps the last attempted passive limit price in the result.
    """
    timestamps = pd.date_range(
        "2024-01-02 09:00:00",
        periods=4,
        freq="1s",
        tz="Europe/Rome",
    )

    bid = [99.99, 99.99, 99.99, 99.99]
    ask = [100.01, 100.01, 100.01, 100.01]

    if isinstance(env, BidExecutionEnv):
        limit_price = 99.95
        expected_execution_price = 100.01
    else:
        limit_price = 100.05
        expected_execution_price = 99.99

    ep_dataset = make_synthetic_ep_dataset(
        timestamps,
        bid,
        ask,
    )

    prepare_synthetic_env(
        env,
        ep_dataset,
        timestamps[0],
    )

    env.limit_price = limit_price

    env._step_forced_execution(timestamps[-1])

    check(
        env.terminated,
        f"{name}: forced execution must terminate",
    )
    check(
        not env.truncated,
        f"{name}: forced execution must not truncate",
    )
    check(
        env.result is not None,
        f"{name}: no forced execution result",
    )

    result = env.result
    if result is None:
        raise AssertionError(f"{name}: result unexpectedly None")

    check(
        result.status == "forced",
        f"{name}: wrong forced status",
    )

    if result.limit_price is None:
        raise AssertionError(
            f"{name}: forced execution lost the last limit price",
        )

    check_close(
        result.limit_price,
        limit_price,
        f"{name}: forced execution must preserve last limit price",
    )
    check_close(
        result.execution_price,
        expected_execution_price,
        f"{name}: forced execution price is incorrect",
    )
    check(
        result.execution_time == timestamps[-1],
        f"{name}: forced execution time is incorrect",
    )
    check(
        env.steps_remaining == 0,
        f"{name}: forced execution must set steps_remaining to zero",
    )


# ---------------------------------------------------------------------------
# Pytest tests
# ---------------------------------------------------------------------------


def test_reset_and_initial_state(dataset) -> None:
    bid_env, ask_env = build_envs(dataset)

    check_reset_and_initial_state(bid_env, "Bid")
    check_reset_and_initial_state(ask_env, "Ask")


def test_market_execution(dataset) -> None:
    bid_env, ask_env = build_envs(dataset)

    check_market_execution(bid_env, "Bid")
    check_market_execution(ask_env, "Ask")


def test_intermediate_no_fill_bookkeeping(dataset) -> None:
    bid_env, ask_env = build_envs(dataset)

    check_intermediate_no_fill_bookkeeping(bid_env, "Bid")
    check_intermediate_no_fill_bookkeeping(ask_env, "Ask")


def test_first_hit_price(dataset) -> None:
    check_first_hit_price(
        BidExecutionEnv(dataset, ENV_CONFIG),
        "Bid",
    )
    check_first_hit_price(
        AskExecutionEnv(dataset, ENV_CONFIG),
        "Ask",
    )


def test_fill_exactly_at_limit(dataset) -> None:
    check_fill_exactly_at_limit(
        BidExecutionEnv(dataset, ENV_CONFIG),
        "Bid",
    )
    check_fill_exactly_at_limit(
        AskExecutionEnv(dataset, ENV_CONFIG),
        "Ask",
    )


def test_fill_at_closing_is_excluded(dataset) -> None:
    check_fill_at_closing_is_excluded(
        BidExecutionEnv(dataset, ENV_CONFIG),
        "Bid",
    )
    check_fill_at_closing_is_excluded(
        AskExecutionEnv(dataset, ENV_CONFIG),
        "Ask",
    )


def test_forced_execution(dataset) -> None:
    check_forced_execution(
        BidExecutionEnv(dataset, ENV_CONFIG),
        "Bid",
    )
    check_forced_execution(
        AskExecutionEnv(dataset, ENV_CONFIG),
        "Ask",
    )
