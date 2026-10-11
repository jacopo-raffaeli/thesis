from typing import Any, Protocol

import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

from thesis_project import config
from thesis_project.rl.dataset import RLDataset
from thesis_project.rl.env_config import BasisTradingEnvConfig
from thesis_project.rl.env_execution import (
    ExecutionRequest,
    ExecutionResult,
)
from thesis_project.rl.env_trading import BasisTradingEnv


class ExecutionPolicy(Protocol):
    def predict(self, observation: Any, *, deterministic: bool = True) -> Any: ...


class BasisTradingExecutionEnv(BasisTradingEnv):
    _FEATURE_FRAME_NAMES = {
        "market_features",
        "calendar_features",
        "calendar_enc_features",
    }
    _AUXILIARY_SERIES_NAMES = (
        "ctd_mid",
        "fut_mid",
        "ctd_spread",
        "fut_spread",
        "ctd_bid",
        "ctd_ask",
        "fut_bid",
        "fut_ask",
    )

    def __init__(
        self,
        dataset: RLDataset,
        env_config: BasisTradingEnvConfig,
        *,
        bid_execution_env: VecEnv,
        ask_execution_env: VecEnv,
        bid_execution_policy: ExecutionPolicy,
        ask_execution_policy: ExecutionPolicy,
    ) -> None:
        super().__init__(dataset, env_config)

        self.bid_execution_env = bid_execution_env
        self.ask_execution_env = ask_execution_env
        self.bid_execution_policy = bid_execution_policy
        self.ask_execution_policy = ask_execution_policy
        self.last_execution_request: ExecutionRequest | None = None
        self.last_execution_result: ExecutionResult | None = None
        self.last_transition_reward: float | None = None

        for side, execution_env in (
            ("bid", self.bid_execution_env),
            ("ask", self.ask_execution_env),
        ):
            if not isinstance(execution_env, VecEnv):
                raise TypeError(
                    f"The {side} execution environment must be an SB3 VecEnv; "
                    "wrap the Gymnasium environment in DummyVecEnv."
                )

            if execution_env.num_envs != 1:
                raise ValueError(
                    f"The {side} execution VecEnv must contain exactly one environment; "
                    f"got {execution_env.num_envs}."
                )

            if isinstance(execution_env, VecNormalize):
                execution_env.training = False
                execution_env.norm_reward = False

            execution_dataset = execution_env.get_attr("dataset")[0]
            self._validate_dataset_compatibility(dataset, execution_dataset, side)

            execution_config = execution_env.get_attr("config")[0]
            if execution_config.episode_sec > self.config.persistence_sec:
                raise ValueError(
                    f"The {side} execution horizon ({execution_config.episode_sec}s) "
                    f"exceeds the trading persistence interval "
                    f"({self.config.persistence_sec}s)."
                )

            execution_side = execution_env.get_attr("_execution_side")[0]
            expected_side = "bid" if side == "bid" else "ask"
            if execution_side != expected_side:
                raise ValueError(
                    f"The {side} execution wrapper contains an environment for "
                    f"side '{execution_side}'."
                )

    @classmethod
    def _validate_dataset_compatibility(
        cls,
        trading_dataset: RLDataset,
        execution_dataset: RLDataset,
        side: str,
    ) -> None:
        """Check that trading and execution datasets share timestamps and market data.

        Feature values and columns may differ between datasets, but their time
        indexes must match. Price/spread/quote series and contract metadata must
        be identical because the execution-aware reward combines these sources.
        """
        for name in cls._FEATURE_FRAME_NAMES:
            trading_frame = getattr(trading_dataset, name)
            execution_frame = getattr(execution_dataset, name)
            if not trading_frame.index.equals(execution_frame.index):
                raise ValueError(
                    f"The {side} execution dataset has a different timestamp index "
                    f"for '{name}'."
                )

        for name in cls._AUXILIARY_SERIES_NAMES:
            s1 = getattr(trading_dataset, name, None)
            s2 = getattr(execution_dataset, name, None)

            if s1 is None or s2 is None:
                if s1 is not s2:
                    raise ValueError(
                        f"The {side} execution dataset does not match the trading "
                        f"dataset for '{name}'."
                    )
            elif not s1.equals(s2):
                raise ValueError(
                    f"The {side} execution dataset differs from the trading dataset "
                    f"for '{name}'."
                )

        for name in ("ctd_contracts", "fut_contracts", "date_to_slice"):
            trading_value = getattr(trading_dataset, name, None)
            execution_value = getattr(execution_dataset, name, None)
            if not cls._values_equal(trading_value, execution_value):
                raise ValueError(
                    f"The {side} execution dataset differs from the trading dataset "
                    f"for '{name}'."
                )

    @staticmethod
    def _values_equal(left: Any, right: Any) -> bool:
        if isinstance(left, (pd.Series, pd.DataFrame)):
            return isinstance(right, type(left)) and left.equals(right)  # type: ignore
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            try:
                return bool(np.array_equal(left, right, equal_nan=True))
            except (TypeError, ValueError):
                return False
        try:
            result = left == right
            if isinstance(result, (bool, np.bool_)):
                return bool(result)
            return bool(np.all(result))
        except (TypeError, ValueError):
            return False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        observation, _ = super().reset(seed=seed, options=options)
        self.last_execution_request = None
        self.last_execution_result = None
        self.last_transition_reward = None
        return observation, self._get_info()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid trading action: '{action}'")
        if self.terminated or self.truncated:
            raise RuntimeError("step() called after the trading episode has ended; call reset().")

        self.prev_position = self.curr_position
        target_position = self._act_to_pos(int(action))
        self.last_execution_request = None
        self.last_execution_result = None
        self.last_transition_reward = None

        curr_t = self.t
        next_t = self._next_t
        # current_mid_basis = self._compute_basis_mid(curr_t)
        next_mid_basis = self._compute_basis_mid(next_t)

        if target_position != self.prev_position:
            request, result = self._execute_position_change(
                previous_position=self.prev_position,
                target_position=target_position,
                curr_t=curr_t,
                next_t=next_t,
            )
            self.last_execution_request = request
            self.last_execution_result = result
            reward = self._compute_execution_aware_reward(
                target_position=target_position,
                next_mid_basis=next_mid_basis,
                execution_result=result,
            )
            self.last_transition_reward = float(reward)
        else:
            # No transaction: preserve the original mid-to-mid reward.
            reward = self._compute_gross_reward(curr_t, next_t, target_position)

        # Executable transaction prices replace the explicit spread-cost term.
        self.curr_position = target_position
        self.reward = reward
        self.gross_reward = reward
        self.cost = 0.0

        self.t = next_t
        self.terminated = self._is_last_mrkt_t
        self.truncated = False

        observation = self._get_observation()
        return observation, self.reward, self.terminated, self.truncated, self._get_info()

    def _execute_position_change(
        self,
        *,
        previous_position: int,
        target_position: int,
        curr_t: int,
        next_t: int,
    ) -> tuple[ExecutionRequest, ExecutionResult]:
        assert self.ep_dataset is not None

        timestamp = self.ep_dataset.market_features.index[curr_t]
        next_timestamp = self.ep_dataset.market_features.index[next_t]
        interval_seconds = int((next_timestamp - timestamp).total_seconds())
        delta_position = target_position - previous_position
        side: config.LobSide = "bid" if delta_position > 0 else "ask"
        quantity = abs(delta_position) * self.ep_dataset.ctd_contracts
        request = ExecutionRequest(side=side, timestamp=timestamp, quantity=quantity)

        execution_env: VecEnv
        policy: ExecutionPolicy
        match side:
            case "bid":
                execution_env = self.bid_execution_env
                policy = self.bid_execution_policy
            case "ask":
                execution_env = self.ask_execution_env
                policy = self.ask_execution_policy
            case _:
                raise ValueError(side)

        episode_sec = execution_env.get_attr("config")[0].episode_sec
        if interval_seconds < episode_sec:
            return request, self._immediate_market_execution(request)

        # VecEnv.set_options applies these options to the underlying Gymnasium
        # environment on its next reset. VecNormalize, if present, handles
        # observation normalization through the normal SB3 VecEnv API.
        # self._set_execution_reset_options(execution_env, {"opening_time": timestamp})
        execution_env.set_options({"opening_time": timestamp})
        observation = execution_env.reset()
        done = False
        terminal_info: dict[str, Any] | None = None

        while not done:
            action, _ = policy.predict(
                observation,
                deterministic=True,
            )
            action_array = np.asarray(action)
            if action_array.size != 1:
                raise ValueError(
                    "Execution policy must return one discrete action per prediction; "
                    f"received shape {action_array.shape}."
                )

            observation, _, dones, infos = execution_env.step(
                np.asarray([int(action_array.item())])
            )
            done = bool(dones[0])
            if done:
                # SB3 VecEnv auto-resets completed environments. The info from
                # the terminal transition is therefore the reliable result source.
                terminal_info = infos[0]

        if terminal_info is None:
            raise RuntimeError("Execution episode ended without terminal info.")
        result = self._result_from_info(terminal_info, side)
        if result.execution_time < timestamp or result.execution_time > next_timestamp:
            raise RuntimeError(
                "Execution time falls outside the current trading interval: "
                f"{timestamp} to {next_timestamp}; got {result.execution_time}."
            )
        return request, result

    # @staticmethod
    # def _set_execution_reset_options(execution_env: VecEnv, options: dict[str, Any]) -> None:
    #     """Set reset options on the underlying VecEnv that consumes them.

    #     Some SB3 wrappers, including VecNormalize, inherit ``set_options`` but
    #     call ``venv.reset()`` without forwarding their own stored options. Set
    #     options on the innermost VecEnv (normally DummyVecEnv) instead.
    #     """
    #     base_env = execution_env
    #     while isinstance(getattr(base_env, "venv", None), VecEnv):
    #         base_env = base_env.venv
    #     base_env.set_options(options)

    @staticmethod
    def _result_from_info(info: dict[str, Any], side: config.LobSide) -> ExecutionResult:
        status = info.get("status")
        execution_price = info.get("execution_price")
        execution_time = info.get("execution_time")
        quantity = info.get("quantity")
        if status not in {"market", "limit", "forced"}:
            raise RuntimeError(f"Terminal execution info has invalid status: {status!r}.")
        if execution_price is None or execution_time is None or quantity is None:
            raise RuntimeError("Terminal execution info is missing result fields.")
        if not isinstance(execution_time, pd.Timestamp):
            execution_time = pd.Timestamp(execution_time)
        limit_price = info.get("limit_price")
        return ExecutionResult(
            side=side,
            quantity=float(quantity),
            status=status,
            limit_price=None if limit_price is None else float(limit_price),
            execution_price=float(execution_price),
            execution_time=execution_time,
        )

    def _immediate_market_execution(self, request: ExecutionRequest) -> ExecutionResult:
        """Execute immediately at the CTD quote when the trading interval is short."""
        timestamp = request.timestamp
        if request.side == "bid":
            price = float(self.dataset.ctd_ask.loc[timestamp])
        else:
            price = float(self.dataset.ctd_bid.loc[timestamp])
        if not np.isfinite(price):
            raise ValueError(f"Invalid CTD executable quote at '{timestamp}'.")
        assert self.ep_dataset is not None
        return ExecutionResult(
            side=request.side,
            quantity=float(self.ep_dataset.ctd_contracts),
            status="forced",
            limit_price=None,
            execution_price=price,
            execution_time=timestamp,
        )

    def _compute_execution_aware_reward(
        self,
        *,
        target_position: int,
        next_mid_basis: float,
        execution_result: ExecutionResult,
    ) -> float:
        """Use execution basis as the reference for a non-flat target position.

        The original flat-target convention is preserved: any transition to flat
        receives zero reward. Entries and reversals use the same direct formula;
        the previous position is not split into a separate exit component.
        """
        if target_position == self._FLAT_POSITION:
            return 0.0
        executed_basis = self._compute_executed_basis(execution_result)
        return float(target_position * (next_mid_basis - executed_basis))

    def _compute_executed_basis(self, execution_result: ExecutionResult) -> float:
        """Compute the package basis at the actual CTD execution timestamp.

        The CTD leg uses ``execution_price`` for both limit and market fills.
        The FUT leg is executed at bid when buying CTD, and at ask when selling CTD.
        """
        assert self.ep_dataset is not None
        timestamp = execution_result.execution_time
        if (
            timestamp not in self.dataset.fut_bid.index
            or timestamp not in self.dataset.fut_ask.index
        ):
            raise ValueError(
                f"FUT executable quotes are not available at execution time '{timestamp}'."
            )

        ctd_price = float(execution_result.execution_price)
        if not np.isfinite(ctd_price):
            raise ValueError(f"Invalid CTD transaction price at '{timestamp}'.")
        ctd_value = self.ep_dataset.ctd_contracts * (config.BTP.contract_size / 100) * ctd_price

        match execution_result.side:
            case "bid":
                fut_price = float(self.dataset.fut_bid.loc[timestamp])
            case "ask":
                fut_price = float(self.dataset.fut_ask.loc[timestamp])
            case _:
                raise ValueError(execution_result.side)

        if not np.isfinite(fut_price):
            raise ValueError(f"Invalid FUT executable quote at '{timestamp}'.")
        fut_value = self.ep_dataset.fut_contracts * (config.FBTP.contract_size / 100) * fut_price
        return float(ctd_value - fut_value)

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        request = self.last_execution_request
        result = self.last_execution_result
        info.update(
            {
                "execution_requested": request is not None,
                "execution_side": request.side if request is not None else None,
                "execution_status": result.status if result is not None else None,
                "execution_price": result.execution_price if result is not None else None,
                "execution_limit_price": result.limit_price if result is not None else None,
                "execution_time": result.execution_time if result is not None else None,
                "trading_transition_reward": self.last_transition_reward,
            }
        )
        return info

    def close(self) -> None:
        self.bid_execution_env.close()
        self.ask_execution_env.close()
        super().close()


if __name__ == "__main__":
    import warnings

    import numpy as np
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3 import PPO

    from thesis_project.rl.dataset import DatasetConfig, build_rl_dataset
    from thesis_project.rl.env_config import (
        BasisTradingEnvConfig,
        ExecutionEnvConfig,
    )
    from thesis_project.rl.env_factory_execution import make_evaluation_env
    from thesis_project.rl.env_trading import BasisTradingEnv
    from thesis_project.rl.env_trading_execution import (
        BasisTradingExecutionEnv,
    )

    warnings.filterwarnings(
        "ignore",
        message=r"WARN: A Box observation space minimum value is -infinity.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"WARN: A Box observation space maximum value is infinity.*",
        category=UserWarning,
    )

    trading_dataset = build_rl_dataset(
        DatasetConfig(
            ticker="fbtp",
            contract_mode="round",
            market_set="dummy",
            calendar_set="default",
            calendar_enc_set="default",
        )
    )

    execution_dataset = build_rl_dataset(
        DatasetConfig(
            ticker="fbtp",
            contract_mode="round",
            market_set="xgb_cls",
            calendar_set="default",
            calendar_enc_set="default",
        )
    )

    trading_config = BasisTradingEnvConfig(
        reset_mode="random",
        price_mode="quoted",
        persistence_min=10,
    )

    execution_config = ExecutionEnvConfig(
        reset_mode=None,
        horizon_min=10,
        step_sec=10,
        max_n_tick=10,
        tick_size=0.01,
    )

    trading_env = BasisTradingEnv(trading_dataset, trading_config)

    run = 3
    bs = 64
    cr = 0.2
    seed = 892
    root = config.RES_EXP_DIR / "fbtp" / "rl-execution" / str(run).zfill(3)
    filename = f"bs_{bs}_cr_{cr}_{seed}"

    bid_env = make_evaluation_env(
        execution_dataset,
        execution_config,
        side="bid",
        normalize=True,
        path=root / f"bid_{filename}_vecnormalize.pkl",
    )
    ask_env = make_evaluation_env(
        execution_dataset,
        execution_config,
        side="ask",
        normalize=True,
        path=root / f"ask_{filename}_vecnormalize.pkl",
    )
    # bid_env = BidExecutionEnv(execution_dataset, execution_config)
    # ask_env = AskExecutionEnv(execution_dataset, execution_config)

    # Check the standalone Gymnasium environments.
    for name, env in [
        ("Trading", trading_env),
        ("Bid execution", bid_env),
        ("Ask execution", ask_env),
    ]:
        check_env(
            env,
            skip_render_check=True,
            skip_close_check=True,
        )
        print(f"{name} environment checked.")

    bid_agent = PPO.load(root / f"bid_{filename}.zip")
    ask_agent = PPO.load(root / f"ask_{filename}.zip")

    # Adapt these arguments to the actual constructor.
    env = BasisTradingExecutionEnv(
        dataset=trading_dataset,
        env_config=trading_config,
        bid_execution_env=bid_env,
        ask_execution_env=ask_env,
        bid_execution_policy=bid_agent,
        ask_execution_policy=ask_agent,
    )

    check_env(
        env,
        skip_render_check=True,
        skip_close_check=True,
    )
    print("Execution-aware trading env checked.")
