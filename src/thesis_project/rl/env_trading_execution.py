from typing import Any, Protocol

import numpy as np

from thesis_project import config
from thesis_project.rl.dataset import EpDataset, RLDataset
from thesis_project.rl.env_config import BasisTradingEnvConfig
from thesis_project.rl.env_execution import (
    AskExecutionEnv,
    BidExecutionEnv,
    ExecutionEnv,
    ExecutionRequest,
    ExecutionResult,
)
from thesis_project.rl.env_trading import BasisTradingEnv


# NOTE:
# Do we actually need an apposite class for the execution agents?
# Is not enough to pass in input objects that has a predict() method?
# Please explain why we need this
class ExecutionPolicy(Protocol):
    """Minimal inference interface required from a trained execution policy."""

    def predict(self, observation: Any, *, deterministic: bool = True) -> Any: ...


class BasisTradingExecutionEnv(BasisTradingEnv):
    def __init__(
        self,
        dataset: RLDataset,
        env_config: BasisTradingEnvConfig,
        *,
        bid_execution_env: BidExecutionEnv,
        ask_execution_env: AskExecutionEnv,
        bid_execution_policy: ExecutionPolicy,
        ask_execution_policy: ExecutionPolicy,
        deterministic_execution: bool = True,
        bid_observation_normalizer: Any | None = None,
        ask_observation_normalizer: Any | None = None,
    ) -> None:
        super().__init__(dataset, env_config)

        self.bid_execution_env = bid_execution_env
        self.ask_execution_env = ask_execution_env
        self.bid_execution_policy = bid_execution_policy
        self.ask_execution_policy = ask_execution_policy
        self.deterministic_execution = deterministic_execution
        # Optional VecNormalize-like objects. Supply these when the execution
        # policies were trained on normalized observations. Their training mode
        # should be disabled so running statistics are not changed during trading.
        # NOTE:
        # I agree with the observation on the normalizers, of course they should
        # be freezed. However, I am wondering whether we should wrap the
        # execution agents before passing them here, what is the benefit of
        # making them arrive here? Also are we actually using them?
        self.bid_observation_normalizer = bid_observation_normalizer
        self.ask_observation_normalizer = ask_observation_normalizer

        self.last_execution_request: ExecutionRequest | None = None
        self.last_execution_result: ExecutionResult | None = None
        self.last_execution_reward: float | None = None
        self.last_mark_to_market_reward: float = 0.0

        for name, execution_env in (
            ("bid", self.bid_execution_env),
            ("ask", self.ask_execution_env),
        ):
            # NOTE:
            # Why we need the dataset to be equal? Is there an important reason?
            # Actually I may use execution agent trained on a different dataset
            # in terms of features, in terms of timestamps they should coincide
            # of course
            if execution_env.dataset is not dataset:
                raise ValueError(
                    f"The {name} execution environment must use the same RLDataset "
                    "instance as the trading environment."
                )
            # NOTE:
            # Here I would enforce directly the equality
            if execution_env.config.episode_sec > self.config.persistence_sec:
                raise ValueError(
                    f"The {name} execution horizon ({execution_env.config.episode_sec}s) "
                    f"exceeds the trading persistence interval "
                    f"({self.config.persistence_sec}s)."
                )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        observation, _ = super().reset(seed=seed, options=options)
        self.last_execution_request = None
        self.last_execution_result = None
        self.last_execution_reward = None
        self.last_mark_to_market_reward = 0.0

        return observation, self._get_info()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid trading action: '{action}'")

        if self.terminated or self.truncated:
            raise RuntimeError("step() called after the trading episode has ended; call reset().")

        self.prev_position = self.curr_position
        # NOTE:
        # Do we need do distinguish target_position from curr_position?
        target_position = self._act_to_pos(int(action))
        self.last_execution_request = None
        self.last_execution_result = None
        self.last_execution_reward = None
        self.last_mark_to_market_reward = 0.0

        curr_t = self.t
        next_t = self._next_t
        curr_mid_basis = self._compute_basis_mid(curr_t)
        next_mid_basis = self._compute_basis_mid(next_t)

        if target_position != self.prev_position:
            request, result = self._execute_position_change(
                prev_position=self.prev_position,
                target_position=target_position,
                curr_t=curr_t,
                next_t=next_t,
            )
            self.last_execution_request = request
            self.last_execution_result = result
            self.last_execution_reward = self._compute_execution_aware_reward(
                prev_position=self.prev_position,
                target_position=target_position,
                curr_mid_basis=curr_mid_basis,
                next_mid_basis=next_mid_basis,
                execution_result=result,
            )
            reward = self.last_execution_reward
            self.last_mark_to_market_reward = self._compute_mark_to_market_component(
                prev_position=self.prev_position,
                target_position=target_position,
                curr_mid_basis=curr_mid_basis,
                next_mid_basis=next_mid_basis,
            )
        else:
            # No transaction: retain the baseline mid-to-mid reward convention.
            reward = self._compute_gross_reward(curr_t, next_t, target_position)
            self.last_mark_to_market_reward = reward

        # Executable transaction prices replace the explicit spread penalty.
        self.curr_position = target_position
        self.reward = float(reward)
        self.gross_reward = float(reward)
        self.cost = 0.0

        self.t = next_t
        self.terminated = self._is_last_mrkt_t
        self.truncated = False

        observation = self._get_observation()
        info = self._get_info()
        return observation, self.reward, self.terminated, self.truncated, info

    def _execute_position_change(
        self,
        *,
        prev_position: int,
        target_position: int,
        curr_t: int,
        next_t: int,
    ) -> tuple[ExecutionRequest, ExecutionResult]:
        assert isinstance(self.ep_dataset, EpDataset)

        curr_timestamp = self.ep_dataset.market_features.index[curr_t]
        next_timestamp = self.ep_dataset.market_features.index[next_t]
        interval_seconds = int((next_timestamp - curr_timestamp).total_seconds())
        delta_position = target_position - prev_position
        # NOTE:
        # A simple dict + helper for such things would be better
        side: config.LobSide = "bid" if delta_position > 0 else "ask"
        quantity = abs(delta_position) * self.ep_dataset.ctd_contracts
        request = ExecutionRequest(side=side, timestamp=curr_timestamp, quantity=quantity)

        execution_env: ExecutionEnv
        policy: ExecutionPolicy
        # NOTE:
        # I prefer to use match-case in siutation like this
        if side == "bid":
            execution_env = self.bid_execution_env
            policy = self.bid_execution_policy
            observation_normalizer = self.bid_observation_normalizer
        else:
            execution_env = self.ask_execution_env
            policy = self.ask_execution_policy
            observation_normalizer = self.ask_observation_normalizer

        # A partial final interval cannot host the configured execution episode.
        # Execute immediately at the current executable quote instead of letting
        # an execution episode spill beyond the trading decision grid.
        # NOTE:
        # I agree with the general idea, I was wondering whether it is better to
        # silently execute at market or drop an error, because, in principle, this
        # is not something that should happen. What do you think?
        if interval_seconds < execution_env.config.episode_sec:
            result = self._immediate_market_execution(request)
            return request, result

        # NOTE:
        # If we decide to use the already wrapped envs, we can still do this
        # using the method 'set_options' given by VecEnv. You can check this in
        # sb3 docs
        observation, _ = execution_env.reset(options={"opening_time": curr_timestamp})
        observation = self._normalize_execution_observation(observation, observation_normalizer)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = policy.predict(
                observation,
                deterministic=self.deterministic_execution,
            )
            action_array = np.asarray(action)
            if action_array.size != 1:
                raise ValueError(
                    "Execution policy must return one discrete action per prediction; "
                    f"received shape {action_array.shape}."
                )
            observation, _, terminated, truncated, _ = execution_env.step(int(action_array.item()))
            # NOTE:
            # If we decide to use the already wrapped envs, we can still do this
            # using the method 'set_options' given by VecEnv. You can check this
            # in sb3 docs
            observation = self._normalize_execution_observation(observation, observation_normalizer)

        result = execution_env.result
        if result is None:
            raise RuntimeError("Execution episode terminated without an ExecutionResult.")
        if result.side != side:
            raise RuntimeError(
                f"Execution result side '{result.side}' does not match request side '{side}'."
            )
        if result.execution_time < curr_timestamp or result.execution_time > next_timestamp:
            raise RuntimeError(
                "Execution time falls outside the current trading interval: "
                f"{curr_timestamp} to {next_timestamp}; got {result.execution_time}."
            )
        return request, result

    # NOTE:
    # I see here is where the normalization is happening. I still think it is
    # better to use the previously wrapped execution envs instead of handling
    # the normalization explicitly here
    @staticmethod
    def _normalize_execution_observation(
        observation: dict[str, np.ndarray], normalizer: Any | None
    ) -> dict[str, np.ndarray]:
        if normalizer is None:
            return observation
        normalized = normalizer.normalize_obs(observation)
        return {key: np.asarray(value) for key, value in normalized.items()}

    def _immediate_market_execution(self, request: ExecutionRequest) -> ExecutionResult:
        """Return a terminal market execution for a shortened final interval."""
        timestamp = request.timestamp

        # NOTE:
        # I prefer to use match-case in siutation like this
        if request.side == "bid":
            price = float(self.dataset.ctd_ask.loc[timestamp])
        else:
            price = float(self.dataset.ctd_bid.loc[timestamp])

        if not np.isfinite(price):
            raise ValueError(f"Invalid CTD executable quote at '{timestamp}'.")

        assert isinstance(self.ep_dataset, EpDataset)
        return ExecutionResult(
            side=request.side,
            # NOTE:
            # ctd_contracts is already a flot no need to cast
            quantity=float(self.ep_dataset.ctd_contracts),
            status="forced",
            limit_price=None,
            execution_price=price,
            execution_time=timestamp,
        )

    def _compute_execution_aware_reward(
        self,
        *,
        prev_position: int,
        target_position: int,
        curr_mid_basis: float,
        next_mid_basis: float,
        execution_result: ExecutionResult,
    ) -> float:
        """Compute reward using executable transaction prices and mid marks.

        The established flat-target convention is retained: transitions whose
        target is flat receive zero position-based reward. A reversal includes
        the old position's exit component and the new position's entry component.
        """
        if target_position == self._FLAT_POSITION:
            return 0.0

        executed_basis = self._compute_executed_basis(
            execution_result=execution_result,
            ctd_trade_side=execution_result.side,
        )

        if prev_position == self._FLAT_POSITION:
            # Entry: executable basis -> next midpoint mark.
            return target_position * (next_mid_basis - executed_basis)

        if prev_position == target_position:
            # Normally handled by the no-trade branch; retained for completeness.
            return target_position * (next_mid_basis - curr_mid_basis)

        # Reversal: close the old position, then open the new one. The actual
        # CTD transaction direction determines the executable package quote.
        exit_reward = prev_position * (executed_basis - curr_mid_basis)
        entry_reward = target_position * (next_mid_basis - executed_basis)
        return exit_reward + entry_reward

    def _compute_executed_basis(
        self,
        *,
        execution_result: ExecutionResult,
        ctd_trade_side: config.LobSide,
    ) -> float:
        """Compute the transaction package basis at the actual execution time.

        Buying CTD is paired with selling FUT at bid; selling CTD is paired with
        buying FUT at ask. The CTD execution result and FUT quote are both scaled
        using the same contract-value convention as the baseline midpoint basis.
        """
        assert isinstance(self.ep_dataset, EpDataset)
        timestamp = execution_result.execution_time
        if (
            timestamp not in self.dataset.fut_bid.index
            or timestamp not in self.dataset.fut_ask.index
        ):
            raise ValueError(
                f"FUT executable quotes are not available at execution time '{timestamp}'."
            )

        # For a passive fill, the transaction is booked at the submitted limit
        # price. ExecutionResult.execution_price stores the observed opposite
        # quote at the fill timestamp, as used by the execution environment's
        # diagnostics; market/forced executions use that field as the transaction
        # price directly.
        # NOTE:
        # Are you sure about this interpretation? We decide that in the execution
        # envs the reard is based on the limit prices quoted not the actual
        # execution price
        # But we also said that the trading agent should instead use the actual execution
        # prices to compute the basis and thus the reward. Please review this point
        if execution_result.status == "limit":
            if execution_result.limit_price is None:
                raise ValueError("Limit execution result is missing its limit price.")
            ctd_transaction_price = execution_result.limit_price
        else:
            ctd_transaction_price = execution_result.execution_price

        ctd_value = (
            self.ep_dataset.ctd_contracts * (config.BTP.contract_size / 100) * ctd_transaction_price
        )
        if ctd_trade_side == "bid":
            fut_price = float(self.dataset.fut_bid.loc[timestamp])
        else:
            fut_price = float(self.dataset.fut_ask.loc[timestamp])
        if not np.isfinite(fut_price):
            raise ValueError(f"Invalid FUT executable quote at '{timestamp}'.")
        fut_value = self.ep_dataset.fut_contracts * (config.FBTP.contract_size / 100) * fut_price
        return float(ctd_value - fut_value)

    # NOTE:
    # DO we really need this? Is not the same thing available from the parent
    # class?
    def _compute_mark_to_market_component(
        self,
        *,
        prev_position: int,
        target_position: int,
        curr_mid_basis: float,
        next_mid_basis: float,
    ) -> float:
        """Return the mid-to-mid component for logging/diagnostics."""
        if target_position == self._FLAT_POSITION:
            return 0.0
        if prev_position == self._FLAT_POSITION:
            return target_position * (next_mid_basis - curr_mid_basis)
        return target_position * (next_mid_basis - curr_mid_basis)

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        request = self.last_execution_request
        result = self.last_execution_result
        info.update(
            {
                "execution_requested": request is not None,
                "execution_side": request.side if request is not None else None,
                "execution_requested_quantity": request.quantity if request is not None else None,
                "execution_status": result.status if result is not None else None,
                "execution_price": result.execution_price if result is not None else None,
                "execution_transaction_price": (
                    (result.limit_price if result.status == "limit" else result.execution_price)
                    if result is not None
                    else None
                ),
                "execution_time": result.execution_time if result is not None else None,
                "execution_result_quantity": result.quantity if result is not None else None,
                "execution_reward": self.last_execution_reward,
                "mark_to_market_reward": self.last_mark_to_market_reward,
            }
        )
        return info

    def close(self) -> None:
        # The execution environments are supplied by the caller. Close them here
        # so vectorized training/evaluation does not leave nested envs open.
        self.bid_execution_env.close()
        self.ask_execution_env.close()
        super().close()
