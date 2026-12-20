import multiprocessing as mp
from typing import Optional, List, Dict, Callable, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from abc import ABC, abstractmethod
from Brain.Common.env_components import BasicState
from Brain.Common.DataFeature import Prices, OriginalDataFeature, VOL_FLOOR, VOL_LONG_SPAN


PORTFOLIO_FEATURE_DIM: int = 3
DEFAULT_PORTFOLIO_PNL_SIGMA_SCALE: float = 4.0
DEFAULT_PORTFOLIO_DD_SIGMA_SCALE: float = 4.0


def compute_causal_ewma_var(
    closes: np.ndarray,
    vol_alpha: float = 2.0 / (float(VOL_LONG_SPAN) + 1.0),
) -> float:
    """Computes strictly causal EWMA RMS return variance over historical closes."""
    window_closes = np.maximum(np.asarray(closes, dtype=np.float64), 1e-8)
    if window_closes.size < 2:
        return float(VOL_FLOOR * VOL_FLOOR)
    log_rets = np.log(window_closes[1:] / window_closes[:-1])
    sq_rets = log_rets * log_rets
    ewma_var = float(sq_rets[0])
    one_minus_alpha = 1.0 - float(vol_alpha)
    alpha = float(vol_alpha)
    for r_sq in sq_rets[1:]:
        ewma_var = one_minus_alpha * ewma_var + alpha * float(r_sq)
    return ewma_var


def compute_causal_sigma(
    closes: np.ndarray,
    vol_alpha: float = 2.0 / (float(VOL_LONG_SPAN) + 1.0),
) -> float:
    """Returns strictly causal ex-ante volatility sigma floored at VOL_FLOOR."""
    ewma_var = compute_causal_ewma_var(closes, vol_alpha=vol_alpha)
    return max(float(np.sqrt(max(ewma_var, 0.0))), float(VOL_FLOOR))


def encode_portfolio_features(
    position: float,
    prev_close: float,
    avg_entry_price: float,
    peak_close_price: float,
    sigma_prev: float,
    pnl_sigma_scale: float = DEFAULT_PORTFOLIO_PNL_SIGMA_SCALE,
    dd_sigma_scale: float = DEFAULT_PORTFOLIO_DD_SIGMA_SCALE,
) -> Tuple[float, float, float]:
    """
    Encodes strictly causal, volatility-normalized, O(1)-bounded 3D portfolio state:
      [position in [0, 1], unrealized_pnl_z in (-1, 1), trailing_dd_z in [0, 1)].
    """
    pos = float(np.clip(position, 0.0, 1.0))  # Clipped position ratio in [0, 1]
    if pos <= 0.0:
        return 0.0, 0.0, 0.0

    safe_close = max(float(prev_close), 1e-8)
    safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))  # Previous causal volatility standard deviation (floored at VOL_FLOOR)
    assert np.isfinite(safe_sigma) and safe_sigma > 0.0, (
        f"Invalid causal sigma_prev: {sigma_prev}"
    )
    pnl_scale = float(pnl_sigma_scale)  # Volatility standard deviation scale factor for unrealized profit and loss
    dd_scale = float(dd_sigma_scale)  # Volatility standard deviation scale factor for trailing drawdown
    assert np.isfinite(pnl_scale) and pnl_scale > 0.0, (
        f"pnl_sigma_scale must be finite and > 0.0, got {pnl_sigma_scale}"
    )
    assert np.isfinite(dd_scale) and dd_scale > 0.0, (
        f"dd_sigma_scale must be finite and > 0.0, got {dd_sigma_scale}"
    )

    if avg_entry_price > 0.0:
        unrl_log_ret = float(np.log(safe_close / max(float(avg_entry_price), 1e-8)))  # Unrealized logarithmic return from average entry price
        pnl_z = float(np.tanh(unrl_log_ret / (pnl_scale * safe_sigma)))  # Volatility-normalized unrealized profit and loss z-score compressed by tanh into (-1, 1)
    else:
        pnl_z = 0.0

    if peak_close_price > 0.0:
        dd_log = max(0.0, float(np.log(max(float(peak_close_price), 1e-8) / safe_close)))  # Logarithmic drawdown from peak close price
        dd_z = float(np.tanh(dd_log / (dd_scale * safe_sigma)))  # Volatility-normalized trailing drawdown z-score compressed by tanh into [0, 1)
    else:
        dd_z = 0.0

    return pos, pnl_z, dd_z


class State_time_step(BasicState):
    def __init__(
        self,
        bars_count: int,
        commission_perc: float,
        model_train: bool,
        default_slippage: float,
        N_steps: int,
        deadzone_threshold: float,
        rebalance_threshold: float,
        w1_step_return: float,
        w2_downside_ratio: float,
        downside_clip_sigma: float,
        weight_scale: float,
        w3_dd_ratio: float,
        w4_profit_run_ratio: float,
        portfolio_pnl_sigma_scale: float,
        portfolio_dd_sigma_scale: float,
    ):
        super().__init__(
            bars_count=bars_count,
            commission_perc=commission_perc,
            model_train=model_train,
            default_slippage=default_slippage,
            N_steps=N_steps,
        )
        assert np.isfinite(float(w2_downside_ratio)) and float(w2_downside_ratio) >= 0.0, (
            f"w2_downside_ratio must be finite and >= 0.0, got {w2_downside_ratio}"
        )
        assert np.isfinite(float(w3_dd_ratio)) and float(w3_dd_ratio) >= 0.0, (
            f"w3_dd_ratio must be finite and >= 0.0, got {w3_dd_ratio}"
        )
        assert np.isfinite(float(w4_profit_run_ratio)) and float(w4_profit_run_ratio) >= 0.0, (
            f"w4_profit_run_ratio must be finite and >= 0.0, got {w4_profit_run_ratio}"
        )
        assert np.isfinite(float(downside_clip_sigma)) and float(downside_clip_sigma) > 0.0, (
            f"downside_clip_sigma must be finite and > 0.0, got {downside_clip_sigma}"
        )
        assert np.isfinite(float(weight_scale)) and float(weight_scale) > 0.0, (
            f"weight_scale must be finite and > 0.0, got {weight_scale}"
        )
        assert (
            np.isfinite(float(portfolio_pnl_sigma_scale))
            and float(portfolio_pnl_sigma_scale) > 0.0
        ), (
            f"portfolio_pnl_sigma_scale must be finite and > 0.0, got {portfolio_pnl_sigma_scale}"
        )
        assert (
            np.isfinite(float(portfolio_dd_sigma_scale))
            and float(portfolio_dd_sigma_scale) > 0.0
        ), (
            f"portfolio_dd_sigma_scale must be finite and > 0.0, got {portfolio_dd_sigma_scale}"
        )

        self.deadzone_threshold = deadzone_threshold
        self.rebalance_threshold = rebalance_threshold
        self.downside_clip_sigma = float(downside_clip_sigma)
        self.portfolio_pnl_sigma_scale = float(portfolio_pnl_sigma_scale)
        self.portfolio_dd_sigma_scale = float(portfolio_dd_sigma_scale)
        self._vol_alpha = 2.0 / (float(VOL_LONG_SPAN) + 1.0)
        self._ewma_var = float(VOL_FLOOR * VOL_FLOOR)

        self.weights = {
            "weight_scale": float(weight_scale),
            "w1_step_return": float(w1_step_return),
            "w2_downside_ratio": float(w2_downside_ratio),
            "w3_dd_ratio": float(w3_dd_ratio),
            "w4_profit_run_ratio": float(w4_profit_run_ratio),
        }

        # 狀態變數初始化
        self.position = 0.0
        self.avg_entry_price = 0.0
        self.peak_close_price = 0.0
        self.trailing_dd = 0.0
        self.game_steps = 0
        self._prev_close = 0.0

        # Per-step & episode diagnostic accounting attributes
        self.last_step_return = 0.0
        self.last_gross_return = 0.0
        self.last_cost = 0.0
        self.last_turnover = 0.0
        self.last_traded = False
        self.last_downside_penalty = 0.0
        self.last_dd_penalty = 0.0
        self.last_profit_run_bonus = 0.0
        self.cum_log_return = 0.0
        self.equity = 1.0
        self.net_pnl_pct = 0.0

    def set_commission(self, commission_perc: float):
        """
        Dynamically updates commission rate for curriculum annealing.
        """
        val = float(commission_perc)
        assert np.isfinite(val) and val >= 0.0, (
            f"commission_perc must be finite and >= 0.0, got {commission_perc}"
        )
        self.commission_perc = val

    def set_slippage(self, default_slippage: float):
        """
        Dynamically updates slippage rate for curriculum annealing.
        """
        val = float(default_slippage)
        assert np.isfinite(val) and val >= 0.0, (
            f"default_slippage must be finite and >= 0.0, got {default_slippage}"
        )
        self.default_slippage = val

    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Dynamically updates downside risk penalty ratio w2 for curriculum annealing.
        """
        val = float(w2_downside_ratio)
        assert np.isfinite(val) and val >= 0.0, (
            f"w2_downside_ratio must be finite and >= 0.0, got {w2_downside_ratio}"
        )
        self.weights["w2_downside_ratio"] = val

    def set_dd_ratio(self, w3_dd_ratio: float):
        """
        Dynamically updates trailing drawdown penalty ratio w3 for curriculum annealing.
        """
        val = float(w3_dd_ratio)
        assert np.isfinite(val) and val >= 0.0, (
            f"w3_dd_ratio must be finite and >= 0.0, got {w3_dd_ratio}"
        )
        self.weights["w3_dd_ratio"] = val

    def set_profit_run_ratio(self, w4_profit_run_ratio: float):
        """
        Dynamically updates profit-run new-high bonus ratio w4 for curriculum annealing.
        """
        val = float(w4_profit_run_ratio)
        assert np.isfinite(val) and val >= 0.0, (
            f"w4_profit_run_ratio must be finite and >= 0.0, got {w4_profit_run_ratio}"
        )
        self.weights["w4_profit_run_ratio"] = val

    def getStateShape(self):
        return self.bars_count, len(self.info_list) + PORTFOLIO_FEATURE_DIM

    def _init_causal_ewma_var(self) -> float:
        """
        Warms up strictly causal EWMA RMS return variance (matching VOL_LONG_SPAN,
        adjust=False) over historical closes strictly prior to self._offset.
        Uses only self._prices.close[start : self._offset] with zero look-ahead.
        """
        start = max(0, self._offset - self.bars_count)
        return compute_causal_ewma_var(
            self._prices.close[start : self._offset],
            vol_alpha=self._vol_alpha,
        )

    def _current_sigma_prev(self) -> float:
        """Returns causal ex-ante volatility sigma_{t-1} floored at VOL_FLOOR."""
        return max(float(np.sqrt(max(self._ewma_var, 0.0))), float(VOL_FLOOR))

    def reset(self, prices: Prices, offset: int):
        assert offset >= self.bars_count - 1
        self._prices = prices
        self._offset = offset
        self.position = 0.0
        self.avg_entry_price = 0.0
        self.peak_close_price = 0.0
        self.trailing_dd = 0.0
        self.game_steps = 0
        self._prev_close = float(self._prices.close[self._offset - 1])
        self._ewma_var = self._init_causal_ewma_var()
        self.last_step_return = 0.0
        self.last_gross_return = 0.0
        self.last_cost = 0.0
        self.last_turnover = 0.0
        self.last_traded = False
        self.last_downside_penalty = 0.0
        self.last_dd_penalty = 0.0
        self.last_profit_run_bonus = 0.0
        self.cum_log_return = 0.0
        self.equity = 1.0
        self.net_pnl_pct = 0.0

    def calculate_step_downside_penalty(
        self, gross_p_return: float, sigma_prev: float
    ) -> float:
        """
        Computes a strictly Markovian, causal-volatility-normalized, C^1 Huberized
        quadratic downside risk penalty in linear return units:

            x = max(0, -gross_p_return) / sigma_prev
            h_C(x) = x^2                if x <= C
                   = 2 * C * x - C^2    if x > C
            penalty = h_C(x) * sigma_prev

        Evaluated on mark-to-market gross_p_return so exit friction never triggers
        spurious downside penalties. Strictly convex in position p for x <= C,
        inducing scale-invariant interior position sizing p* in (0, 1).
        """
        if self.weights["w2_downside_ratio"] <= 0.0 or gross_p_return >= 0.0:
            return 0.0

        safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))
        assert np.isfinite(safe_sigma) and safe_sigma > 0.0, (
            f"Invalid causal sigma_prev: {sigma_prev}"
        )

        loss = max(0.0, -float(gross_p_return))
        z_down = loss / safe_sigma
        c = self.downside_clip_sigma
        if z_down <= c:
            huber_sq = z_down * z_down
        else:
            huber_sq = 2.0 * c * z_down - c * c

        return float(huber_sq * safe_sigma)

    def calculate_step_dd_penalty(
        self,
        target_pos: float,
        new_dd: float,
        prev_dd: float,
        sigma_prev: float,
    ) -> float:
        """
        Quadratic-depth marginal trailing drawdown penalty in linear return units:
            dd_pen_t = p_t * tanh(dd_t / (K_dd * sigma_{t-1}))^2 * max(0, dd_t - dd_{t-1})
        Quadratic depth suppresses penalty on mild normal pullbacks (~4x smaller at 1 sigma)
        while heavily penalizing deep bag-holding drawdowns. Zero on flat exit or new highs.
        """
        if self.weights["w3_dd_ratio"] <= 0.0 or target_pos <= 0.0:
            return 0.0
        delta_dd_pos = max(0.0, float(new_dd) - float(prev_dd))
        if delta_dd_pos <= 0.0:
            return 0.0
        safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))
        assert np.isfinite(safe_sigma) and safe_sigma > 0.0, (
            f"Invalid causal sigma_prev: {sigma_prev}"
        )
        dd_depth = float(
            np.tanh(
                max(0.0, float(new_dd))
                / (self.portfolio_dd_sigma_scale * safe_sigma)
            )
        )
        return float(target_pos * (dd_depth * dd_depth) * delta_dd_pos)

    def calculate_step_profit_run_bonus(
        self,
        target_pos: float,
        close_price: float,
        avg_entry_price: float,
        prev_peak_close_price: float,
        sigma_prev: float,
    ) -> float:
        """
        Path-conditional profit-run bonus in linear return units:
            run_bonus_t = p_t * tanh(unrl_t / (K_pnl * sigma_{t-1})) * max(0, log(C_t / hwm_ref))
        where hwm_ref = max(avg_entry_price, prev_peak_close_price).
        Activates ONLY when strictly in profit AND breaking a new closing high.
        Zero when flat, underwater, or below prior high-water mark (anti-churn & anti-gambling).
        """
        if (
            self.weights["w4_profit_run_ratio"] <= 0.0
            or target_pos <= 0.0
            or avg_entry_price <= 0.0
        ):
            return 0.0
        hwm_ref = max(float(avg_entry_price), float(prev_peak_close_price), 1e-8)
        safe_close = max(float(close_price), 1e-8)
        if safe_close <= hwm_ref:
            return 0.0
        delta_hwm = float(np.log(safe_close / hwm_ref))
        unrl_log_ret = float(np.log(safe_close / max(float(avg_entry_price), 1e-8)))
        safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))
        assert np.isfinite(safe_sigma) and safe_sigma > 0.0, (
            f"Invalid causal sigma_prev: {sigma_prev}"
        )
        pnl_depth = float(
            np.tanh(
                max(0.0, unrl_log_ret)
                / (self.portfolio_pnl_sigma_scale * safe_sigma)
            )
        )
        return float(target_pos * pnl_depth * delta_hwm)

    def step(self, action: float):
        """
        Executes a single continuous Long-Only [0.0, 1.0] market-open rebalance step
        with exact simple-to-log portfolio equity compounding.
        """
        clipped_action = float(np.clip(action, 0.0, 1.0))
        if clipped_action <= self.deadzone_threshold:
            candidate_pos = 0.0
        else:
            candidate_pos = clipped_action

        open_price = max(float(self._prices.open[self._offset]), 1e-8)
        close_price = max(float(self._prices.close[self._offset]), 1e-8)
        safe_prev_close = max(float(self._prev_close), 1e-8)
        prev_pos = float(self.position)

        # Rebalance deadzone filter for Long-Only [0.0, 1.0]
        if prev_pos == 0.0 or candidate_pos == 0.0:
            target_pos = candidate_pos
        elif abs(candidate_pos - prev_pos) < self.rebalance_threshold:
            target_pos = prev_pos
        else:
            target_pos = candidate_pos

        delta_p = target_pos - prev_pos
        friction_rate = self.commission_perc + self.default_slippage

        self.position = target_pos

        # Exact simple-to-log portfolio equity compounding
        gap_simple_ret = (open_price - safe_prev_close) / safe_prev_close
        bar_simple_ret = (close_price - open_price) / open_price

        m_gap = max(1.0 + prev_pos * gap_simple_ret, 1e-8)
        m_gross = max(m_gap * (1.0 + target_pos * bar_simple_ret), 1e-8)
        m_net = max(
            m_gap * (1.0 - abs(delta_p) * friction_rate) * (1.0 + target_pos * bar_simple_ret),
            1e-8,
        )

        gross_p_return = float(np.log(m_gross))
        current_p_return = float(np.log(m_net))

        effective_cost = float(max(0.0, gross_p_return - current_p_return))

        self.last_step_return = current_p_return
        self.last_gross_return = gross_p_return
        self.last_cost = effective_cost
        self.last_turnover = float(abs(delta_p))
        self.last_traded = bool(abs(delta_p) > 1e-8)
        self.cum_log_return += current_p_return
        self.equity = float(np.exp(self.cum_log_return))
        self.net_pnl_pct = float((self.equity - 1.0) * 100.0)

        # Evaluate causal ex-ante sigma_{t-1} BEFORE incorporating current bar close
        sigma_prev = self._current_sigma_prev()
        downside_penalty = self.calculate_step_downside_penalty(
            gross_p_return=gross_p_return,
            sigma_prev=sigma_prev,
        )
        self.last_downside_penalty = downside_penalty

        # Update weighted average entry price, closing high-water mark, and W3/W4 shaping
        prev_dd = float(self.trailing_dd)
        prev_peak = float(self.peak_close_price)
        if target_pos == 0.0:
            self.avg_entry_price = 0.0
            self.peak_close_price = 0.0
            new_dd = 0.0
            dd_penalty = 0.0
            profit_run_bonus = 0.0
        elif prev_pos == 0.0:
            self.avg_entry_price = open_price
            ref_prev_peak = open_price
            self.peak_close_price = max(open_price, close_price)
            new_dd = max(0.0, float(np.log(self.peak_close_price / close_price)))
            dd_penalty = self.calculate_step_dd_penalty(
                target_pos=target_pos,
                new_dd=new_dd,
                prev_dd=0.0,
                sigma_prev=sigma_prev,
            )
            profit_run_bonus = self.calculate_step_profit_run_bonus(
                target_pos=target_pos,
                close_price=close_price,
                avg_entry_price=self.avg_entry_price,
                prev_peak_close_price=ref_prev_peak,
                sigma_prev=sigma_prev,
            )
        else:
            if target_pos > prev_pos:
                added_size = target_pos - prev_pos
                self.avg_entry_price = (
                    prev_pos * self.avg_entry_price + added_size * open_price
                ) / target_pos
            self.peak_close_price = max(prev_peak, close_price)
            new_dd = max(0.0, float(np.log(self.peak_close_price / close_price)))
            dd_penalty = self.calculate_step_dd_penalty(
                target_pos=target_pos,
                new_dd=new_dd,
                prev_dd=prev_dd,
                sigma_prev=sigma_prev,
            )
            profit_run_bonus = self.calculate_step_profit_run_bonus(
                target_pos=target_pos,
                close_price=close_price,
                avg_entry_price=self.avg_entry_price,
                prev_peak_close_price=prev_peak,
                sigma_prev=sigma_prev,
            )

        self.trailing_dd = new_dd
        self.last_dd_penalty = dd_penalty
        self.last_profit_run_bonus = profit_run_bonus

        # Advance causal EWMA variance state with current bar close-to-close return for step t+1
        bar_cc_log_ret = float(np.log(close_price / safe_prev_close))
        self._ewma_var = (
            (1.0 - self._vol_alpha) * self._ewma_var
            + self._vol_alpha * (bar_cc_log_ret * bar_cc_log_ret)
        )
        self._prev_close = close_price

        # Risk-adjusted bidirectional single-step net portfolio reward
        reward = float(
            self.weights["weight_scale"] * self.weights["w1_step_return"] * current_p_return
            - self.weights["weight_scale"] * self.weights["w2_downside_ratio"] * downside_penalty
            - self.weights["weight_scale"] * self.weights["w3_dd_ratio"] * dd_penalty
            + self.weights["weight_scale"] * self.weights["w4_profit_run_ratio"] * profit_run_bonus
        )

        # Advance time offset and check termination/truncation
        self._offset += 1
        self.game_steps += 1
        terminated = bool(self._offset >= self._prices.close.shape[0] - 1)
        truncated = bool(self.game_steps >= self.N_steps and self.model_train)

        return reward, terminated, truncated

    def encode(self):
        """
        Encodes observation dict {"states": data_res} (13 market + 3 portfolio = 16 dims)
        using vectorized NumPy slicing without look-ahead bias.
        """
        data_res = np.zeros(shape=self.getStateShape(), dtype=np.float32)

        start = self._offset - self.bars_count
        end = self._offset

        for idx, field in enumerate(self.info_list):
            data_res[:, idx] = getattr(self._prices, field)[start:end]

        pos, pnl_z, dd_z = encode_portfolio_features(
            position=self.position,
            prev_close=self._prev_close,
            avg_entry_price=self.avg_entry_price,
            peak_close_price=self.peak_close_price,
            sigma_prev=self._current_sigma_prev(),
            pnl_sigma_scale=self.portfolio_pnl_sigma_scale,
            dd_sigma_scale=self.portfolio_dd_sigma_scale,
        )
        p_start = len(self.info_list)
        data_res[:, p_start] = pos  # Position ratio in [0, 1]
        data_res[:, p_start + 1] = pnl_z  # Normalized unrealized profit and loss z-score in (-1, 1)
        data_res[:, p_start + 2] = dd_z  # Normalized trailing drawdown z-score in [0, 1)

        return {"states": data_res}


class BaseTradingEnv(gym.Env, ABC):
    """
    交易環境的抽象基礎類別。
    """

    def __init__(self, state: State_time_step):
        super().__init__()
        self._state = state
        self._instrument = None
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Dict(
            {
                "states": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=self._state.getStateShape(),
                    dtype=np.float32,
                ),
            }
        )

    @abstractmethod
    def reset(self):
        raise NotImplementedError("子類必須實現 reset 方法")

    def step(self, action):
        """
        Executes a single environment step, clamping continuous actions to [0.0, 1.0].
        """
        action_val = float(np.asarray(action).squeeze())
        action_val = float(np.clip(action_val, 0.0, 1.0))
        reward, terminated, truncated = self._state.step(action_val)
        obs = self._state.encode()

        info = {
            "instrument": self._instrument,
            "offset": self._state._offset,
            "position": float(self._state.position),
            "step_return": float(self._state.last_step_return),
            "gross_return": float(self._state.last_gross_return),
            "cost": float(self._state.last_cost),
            "turnover": float(self._state.last_turnover),
            "traded": bool(self._state.last_traded),
            "downside_penalty": float(self._state.last_downside_penalty),
            "dd_penalty": float(self._state.last_dd_penalty),
            "profit_run_bonus": float(self._state.last_profit_run_bonus),
            "trailing_dd": float(self._state.trailing_dd),
            "equity": float(self._state.equity),
            "net_pnl_pct": float(self._state.net_pnl_pct),
        }

        return obs, reward, terminated, truncated, info

    def engine_info(self):
        if isinstance(self._state, State_time_step):
            return {
                "data_input_size": self._state.getStateShape()[1],
                "action_space_dim": self.action_space.shape[0],
            }
        return {}

    def set_commission(self, commission_perc: float):
        """
        Forwards dynamic commission rate update to underlying state.
        """
        self._state.set_commission(commission_perc)

    def set_slippage(self, default_slippage: float):
        """
        Forwards dynamic slippage rate update to underlying state.
        """
        self._state.set_slippage(default_slippage)

    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Forwards dynamic downside risk ratio update to underlying state.
        """
        self._state.set_downside_ratio(w2_downside_ratio)

    def set_dd_ratio(self, w3_dd_ratio: float):
        """
        Forwards dynamic trailing drawdown penalty ratio update to underlying state.
        """
        self._state.set_dd_ratio(w3_dd_ratio)

    def set_profit_run_ratio(self, w4_profit_run_ratio: float):
        """
        Forwards dynamic profit-run bonus ratio update to underlying state.
        """
        self._state.set_profit_run_ratio(w4_profit_run_ratio)


class TrainingEnv(BaseTradingEnv):
    """
    用於模型訓練的環境。
    動態加載數據，支援記憶體快取以避免重複磁碟 I/O，並在每次 reset 時隨機化起始位置（邊界安全）。
    """

    def __init__(self, config, preloaded_data: Optional[Dict[str, Prices]] = None):
        self.config = config
        cfg_training = self.config.training
        self.unique_symbols = cfg_training.UNIQUE_SYMBOLS
        self.data_type_name = "train_data"
        self.train_end_date = getattr(cfg_training, "TRAIN_END_DATE", None)
        self.min_bars = (
            int(cfg_training.BARS_COUNT) + int(cfg_training.EPISODE_STEPS) + 2
        )
        self._data_cache = preloaded_data if preloaded_data is not None else {}

        state_params = {
            "bars_count": cfg_training.BARS_COUNT,
            "commission_perc": cfg_training.MODEL_DEFAULT_COMMISSION_PERC_TRAING,
            "model_train": True,
            "default_slippage": cfg_training.DEFAULT_SLIPPAGE,
            "N_steps": cfg_training.EPISODE_STEPS,
            "deadzone_threshold": cfg_training.DEADZONE_THRESHOLD,
            "rebalance_threshold": cfg_training.REBALANCE_THRESHOLD,
            "w1_step_return": cfg_training.W1_STEP_RETURN,
            "w2_downside_ratio": cfg_training.W2_DOWNSIDE_RATIO,
            "downside_clip_sigma": cfg_training.DOWNSIDE_CLIP_SIGMA,
            "weight_scale": cfg_training.WEIGHT_SCALE,
            "w3_dd_ratio": cfg_training.W3_DD_RATIO,
            "w4_profit_run_ratio": cfg_training.W4_PROFIT_RUN_RATIO,
            "portfolio_pnl_sigma_scale": cfg_training.PORTFOLIO_PNL_SIGMA_SCALE,
            "portfolio_dd_sigma_scale": cfg_training.PORTFOLIO_DD_SIGMA_SCALE,
        }

        super().__init__(state=State_time_step(**state_params))

    def _load_data_for_instrument(self, instrument: str):
        if instrument not in self._data_cache:
            loaded = OriginalDataFeature().get_train_net_work_data_by_path(
                [instrument],
                typeName=self.data_type_name,
                end_date=self.train_end_date,
                min_bars=self.min_bars,
            )
            if instrument not in loaded:
                raise ValueError(
                    f"Instrument '{instrument}' has insufficient pre-cutoff data "
                    f"(end_date={self.train_end_date}, min_bars={self.min_bars})."
                )


            self._data_cache.update(loaded)
        data = self._data_cache[instrument]
        if isinstance(data, dict) and instrument in data:
            return data[instrument]
        return data

    def reset(self, symbol: str = None):
        if symbol is None:
            self._instrument = np.random.choice(self.unique_symbols)
        else:
            self._instrument = symbol

        prices = self._load_data_for_instrument(self._instrument)

        max_offset = prices.high.shape[0] - self._state.N_steps - 1
        min_offset = self._state.bars_count
        assert (
            max_offset > min_offset
        ), f"Dataset length {prices.high.shape[0]} too short for N_steps={self._state.N_steps}"
        offset = np.random.randint(min_offset, max_offset)

        self._state.reset(prices, offset)
        return self._state.encode()



class ProductionEnv(BaseTradingEnv):
    """
    用於生產（或推論）的環境。
    在初始化時接收預先載入的數據字典，支援按商品 reset。
    """

    def __init__(self, prices_data: dict, state: State_time_step):
        super().__init__(state=state)
        self._prices = prices_data
        self._instrument = list(self._prices.keys())[0]

    def reset(self, symbol: str = None, start_offset: Optional[int] = None):
        if symbol is not None:
            assert symbol in self._prices, f"Symbol {symbol} not found in preloaded prices"
            self._instrument = symbol
        prices = self._prices[self._instrument]
        if start_offset is None:
            offset = self._state.bars_count
        else:
            offset = max(self._state.bars_count, int(start_offset))
        assert offset < prices.close.shape[0], (
            f"start_offset {offset} out of bounds for symbol {self._instrument} "
            f"with length {prices.close.shape[0]}"
        )

        print(
            f"[Production] Resetting env with symbol: {self._instrument} at offset: {offset}"
        )

        self._state.reset(prices, offset)
        return self._state.encode()


def _subproc_worker(remote, parent_remote, env_fn):
    parent_remote.close()
    env = env_fn()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                remote.send((obs, reward, terminated, truncated, info))
            elif cmd == "reset":
                obs = env.reset(symbol=data)
                remote.send(obs)
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "set_commission":
                env.set_commission(float(data))
                remote.send(True)
            elif cmd == "set_slippage":
                env.set_slippage(float(data))
                remote.send(True)
            elif cmd == "set_downside_ratio":
                env.set_downside_ratio(float(data))
                remote.send(True)
            elif cmd == "set_dd_ratio":
                env.set_dd_ratio(float(data))
                remote.send(True)
            elif cmd == "set_profit_run_ratio":
                env.set_profit_run_ratio(float(data))
                remote.send(True)
            elif cmd == "close":
                remote.close()
                break
            else:
                raise NotImplementedError(
                    f"SubprocVecEnv worker received unknown command: {cmd}"
                )
    except Exception as e:
        import traceback

        traceback.print_exc()
        remote.send(("error", e))
    finally:
        if hasattr(env, "close"):
            env.close()


class SubprocVecEnv:
    """
    自建輕量級多進程向量化交易環境封裝 (基於 multiprocessing.Pipe)。
    支援 Dict 觀測空間與多商品重置，專為高吞吐量並行強化學習設計。
    """

    def __init__(
        self,
        env_fns: List[Callable[[], BaseTradingEnv]],
        context: str = "fork",
    ):
        self.waiting = False
        self.closed = False
        self.num_envs = len(env_fns)
        ctx = mp.get_context(context)
        self.remotes, self.work_remotes = zip(
            *[ctx.Pipe() for _ in range(self.num_envs)]
        )
        self.ps = [
            ctx.Process(
                target=_subproc_worker,
                args=(work_remote, remote, env_fn),
                daemon=True,
            )
            for work_remote, remote, env_fn in zip(
                self.work_remotes, self.remotes, env_fns
            )
        ]
        for p in self.ps:
            p.start()
        for remote in self.work_remotes:
            remote.close()

        # 獲取 spaces
        self.remotes[0].send(("get_spaces", None))
        res = self.remotes[0].recv()
        if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
            raise RuntimeError(f"Failed to initialize worker 0: {res[1]}")
        self.observation_space, self.action_space = res

    def _stack_obs(self, obs_list):
        return {
            "states": np.stack([o["states"] for o in obs_list], axis=0),
        }

    def reset(self, symbols: Optional[List[Optional[str]]] = None):
        if symbols is None:
            symbols = [None] * self.num_envs
        for remote, sym in zip(self.remotes, symbols):
            remote.send(("reset", sym))
        obs_list = []
        for remote in self.remotes:
            res = remote.recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(f"Error resetting env: {res[1]}")
            obs_list.append(res)
        return self._stack_obs(obs_list)

    def reset_at(self, env_idx: int, symbol: Optional[str] = None):
        self.remotes[env_idx].send(("reset", symbol))
        res = self.remotes[env_idx].recv()
        if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
            raise RuntimeError(f"Error resetting env {env_idx}: {res[1]}")
        return res

    def step(self, actions: np.ndarray):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        results = []
        for remote in self.remotes:
            res = remote.recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(f"Error stepping env: {res[1]}")
            results.append(res)
        obs_list, rewards, terminateds, truncateds, infos = zip(*results)
        return (
            self._stack_obs(obs_list),
            np.array(rewards, dtype=np.float32),
            np.array(terminateds, dtype=bool),
            np.array(truncateds, dtype=bool),
            list(infos),
        )

    def _broadcast_scalar(self, cmd: str, value: float, param_name: str):
        val = float(value)
        assert np.isfinite(val) and val >= 0.0, (
            f"{param_name} must be finite and >= 0.0, got {value}"
        )
        for remote in self.remotes:
            remote.send((cmd, val))
        results = [remote.recv() for remote in self.remotes]
        for res in results:
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(
                    f"Error setting {param_name} in env worker: {res[1]}"
                )
        return results

    def set_commission(self, commission_perc: float):
        """
        Broadcasts dynamic commission rate to all worker processes.
        """
        return self._broadcast_scalar(
            "set_commission", commission_perc, "commission_perc"
        )

    def set_slippage(self, default_slippage: float):
        """
        Broadcasts dynamic slippage rate to all worker processes.
        """
        return self._broadcast_scalar(
            "set_slippage", default_slippage, "default_slippage"
        )

    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Broadcasts dynamic downside risk penalty ratio w2 to all worker processes.
        """
        return self._broadcast_scalar(
            "set_downside_ratio", w2_downside_ratio, "w2_downside_ratio"
        )

    def set_dd_ratio(self, w3_dd_ratio: float):
        """
        Broadcasts dynamic trailing drawdown penalty ratio w3 to all worker processes.
        """
        return self._broadcast_scalar("set_dd_ratio", w3_dd_ratio, "w3_dd_ratio")

    def set_profit_run_ratio(self, w4_profit_run_ratio: float):
        """
        Broadcasts dynamic profit-run new-high bonus ratio w4 to all worker processes.
        """
        return self._broadcast_scalar(
            "set_profit_run_ratio", w4_profit_run_ratio, "w4_profit_run_ratio"
        )

    def close(self):
        if self.closed:
            return
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=1.0)
        self.closed = True

    def __len__(self):
        return self.num_envs

