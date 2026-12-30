import multiprocessing as mp
from typing import Optional, List, Dict, Callable, Tuple, Sequence
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from abc import ABC, abstractmethod
from Brain.Common.env_components import BasicState
from Brain.Common.DataFeature import Prices, OriginalDataFeature, VOL_FLOOR, VOL_LONG_SPAN


DEFAULT_PORTFOLIO_PLE_KNOTS: Tuple[float, ...] = (2.0, 6.0, 18.0)
DEFAULT_PORTFOLIO_PNL_SIGMA_SCALE: float = 4.0  # 獎勵塑形專用有界 tanh 閘門尺度（與觀測解耦）
DEFAULT_PORTFOLIO_DD_SIGMA_SCALE: float = 4.0   # 獎勵塑形專用有界 tanh 閘門尺度（與觀測解耦）


def validate_ple_knots(knots: Sequence[float]) -> Tuple[float, ...]:
    """Validates and normalizes strictly increasing positive finite PLE knots."""
    knot_tuple = tuple(float(k) for k in knots)
    assert len(knot_tuple) >= 1, "ple_knots must contain at least one positive knot"
    prev_k = 0.0
    for k in knot_tuple:
        assert np.isfinite(k) and k > prev_k, (
            f"ple_knots must be strictly increasing positive finite floats, got {knot_tuple}"
        )
        prev_k = k
    return knot_tuple


def portfolio_feature_dim_from_knots(
    ple_knots: Sequence[float] = DEFAULT_PORTFOLIO_PLE_KNOTS,
) -> int:
    """Returns 1 (position) + 3 * (len(ple_knots) + 1) PLE portfolio feature dim."""
    knots = validate_ple_knots(ple_knots)
    return 1 + 3 * (len(knots) + 1)


PORTFOLIO_FEATURE_DIM: int = portfolio_feature_dim_from_knots(
    DEFAULT_PORTFOLIO_PLE_KNOTS
)


def _format_knot_label(val: float) -> str:
    return f"{int(val)}" if float(val).is_integer() else f"{val:g}"


def get_portfolio_feature_names(
    ple_knots: Sequence[float] = DEFAULT_PORTFOLIO_PLE_KNOTS,
) -> List[str]:
    """Returns ordered semantic names for position + gain/loss/dd PLE channels."""
    knots = validate_ple_knots(ple_knots)
    suffixes: List[str] = []
    prev_label = "0"
    for k in knots:
        k_label = _format_knot_label(k)
        suffixes.append(f"{prev_label}_{k_label}s")
        prev_label = k_label
    suffixes.append(f"{prev_label}s_tail")
    return (
        ["position"]
        + [f"pnl_gain_{s}" for s in suffixes]
        + [f"pnl_loss_{s}" for s in suffixes]
        + [f"dd_{s}" for s in suffixes]
    )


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


def compute_portfolio_raw_z(
    position: float,
    prev_close: float,
    avg_entry_price: float,
    peak_close_price: float,
    sigma_prev: float,
) -> Tuple[float, float, float]:
    """
    計算嚴格因果、經事前單棒波動率標準化之原始無量綱帳戶狀態（觀測與獎勵共用單一真相來源）：
      (position ∈ [0, 1], raw_pnl_z ∈ R, raw_dd_z >= 0)。
    空倉（position <= 0.0）時嚴格回傳 (0.0, 0.0, 0.0)。
    """
    pos = float(np.clip(float(position), 0.0, 1.0))
    if pos <= 0.0:
        return 0.0, 0.0, 0.0

    safe_close = max(float(prev_close), 1e-8)  # 防止除以零或對數異常的前期收盤價下限保護
    safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))  # 事前因果波動度標準差（下限為 VOL_FLOOR）
    assert np.isfinite(safe_sigma) and safe_sigma > 0.0, (
        f"Invalid causal sigma_prev: {sigma_prev}"
    )

    if avg_entry_price > 0.0:
        unrl_log_ret = float(
            np.log(safe_close / max(float(avg_entry_price), 1e-8))
        )  # 相對於平均進場成本價的未實現對數報酬率
        raw_pnl_z = float(unrl_log_ret / safe_sigma)
    else:
        raw_pnl_z = 0.0

    if peak_close_price > 0.0:
        dd_log = max(
            0.0, float(np.log(max(float(peak_close_price), 1e-8) / safe_close))
        )  # 相對於持倉期間最高收盤價的對數回撤幅度
        raw_dd_z = float(dd_log / safe_sigma)
    else:
        raw_dd_z = 0.0

    return pos, raw_pnl_z, raw_dd_z


def encode_ple_thermometer(
    magnitude: float,
    ple_knots: Sequence[float] = DEFAULT_PORTFOLIO_PLE_KNOTS,
) -> List[float]:
    """
    以 0 為起點之對數溫度計／分段線性編碼（Log-spaced Thermometer / PLE）＋最外層 Softsign 開放尾桶：
      - 有限區間 [0->k_0, k_0->k_1, ..., k_{M-2}->k_{M-1}] 依序累加填滿至 [0, 1]；
      - 開放尾桶 excess / (k_{M-1} + excess) ∈ [0, 1)，於極端大行情下維持多項式慢衰減而不飽和。
    """
    knots = validate_ple_knots(ple_knots)
    m = float(magnitude)
    assert np.isfinite(m), f"PLE magnitude must be finite, got {magnitude}"
    if m <= 0.0:
        return [0.0] * (len(knots) + 1)

    bins: List[float] = []
    prev_k = 0.0
    for k in knots:
        if m <= prev_k:
            bins.append(0.0)
        elif m >= k:
            bins.append(1.0)
        else:
            bins.append(float((m - prev_k) / (k - prev_k)))
        prev_k = k

    last_k = knots[-1]
    excess = max(0.0, m - last_k)
    bins.append(float(excess / (last_k + excess)) if excess > 0.0 else 0.0)
    return bins


def encode_portfolio_features(
    position: float,
    prev_close: float,
    avg_entry_price: float,
    peak_close_price: float,
    sigma_prev: float,
    ple_knots: Sequence[float] = DEFAULT_PORTFOLIO_PLE_KNOTS,
) -> np.ndarray:
    """
    編碼嚴格因果、O(1) 有界於 [0, 1]^D 之帳戶觀測狀態向量（以 0 為中心之對數 PLE + 開放尾桶）：
      [position, pnl_gain_ple..., pnl_loss_ple..., dd_ple...]
    其中 D = 1 + 3 * (len(ple_knots) + 1)（預設 knots=(2, 6, 18) 時 D = 13）。
    空倉時嚴格回傳全零向量。
    """
    knots = validate_ple_knots(ple_knots)
    dim = 1 + 3 * (len(knots) + 1)
    pos, raw_pnl_z, raw_dd_z = compute_portfolio_raw_z(
        position=position,
        prev_close=prev_close,
        avg_entry_price=avg_entry_price,
        peak_close_price=peak_close_price,
        sigma_prev=sigma_prev,
    )
    if pos <= 0.0:
        return np.zeros(dim, dtype=np.float32)

    gain_bins = encode_ple_thermometer(max(0.0, raw_pnl_z), knots)
    loss_bins = encode_ple_thermometer(max(0.0, -raw_pnl_z), knots)
    dd_bins = encode_ple_thermometer(max(0.0, raw_dd_z), knots)
    return np.asarray([pos, *gain_bins, *loss_bins, *dd_bins], dtype=np.float32)


def encode_reward_pnl_gates(
    position: float,
    prev_close: float,
    avg_entry_price: float,
    peak_close_price: float,
    sigma_prev: float,
    pnl_sigma_scale: float = DEFAULT_PORTFOLIO_PNL_SIGMA_SCALE,
    dd_sigma_scale: float = DEFAULT_PORTFOLIO_DD_SIGMA_SCALE,
) -> Tuple[float, float]:
    """
    與觀測 PLE 編碼解耦之獎勵塑形專用有界閘門（源自同一因果 raw z-score）：
      (pnl_gate ∈ (-1, 1), dd_gate ∈ [0, 1))。
    僅供 State_time_step.step() -> calculate_step_pnl_shaping() 使用，確保獎勵上界與零漏洞性質不變。
    """
    pnl_scale = float(pnl_sigma_scale)
    dd_scale = float(dd_sigma_scale)
    assert np.isfinite(pnl_scale) and pnl_scale > 0.0, (
        f"pnl_sigma_scale must be finite and > 0.0, got {pnl_sigma_scale}"
    )
    assert np.isfinite(dd_scale) and dd_scale > 0.0, (
        f"dd_sigma_scale must be finite and > 0.0, got {dd_sigma_scale}"
    )

    pos, raw_pnl_z, raw_dd_z = compute_portfolio_raw_z(
        position=position,
        prev_close=prev_close,
        avg_entry_price=avg_entry_price,
        peak_close_price=peak_close_price,
        sigma_prev=sigma_prev,
    )
    if pos <= 0.0:
        return 0.0, 0.0

    pnl_gate = float(np.tanh(raw_pnl_z / pnl_scale))
    dd_gate = float(np.tanh(raw_dd_z / dd_scale))
    return pnl_gate, dd_gate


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
        w2_gain_ratio: float,
        w2_loss_ratio: float,
        w2_loss_hold_ratio: float,
        weight_scale: float,
        portfolio_pnl_sigma_scale: float,
        portfolio_dd_sigma_scale: float,
        portfolio_ple_knots: Sequence[float] = DEFAULT_PORTFOLIO_PLE_KNOTS,
    ):
        super().__init__(
            bars_count=bars_count,
            commission_perc=commission_perc,
            model_train=model_train,
            default_slippage=default_slippage,
            N_steps=N_steps,
        )
        assert np.isfinite(float(w2_gain_ratio)) and float(w2_gain_ratio) >= 0.0, (
            f"w2_gain_ratio must be finite and >= 0.0, got {w2_gain_ratio}"
        )
        assert np.isfinite(float(w2_loss_ratio)) and float(w2_loss_ratio) >= 0.0, (
            f"w2_loss_ratio must be finite and >= 0.0, got {w2_loss_ratio}"
        )
        assert np.isfinite(float(w2_loss_hold_ratio)) and float(w2_loss_hold_ratio) >= 0.0, (
            f"w2_loss_hold_ratio must be finite and >= 0.0, got {w2_loss_hold_ratio}"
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
        self.portfolio_pnl_sigma_scale = float(portfolio_pnl_sigma_scale)
        self.portfolio_dd_sigma_scale = float(portfolio_dd_sigma_scale)
        self.portfolio_ple_knots = validate_ple_knots(portfolio_ple_knots)
        self.portfolio_feature_dim = portfolio_feature_dim_from_knots(
            self.portfolio_ple_knots
        )
        self._vol_alpha = 2.0 / (float(VOL_LONG_SPAN) + 1.0)
        self._ewma_var = float(VOL_FLOOR * VOL_FLOOR)

        self.weights = {
            "weight_scale": float(weight_scale),
            "w1_step_return": float(w1_step_return),
            "w2_gain_ratio": float(w2_gain_ratio),
            "w2_loss_ratio": float(w2_loss_ratio),
            "w2_loss_hold_ratio": float(w2_loss_hold_ratio),
        }

        # 狀態變數初始化
        self.position = 0.0
        self.avg_entry_price = 0.0
        self.peak_close_price = 0.0
        self.game_steps = 0
        self._prev_close = 0.0

        # Per-step & episode diagnostic accounting attributes
        self.last_step_return = 0.0
        self.last_gross_return = 0.0
        self.last_cost = 0.0
        self.last_turnover = 0.0
        self.last_traded = False
        self.last_w2_gain_bonus = 0.0
        self.last_w2_loss_penalty = 0.0
        self.last_w2_shaping = 0.0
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

    def getStateShape(self):
        return self.bars_count, len(self.info_list) + self.portfolio_feature_dim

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
        self.game_steps = 0
        self._prev_close = float(self._prices.close[self._offset - 1])
        self._ewma_var = self._init_causal_ewma_var()
        self.last_step_return = 0.0
        self.last_gross_return = 0.0
        self.last_cost = 0.0
        self.last_turnover = 0.0
        self.last_traded = False
        self.last_w2_gain_bonus = 0.0
        self.last_w2_loss_penalty = 0.0
        self.last_w2_shaping = 0.0
        self.cum_log_return = 0.0
        self.equity = 1.0
        self.net_pnl_pct = 0.0

    def calculate_step_pnl_shaping(
        self,
        target_pos: float,
        gross_p_return: float,
        pnl_z_prev: float,
        dd_z_prev: float,
        pnl_z_post: float,
        dd_z_post: float,
        sigma_prev: float,
    ) -> Tuple[float, float, float]:
        """
        統一非對稱損益（PnL）調變獎勵塑形（以線性報酬率為單位）：
          - 空倉 / 平倉離場（target_pos <= 0）：直接回傳 (0.0, 0.0, 0.0)。
          - 獲利區間（pnl_z_prev > 0）：
              gain_bonus = w2_gain * pnl_z_prev * gross_p_return
              （具正負號：帳面獲利越大時放大續漲獎勵；若發生獲利回吐則對稱扣回，杜絕盤整震盪刷分漏洞）。
          - 虧損區間續跌增量懲罰（pnl_z_prev < 0 且 gross_p_return < 0）：
              loss_step_pen = w2_loss * target_pos * d_prev^2 * (-gross_p_return)
              其中 d_prev = max(-pnl_z_prev, dd_z_prev)；虧損水下反彈不給予任何獎勵。
          - 虧損區間逐根 K 棒持倉失血懲罰（pnl_z_post < 0）：
              loss_hold_pen = w2_hold * target_pos^2 * d_post^2 * sigma_prev
              其中 d_post = max(-pnl_z_post, dd_z_post)；平倉歸零後立即停止扣分。
        """
        # 空倉或平倉離場時不施加任何塑形獎懲，直接歸零
        if target_pos <= 0.0:
            return 0.0, 0.0, 0.0

        # 確保事前因果波動度標準差不低於下限 VOL_FLOOR 且為有限正值
        safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))
        assert np.isfinite(safe_sigma) and safe_sigma > 0.0, (
            f"Invalid causal sigma_prev: {sigma_prev}"
        )

        # 取得非對稱損益塑形的各項權重係數
        w2_gain = self.weights["w2_gain_ratio"]
        w2_loss = self.weights["w2_loss_ratio"]
        w2_hold = self.weights["w2_loss_hold_ratio"]

        # 1. 獲利區間（事前未實現損益為正）：依獲利深度放大單步毛報酬（上漲加分、回吐對稱扣回）
        gain_bonus = 0.0
        if w2_gain > 0.0 and pnl_z_prev > 0.0:
            gain_bonus = float(w2_gain * float(pnl_z_prev) * float(gross_p_return))

        # 2. 虧損區間續跌（事前已處於浮虧且本步續跌）：以平方虧損深度放大懲罰，水下反彈不給分
        loss_step_pen = 0.0
        if w2_loss > 0.0 and pnl_z_prev < 0.0 and gross_p_return < 0.0:
            loss_depth_prev = max(-float(pnl_z_prev), float(dd_z_prev))
            loss_step_pen = float(
                w2_loss
                * float(target_pos)
                * (loss_depth_prev * loss_depth_prev)
                * (-float(gross_p_return))
            )

        # 3. 虧損區間持倉失血（本步結束後仍處於浮虧）：依倉位平方、虧損深度平方與事前波動度逐棒扣分
        loss_hold_pen = 0.0
        if w2_hold > 0.0 and pnl_z_post < 0.0:
            loss_depth_post = max(-float(pnl_z_post), float(dd_z_post))
            loss_hold_pen = float(
                w2_hold
                * (float(target_pos) * float(target_pos))
                * (loss_depth_post * loss_depth_post)
                * safe_sigma
            )

        return gain_bonus, loss_step_pen, loss_hold_pen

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

        # Evaluate causal ex-ante sigma_{t-1} & pre-step bounded reward gates BEFORE updating entry/peak
        sigma_prev = self._current_sigma_prev()
        pnl_z_prev, dd_z_prev = encode_reward_pnl_gates(
            position=prev_pos,
            prev_close=safe_prev_close,
            avg_entry_price=self.avg_entry_price,
            peak_close_price=self.peak_close_price,
            sigma_prev=sigma_prev,
            pnl_sigma_scale=self.portfolio_pnl_sigma_scale,
            dd_sigma_scale=self.portfolio_dd_sigma_scale,
        )

        # Update weighted average entry price and closing high-water mark
        if target_pos == 0.0:
            self.avg_entry_price = 0.0
            self.peak_close_price = 0.0
        elif prev_pos == 0.0:
            self.avg_entry_price = open_price
            self.peak_close_price = max(open_price, close_price)
        else:
            if target_pos > prev_pos:
                added_size = target_pos - prev_pos
                self.avg_entry_price = (
                    prev_pos * self.avg_entry_price + added_size * open_price
                ) / target_pos
            self.peak_close_price = max(float(self.peak_close_price), close_price)

        # Evaluate post-step bounded reward gates using the same ex-ante sigma_{t-1}
        pnl_z_post, dd_z_post = encode_reward_pnl_gates(
            position=target_pos,
            prev_close=close_price,
            avg_entry_price=self.avg_entry_price,
            peak_close_price=self.peak_close_price,
            sigma_prev=sigma_prev,
            pnl_sigma_scale=self.portfolio_pnl_sigma_scale,
            dd_sigma_scale=self.portfolio_dd_sigma_scale,
        )

        gain_bonus, loss_step_pen, loss_hold_pen = self.calculate_step_pnl_shaping(
            target_pos=target_pos,
            gross_p_return=gross_p_return,
            pnl_z_prev=pnl_z_prev,
            dd_z_prev=dd_z_prev,
            pnl_z_post=pnl_z_post,
            dd_z_post=dd_z_post,
            sigma_prev=sigma_prev,
        )
        
        w2_shaping = gain_bonus - loss_step_pen + loss_hold_pen
        self.last_w2_gain_bonus = gain_bonus
        self.last_w2_loss_penalty = loss_step_pen + loss_hold_pen
        self.last_w2_shaping = w2_shaping

        # Advance causal EWMA variance state with current bar close-to-close return for step t+1
        bar_cc_log_ret = float(np.log(close_price / safe_prev_close))
        self._ewma_var = (
            (1.0 - self._vol_alpha) * self._ewma_var
            + self._vol_alpha * (bar_cc_log_ret * bar_cc_log_ret)
        )
        self._prev_close = close_price

        # Risk-adjusted single-step net portfolio reward with unified asymmetric PnL shaping
        reward = float(
            self.weights["weight_scale"]
            * (self.weights["w1_step_return"] * current_p_return + w2_shaping)
        )

        # Advance time offset and check termination/truncation
        self._offset += 1
        self.game_steps += 1
        terminated = bool(self._offset >= self._prices.close.shape[0] - 1)
        truncated = bool(self.game_steps >= self.N_steps and self.model_train)

        return reward, terminated, truncated

    def encode(self):
        """
        Encodes observation dict {"states": data_res} (13 market + portfolio_feature_dim
        log-spaced PLE channels, default 26 dims) using vectorized NumPy slicing without
        look-ahead bias.
        """
        data_res = np.zeros(shape=self.getStateShape(), dtype=np.float32)

        start = self._offset - self.bars_count
        end = self._offset

        for idx, field in enumerate(self.info_list):
            data_res[:, idx] = getattr(self._prices, field)[start:end]

        portfolio_vec = encode_portfolio_features(
            position=self.position,
            prev_close=self._prev_close,
            avg_entry_price=self.avg_entry_price,
            peak_close_price=self.peak_close_price,
            sigma_prev=self._current_sigma_prev(),
            ple_knots=self.portfolio_ple_knots,
        )
        p_start = len(self.info_list)
        data_res[:, p_start:] = portfolio_vec  # Broadcast [position, gain_ple, loss_ple, dd_ple] in [0, 1]^D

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
            "w2_gain_bonus": float(self._state.last_w2_gain_bonus),
            "w2_loss_penalty": float(self._state.last_w2_loss_penalty),
            "w2_shaping": float(self._state.last_w2_shaping),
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

        ple_knots = validate_ple_knots(cfg_training.PORTFOLIO_PLE_KNOTS)
        expected_port_dim = portfolio_feature_dim_from_knots(ple_knots)
        assert int(cfg_training.PORTFOLIO_DIM) == expected_port_dim, (
            f"PORTFOLIO_DIM ({cfg_training.PORTFOLIO_DIM}) must match "
            f"1 + 3 * (len(PORTFOLIO_PLE_KNOTS) + 1) = {expected_port_dim}"
        )

        state_params = {
            "bars_count": cfg_training.BARS_COUNT,
            "commission_perc": cfg_training.MODEL_DEFAULT_COMMISSION_PERC_TRAING,
            "model_train": True,
            "default_slippage": cfg_training.DEFAULT_SLIPPAGE,
            "N_steps": cfg_training.EPISODE_STEPS,
            "deadzone_threshold": cfg_training.DEADZONE_THRESHOLD,
            "rebalance_threshold": cfg_training.REBALANCE_THRESHOLD,
            "w1_step_return": cfg_training.W1_STEP_RETURN,
            "w2_gain_ratio": cfg_training.W2_GAIN_RATIO,
            "w2_loss_ratio": cfg_training.W2_LOSS_RATIO,
            "w2_loss_hold_ratio": cfg_training.W2_LOSS_HOLD_RATIO,
            "weight_scale": cfg_training.WEIGHT_SCALE,
            "portfolio_pnl_sigma_scale": cfg_training.PORTFOLIO_PNL_SIGMA_SCALE,
            "portfolio_dd_sigma_scale": cfg_training.PORTFOLIO_DD_SIGMA_SCALE,
            "portfolio_ple_knots": ple_knots,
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

