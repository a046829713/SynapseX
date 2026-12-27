from typing import Dict, Optional, Sequence
import collections
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from Brain.Common.env_components import BasicState

OHLC_RAW_FIELDS = ("open", "high", "low", "close")

Prices = collections.namedtuple(
    "Prices",
    field_names=(
        *OHLC_RAW_FIELDS,
        *BasicState.MARKET_FEATURES,
        *BasicState.STATIONARY_TIME_FEATURES,
    ),
)

SOFT_CLIP_LIMIT: float = 5.0
VOL_FLOOR: float = 1e-4
VOL_LONG_SPAN: int = 60
VOL_LONG_MIN_PERIODS: int = 20
VOL_SHORT_SPAN: int = 12
VOL_SHORT_MIN_PERIODS: int = 6
VOL_EMA_SPAN: int = 60


def soft_clip(x: np.ndarray, limit: float = SOFT_CLIP_LIMIT) -> np.ndarray:
    """
    Smoothly bounds inputs into (-limit, +limit) via limit * tanh(x / limit),
    preserving near-linearity around zero while damping extreme outlier spikes.
    """
    return limit * np.tanh(x / limit)


def shift_1d(
    x: np.ndarray, periods: int = 1, fill_value: float = np.nan
) -> np.ndarray:
    """
    Pure NumPy 1D shift equivalent to pd.Series.shift(periods, fill_value=fill_value).
    Positive periods shift forward in time (causal lag: out[t] = x[t - periods]).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"shift_1d expects a 1D array, got shape {arr.shape}")
    shift = int(periods)
    n = arr.size
    if shift == 0:
        return arr.copy()
    out = np.full(n, fill_value, dtype=np.float64)
    if n == 0 or abs(shift) >= n:
        return out
    if shift > 0:
        out[shift:] = arr[:-shift]
    else:
        out[:shift] = arr[-shift:]
    return out


def _causal_ewma_mean_loop(
    x: np.ndarray, span: int, min_periods: int = 1
) -> np.ndarray:
    """
    Explicit scalar causal EWMA recurrence matching
    pd.Series.ewm(span=span, min_periods=min_periods, adjust=False, ignore_na=False).mean():
      alpha = 2 / (span + 1), beta = 1 - alpha
      y_t   = beta * y_{t-1} + alpha * x_t   (for contiguous valid observations)
    Also handles internal NaN gaps via exact weight decay old_wt *= beta.
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    alpha = 2.0 / (float(span) + 1.0)
    beta = 1.0 - alpha

    y = 0.0
    old_wt = 1.0
    nobs = 0
    has_val = False

    for i in range(n):
        v = arr[i]
        if np.isfinite(v):
            nobs += 1
            if not has_val:
                y = v
                old_wt = 1.0
                has_val = True
            elif beta <= 0.0:
                y = v
                old_wt = 1.0
            else:
                old_wt *= beta
                if old_wt == beta:
                    y = beta * y + alpha * v
                else:
                    y = (old_wt * y + alpha * v) / (old_wt + alpha)
                old_wt = 1.0
        elif has_val:
            old_wt *= beta

        if has_val and nobs >= min_periods:
            out[i] = y

    return out


def causal_ewma_mean(
    x: np.ndarray, span: int, min_periods: int = 1
) -> np.ndarray:
    """
    Pure NumPy causal EWMA (adjust=False, ignore_na=False).
    Uses a numerically bounded chunked vectorized recurrence for contiguous finite tails:
      y[pos + k] = beta^(k + 1) * (y_prev + alpha * cumsum(x[pos:end] * beta^(-(idx + 1)))[k])
    and falls back to _causal_ewma_mean_loop when internal NaN/Inf values are present.

    alpha (新資訊權重 / 反應速度）
    beta (記憶留存率 / 衰減因子 / 慣性）
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(
            f"causal_ewma_mean expects a 1D array, got shape {arr.shape}"
        )
    span_int = int(span)
    min_p = int(min_periods)
    if span_int < 1:
        raise ValueError(f"span must be >= 1, got {span}")
    if min_p < 1:
        raise ValueError(f"min_periods must be >= 1, got {min_periods}")

    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    valid = np.isfinite(arr)
    if not np.any(valid):
        return out

    first_valid = int(np.argmax(valid))
    if not np.all(valid[first_valid:]):
        return _causal_ewma_mean_loop(arr, span=span_int, min_periods=min_p)

    x_sub = arr[first_valid:]

    alpha = 2.0 / (float(span_int) + 1.0)
    beta = 1.0 - alpha
    m = x_sub.size

    if beta <= 0.0:
        y_sub = x_sub.copy()
    else:
        # Keep beta^(-chunk) <= 1e6 to eliminate overflow/underflow
        chunk = max(16, min(512, int(13.8 / (-np.log(beta)))))
        y_sub = np.empty(m, dtype=np.float64)
        y_sub[0] = x_sub[0]
        if m > 1:
            idx = np.arange(chunk, dtype=np.float64)
            pows = beta ** (idx + 1.0)
            inv_pows = beta ** (-(idx + 1.0))
            y_prev = y_sub[0]
            pos = 1
            while pos < m:
                end = min(pos + chunk, m)
                blk_len = end - pos
                cs = np.cumsum(x_sub[pos:end] * inv_pows[:blk_len])
                y_blk = pows[:blk_len] * (y_prev + alpha * cs)
                y_sub[pos:end] = y_blk
                y_prev = y_blk[-1]
                pos = end

    if min_p > 1:
        y_sub[: min_p - 1] = np.nan

    out[first_valid:] = y_sub
    return out


def rolling_sma(x: np.ndarray, window: int) -> np.ndarray:
    """
    Pure NumPy causal Simple Moving Average via sliding_window_view.
    Exact window arithmetic mean with no cumulative cancellation drift and local NaN scope.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"rolling_sma expects a 1D array, got shape {arr.shape}")
    win = int(window)
    if win < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    n = arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n >= win:
        out[win - 1 :] = sliding_window_view(arr, window_shape=win).mean(axis=-1)
    return out


class OriginalDataFeature:
    def cleanData(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Causally cleans market OHLCV data without look-ahead bias:
        - Replaces +-inf with NaN.
        - Treats non-positive OHLC prices (<= 0) as invalid (NaN), forward-fills OHLC only,
          and drops leading rows where OHLC remains NaN (no bfill).
        - Clamps negative volume/microstructure columns to 0.0 and fills missing values with 0.0.
        """
        cleaned = df.copy()
        cleaned = cleaned.replace([np.inf, -np.inf], np.nan)

        ohlc_cols = [c for c in ("Open", "High", "Low", "Close") if c in cleaned.columns]
        for col in ohlc_cols:
            cleaned.loc[cleaned[col] <= 0.0, col] = np.nan
        if ohlc_cols:
            valid_complete = cleaned[ohlc_cols].notna().all(axis=1)
            if not valid_complete.any():
                cleaned = cleaned.iloc[0:0].copy()
            else:
                first_valid_pos = int(np.argmax(valid_complete.to_numpy()))
                cleaned = cleaned.iloc[first_valid_pos:].copy()
                cleaned[ohlc_cols] = cleaned[ohlc_cols].ffill(axis=0)

        vol_cols = [
            c
            for c in ("Volume", "quote_av", "trades", "tb_base_av", "tb_quote_av")
            if c in cleaned.columns
        ]
        for col in vol_cols:
            cleaned.loc[cleaned[col] < 0.0, col] = 0.0
            cleaned[col] = cleaned[col].fillna(0.0)

        return cleaned.copy()

    def get_train_net_work_data_by_pd(
        self, symbol: str, df: pd.DataFrame, first_date=None
    ) -> dict:
        """
        用來取得類神經網絡所需要的資料（正式交易／DataFrame 入口），
        與 get_train_net_work_data_by_path 執行完全一致的清洗與特徵計算流程。
        """
        out_dict = {}
        cleaned = self.cleanData(df)
        cleaned = self.add_market_features(cleaned)
        cleaned = self.add_time_feature(cleaned, first_date)
        out_dict[symbol] = self.load_relative(cleaned)
        return out_dict

    def get_train_net_work_data_by_path(
        self,
        symbolNames: list,
        typeName: str = "train_data",
        end_date: Optional[str] = None,
        min_bars: int = 0,
    ) -> dict:
        """
        Loads market CSV data for symbolNames, optionally truncating timestamps at end_date
        and skipping instruments with insufficient usable rows.
        """
        out_dict = {}
        cutoff_ts = (
            pd.to_datetime(end_date)
            if end_date is not None and str(end_date).strip() != ""
            else None
        )
        for symbolName in symbolNames:
            df = pd.read_csv(f"Brain/simulation/{typeName}/{symbolName}.csv")
            df.set_index("Datetime", inplace=True)
            if cutoff_ts is not None:
                df = df[pd.to_datetime(df.index) <= cutoff_ts]
            if len(df) <= 360:
                continue
            cleaned = self.cleanData(df)
            if len(cleaned) <= 360:
                continue
            cleaned = self.add_market_features(cleaned)
            if len(cleaned) < max(1, int(min_bars)):
                continue
            cleaned = self.add_time_feature(cleaned)
            out_dict[symbolName] = self.load_relative(cleaned)

        return out_dict

    def add_market_features(
        self,
        df: pd.DataFrame,
        periods: Sequence[int] = (30, 60, 120, 240, 360),
    ) -> pd.DataFrame:
        """
        計算 13 維嚴格因果、尺度不變、無中心化波動率歸一化市場特徵：
          1. 正交 4-DoF K 棒幾何（共用前一期波動率 sigma_{t-1}，不去均值）：
             ret_gap, candle_body, upper_wick, lower_wick
          2. 多週期 SMA 趨勢偏離（依隨機漫步尺度 sigma_{t-1} * sqrt(p/3) 縮放）：
             ma_dev_30, ma_dev_60, ma_dev_120, ma_dev_240, ma_dev_360
          3. 相對波動率擴張/收斂特徵：
             vol_expansion
          4. 量能與主動買賣微結構特徵（對數空間 Log-EMA 零中心化）：
             rel_quote_vol, rel_trades, taker_imbalance
        """
        out = df.copy()
        if len(out) == 0:
            empty_features = self._compute_market_features_numpy(
                open_=np.empty(0, dtype=np.float64),
                high=np.empty(0, dtype=np.float64),
                low=np.empty(0, dtype=np.float64),
                close=np.empty(0, dtype=np.float64),
                quote_av=np.empty(0, dtype=np.float64),
                trades=np.empty(0, dtype=np.float64),
                tb_quote_av=np.empty(0, dtype=np.float64),
                periods=periods,
            )
            for col, values in empty_features.items():
                out[col] = values
            return out

        features = self._compute_market_features_numpy(
            open_=out["Open"].to_numpy(dtype=np.float64),
            high=out["High"].to_numpy(dtype=np.float64),
            low=out["Low"].to_numpy(dtype=np.float64),
            close=out["Close"].to_numpy(dtype=np.float64),
            quote_av=out["quote_av"].to_numpy(dtype=np.float64),
            trades=out["trades"].to_numpy(dtype=np.float64),
            tb_quote_av=out["tb_quote_av"].to_numpy(dtype=np.float64),
            periods=periods,
        )

        valid_mask = np.ones(len(out), dtype=bool)
        for col, values in features.items():
            out[col] = values
            valid_mask &= ~np.isnan(values)

        return out.iloc[valid_mask].copy()

    def add_time_feature(self, df: pd.DataFrame, first_date=None) -> pd.DataFrame:
        out = df.copy()
        datetime_index = pd.to_datetime(out.index)

        # --- 平穩週期性時間特徵 (天然標準化在 [-1, 1]) ---
        out["hour_sin"] = np.sin(2 * np.pi * datetime_index.hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * datetime_index.hour / 24)

        out["minute_sin"] = np.sin(2 * np.pi * datetime_index.minute / 60)
        out["minute_cos"] = np.cos(2 * np.pi * datetime_index.minute / 60)

        out["dayofweek_sin"] = np.sin(2 * np.pi * datetime_index.dayofweek / 7)
        out["dayofweek_cos"] = np.cos(2 * np.pi * datetime_index.dayofweek / 7)

        return out

    def load_relative(self, df: pd.DataFrame) -> Prices:
        """
        從已計算完成特徵的 DataFrame 封裝 23 欄 Prices namedtuple：
          - 4 原始執行價格：open, high, low, close
          - 13 維波動率歸一化市場特徵：BasicState.MARKET_FEATURES
          - 6 維平穩週期時間特徵：BasicState.STATIONARY_TIME_FEATURES
        """
        if df is None:
            raise ValueError("DataFrame must not be None; pass an enriched DataFrame.")

        return Prices(
            open=df["Open"].to_numpy(dtype=np.float64),
            high=df["High"].to_numpy(dtype=np.float64),
            low=df["Low"].to_numpy(dtype=np.float64),
            close=df["Close"].to_numpy(dtype=np.float64),
            **{
                col: df[col].to_numpy(dtype=np.float64)
                for col in BasicState.MARKET_FEATURES
            },
            **{
                col: df[col].to_numpy(dtype=np.float64)
                for col in BasicState.STATIONARY_TIME_FEATURES
            },
        )

    def _compute_market_features_numpy(
        self,
        open_: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        quote_av: np.ndarray,
        trades: np.ndarray,
        tb_quote_av: np.ndarray,
        periods: Sequence[int] = (30, 60, 120, 240, 360),
    ) -> Dict[str, np.ndarray]:
        """
        Pure NumPy computation of the 13 strictly causal, scale-invariant,
        uncentered volatility-normalized market features.
        Returns a dict of 1D float64 arrays aligned to the input length (including warmup NaNs)
        for transparent manual verification and direct array-level auditing.
        """
        o = np.asarray(open_, dtype=np.float64)
        h = np.asarray(high, dtype=np.float64)
        l = np.asarray(low, dtype=np.float64)
        c = np.asarray(close, dtype=np.float64)
        q_raw = np.asarray(quote_av, dtype=np.float64)
        tr_raw = np.asarray(trades, dtype=np.float64)
        tbq_raw = np.asarray(tb_quote_av, dtype=np.float64)

        arrays = (o, h, l, c, q_raw, tr_raw, tbq_raw)
        for arr in arrays:
            if arr.ndim != 1:
                raise ValueError(
                    f"All market inputs must be 1D arrays, got shape {arr.shape}"
                )
        n = c.size
        if any(arr.size != n for arr in arrays):
            raise ValueError(
                "All market input arrays must have identical length, got "
                f"{[arr.size for arr in arrays]}"
            )

        period_ints = tuple(int(p) for p in periods)
        if n == 0:
            features: Dict[str, np.ndarray] = {
                "ret_gap": np.empty(0, dtype=np.float64),
                "candle_body": np.empty(0, dtype=np.float64),
                "upper_wick": np.empty(0, dtype=np.float64),
                "lower_wick": np.empty(0, dtype=np.float64),
            }
            for p_int in period_ints:
                features[f"ma_dev_{p_int}"] = np.empty(0, dtype=np.float64)
            features["vol_expansion"] = np.empty(0, dtype=np.float64)
            features["rel_quote_vol"] = np.empty(0, dtype=np.float64)
            features["rel_trades"] = np.empty(0, dtype=np.float64)
            features["taker_imbalance"] = np.empty(0, dtype=np.float64)
            return features

        # Defensive OHLC envelope so upper_wick >= 0 and lower_wick >= 0 always hold
        oc_max = np.maximum(o, c)
        oc_min = np.minimum(o, c)
        h_safe = np.maximum(h, oc_max)
        l_safe = np.minimum(l, oc_min)

        prev_c = shift_1d(c, periods=1)
        log_ret_sq = np.square(np.log(c / prev_c))

        # Causal EWMA RMS volatility (zero-centered, no demeaning)
        ewma_var_long = causal_ewma_mean(
            log_ret_sq, span=VOL_LONG_SPAN, min_periods=VOL_LONG_MIN_PERIODS
        )

        ewma_var_short = causal_ewma_mean(
            log_ret_sq, span=VOL_SHORT_SPAN, min_periods=VOL_SHORT_MIN_PERIODS
        )
        sigma_long = np.maximum(np.sqrt(np.maximum(ewma_var_long, 0.0)), VOL_FLOOR)
        sigma_short = np.maximum(np.sqrt(np.maximum(ewma_var_short, 0.0)), VOL_FLOOR)

        # Ex-ante volatility sigma_{t-1} scales bar t without self-damping breakouts
        sigma_prev = shift_1d(sigma_long, periods=1)

        features = {
            # 1. Orthogonal 4-DoF candlestick features
            "ret_gap": soft_clip(np.log(o / prev_c) / sigma_prev),
            "candle_body": soft_clip(np.log(c / o) / sigma_prev),
            "upper_wick": soft_clip(np.log(h_safe / oc_max) / sigma_prev),
            "lower_wick": soft_clip(np.log(oc_min / l_safe) / sigma_prev),
        }

        # 2. Multi-horizon SMA trend deviations
        for p_int in period_ints:
            sma = rolling_sma(c, window=p_int)
            scale_p = sigma_prev * np.sqrt(float(p_int) / 3.0)
            features[f"ma_dev_{p_int}"] = soft_clip(np.log(c / sma) / scale_p)

        # 3. Relative volatility expansion feature
        features["vol_expansion"] = soft_clip(np.log(sigma_short / sigma_long))

        # 4. Volume & order flow microstructure features (causal log-EMA)
        q = np.maximum(q_raw, 0.0)
        tr = np.maximum(tr_raw, 0.0)
        tbq = np.maximum(tbq_raw, 0.0)

        log_q = np.log1p(q)
        log_t = np.log1p(tr)
        log_q_ema = causal_ewma_mean(log_q, span=VOL_EMA_SPAN, min_periods=1)
        log_t_ema = causal_ewma_mean(log_t, span=VOL_EMA_SPAN, min_periods=1)

        features["rel_quote_vol"] = soft_clip(log_q - log_q_ema)
        features["rel_trades"] = soft_clip(log_t - log_t_ema)
        imb = np.where(q > 0.0, 2.0 * (tbq / np.maximum(q, 1e-12)) - 1.0, 0.0)
        features["taker_imbalance"] = np.clip(imb, -1.0, 1.0)

        return features