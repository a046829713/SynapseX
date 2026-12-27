from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, Union
import numpy as np
import pandas as pd
from Brain.Common.DataFeature import OriginalDataFeature, Prices
from Brain.Common.env_components import BasicState
from Brain.PPO2.lib.environment import (
    DEFAULT_PORTFOLIO_DD_SIGMA_SCALE,
    DEFAULT_PORTFOLIO_PNL_SIGMA_SCALE,
    PORTFOLIO_FEATURE_DIM,
    compute_causal_sigma,
    encode_portfolio_features,
)


def _safe_nonneg_price(val: Any) -> float:
    if val is None:
        return 0.0
    fval = float(val)
    if not np.isfinite(fval) or fval < 0.0:
        return 0.0
    return fval


@dataclass
class PortfolioState:
    """Dataclass representing 3D causal portfolio state for a symbol."""
    position: float = 0.0
    avg_entry_price: float = 0.0
    peak_close_price: float = 0.0


class PPO2DataAdapter:
    """
    Data adapter responsible for OHLCV DataFrame standardization,
    technical indicator and time feature enrichment, and observation window extraction.
    """

    @staticmethod
    def resolve_portfolio_state(
        symbol: str,
        portfolio_state: Optional[Union[PortfolioState, Dict[str, Any]]],
    ) -> PortfolioState:
        """
        Resolves 3D portfolio state (position, avg_entry_price, peak_close_price)
        for a given symbol from PortfolioState, dict (supporting Binance alias
        'entryPrice'), tuple/list (len 1..3), or scalar float.
        """
        if not portfolio_state:
            return PortfolioState(0.0, 0.0, 0.0)

        entry = None
        if isinstance(portfolio_state, PortfolioState):
            entry = portfolio_state
        elif isinstance(portfolio_state, dict):
            if symbol in portfolio_state:
                entry = portfolio_state[symbol]
            elif "position" in portfolio_state:
                entry = portfolio_state

        if entry is None:
            return PortfolioState(0.0, 0.0, 0.0)
        if isinstance(entry, PortfolioState):
            pos = float(np.clip(float(entry.position), 0.0, 1.0))
            if pos <= 0.0:
                return PortfolioState(0.0, 0.0, 0.0)
            return PortfolioState(
                position=pos,
                avg_entry_price=_safe_nonneg_price(entry.avg_entry_price),
                peak_close_price=_safe_nonneg_price(entry.peak_close_price),
            )
        if isinstance(entry, dict):
            pos = float(np.clip(float(entry.get("position", 0.0)), 0.0, 1.0))
            if pos <= 0.0:
                return PortfolioState(0.0, 0.0, 0.0)
            avg_entry_raw = entry.get("avg_entry_price")
            if avg_entry_raw is None:
                avg_entry_raw = entry.get("entryPrice", 0.0)
            peak_raw = entry.get("peak_close_price", 0.0)
            return PortfolioState(
                position=pos,
                avg_entry_price=_safe_nonneg_price(avg_entry_raw),
                peak_close_price=_safe_nonneg_price(peak_raw),
            )
        if isinstance(entry, (tuple, list)):
            pos = float(np.clip(float(entry[0]) if len(entry) > 0 else 0.0, 0.0, 1.0))
            if pos <= 0.0:
                return PortfolioState(0.0, 0.0, 0.0)
            avg_entry = _safe_nonneg_price(entry[1]) if len(entry) > 1 else 0.0
            peak_close = _safe_nonneg_price(entry[2]) if len(entry) > 2 else 0.0
            return PortfolioState(
                position=pos,
                avg_entry_price=avg_entry,
                peak_close_price=peak_close,
            )
        if isinstance(entry, (int, float, np.floating, np.integer)):
            pos = float(np.clip(float(entry), 0.0, 1.0))
            return PortfolioState(position=pos, avg_entry_price=0.0, peak_close_price=0.0)
        return PortfolioState(0.0, 0.0, 0.0)

    @staticmethod
    def _enrich_df(
        feature_loader: OriginalDataFeature, df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Standardizes OHLCV columns and enriches DataFrame with causal market
        and stationary cyclical time features without mutating feature_loader.
        """
        df_copy = df.copy()
        if "Datetime" not in df_copy.columns:
            for dt_col in ["date", "Date", "datetime", "timestamp", "Timestamp"]:
                if dt_col in df_copy.columns:
                    df_copy.rename(columns={dt_col: "Datetime"}, inplace=True)
                    break
        if "Datetime" in df_copy.columns:
            df_copy.set_index("Datetime", inplace=True)

        ohlcv_rename = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        for low_col, cap_col in ohlcv_rename.items():
            if cap_col not in df_copy.columns and low_col in df_copy.columns:
                df_copy[cap_col] = df_copy[low_col]

        cleaned = feature_loader.cleanData(df_copy)

        # Defensive handling for missing volume auxiliary columns
        if "quote_av" not in cleaned.columns:
            cleaned["quote_av"] = cleaned.get("Volume", 1.0) * cleaned.get("Close", 1.0)
        if "trades" not in cleaned.columns:
            cleaned["trades"] = cleaned.get("Volume", 1.0) * 0.1
        if "tb_base_av" not in cleaned.columns:
            cleaned["tb_base_av"] = cleaned.get("Volume", 1.0) * 0.5
        if "tb_quote_av" not in cleaned.columns:
            cleaned["tb_quote_av"] = cleaned["quote_av"] * 0.5

        if not all(col in cleaned.columns for col in BasicState.MARKET_FEATURES):
            cleaned = feature_loader.add_market_features(cleaned)
        for m_col in BasicState.MARKET_FEATURES:
            if m_col not in cleaned.columns:
                cleaned[m_col] = 0.0

        if (
            not all(col in cleaned.columns for col in BasicState.STATIONARY_TIME_FEATURES)
            and len(cleaned) > 0
        ):
            cleaned = feature_loader.add_time_feature(cleaned)
        for t_col in BasicState.STATIONARY_TIME_FEATURES:
            if t_col not in cleaned.columns:
                cleaned[t_col] = 0.0

        return cleaned

    @staticmethod
    def process_df_to_prices(
        feature_loader: OriginalDataFeature, df: pd.DataFrame
    ) -> Prices:
        """
        Preprocesses and enriches raw OHLCV DataFrame with required moving averages,
        cyclical time features, and returns Prices data structure.
        """
        cleaned = PPO2DataAdapter._enrich_df(feature_loader, df)
        return feature_loader.load_relative(cleaned)

    @classmethod
    def prepare_test_symbol_data(
        cls,
        feature_loader: OriginalDataFeature,
        df: pd.DataFrame,
        bars_count: int,
        test_start_date: Optional[str] = None,
        test_end_date: Optional[str] = None,
    ) -> Optional[Tuple[Prices, np.ndarray]]:
        """
        Enriches raw DataFrame into Prices and slices both Prices and Datetime array
        to [start_offset - bars_count : end_offset + 1] so evaluation always runs
        from offset=bars_count until State_time_step naturally terminates.
        """
        if len(df) <= 360:
            return None

        cleaned = cls._enrich_df(feature_loader, df)
        prices = feature_loader.load_relative(cleaned)
        total_len = len(prices.close)
        if total_len <= bars_count + 1:
            return None

        aligned_df = cleaned.iloc[-total_len:] if len(cleaned) > total_len else cleaned
        if "Datetime" in aligned_df.columns:
            datetime_series = aligned_df["Datetime"].astype(str).to_numpy()
        elif "date" in aligned_df.columns:
            datetime_series = aligned_df["date"].astype(str).to_numpy()
        else:
            datetime_series = aligned_df.index.astype(str).to_numpy()

        datetime_ts = pd.to_datetime(datetime_series)
        if test_start_date is not None and str(test_start_date).strip() != "":
            start_idx = int(
                datetime_ts.searchsorted(pd.to_datetime(test_start_date), side="left")
            )
        else:
            start_idx = bars_count

        if test_end_date is not None and str(test_end_date).strip() != "":
            end_idx = int(
                datetime_ts.searchsorted(pd.to_datetime(test_end_date), side="right")
            )
        else:
            end_idx = total_len - 1

        start_offset = max(bars_count, start_idx)
        end_offset = min(total_len - 1, end_idx)
        if start_offset >= end_offset:
            return None

        slice_start = start_offset - bars_count
        slice_end = end_offset + 1
        sliced_prices = Prices(
            *[
                np.ascontiguousarray(getattr(prices, field)[slice_start:slice_end])
                for field in prices._fields
            ]
        )
        sliced_dt = np.ascontiguousarray(datetime_series[slice_start:slice_end])
        return sliced_prices, sliced_dt

    @staticmethod
    def extract_latest_obs(
        prices: Prices,
        bars_count: int,
        position: float = 0.0,
        portfolio_state: Optional[Union[PortfolioState, Dict[str, Any]]] = None,
        current_position: Optional[float] = None,
        avg_entry_price: float = 0.0,
        peak_close_price: float = 0.0,
        pnl_sigma_scale: float = DEFAULT_PORTFOLIO_PNL_SIGMA_SCALE,
        dd_sigma_scale: float = DEFAULT_PORTFOLIO_DD_SIGMA_SCALE,
    ) -> Dict[str, np.ndarray]:
        """
        Extracts the latest observation window of length bars_count for formal live mode,
        matching State_time_step.encode() bit-for-bit across 13 market + 3 portfolio features.
        """
        if isinstance(portfolio_state, PortfolioState):
            pos = float(portfolio_state.position)
            entry_price = _safe_nonneg_price(portfolio_state.avg_entry_price)
            peak_price = _safe_nonneg_price(portfolio_state.peak_close_price)
        elif isinstance(portfolio_state, dict):
            pos = float(portfolio_state.get("position", position))
            avg_entry_raw = portfolio_state.get("avg_entry_price")
            if avg_entry_raw is None:
                avg_entry_raw = portfolio_state.get("entryPrice", avg_entry_price)
            entry_price = _safe_nonneg_price(avg_entry_raw)
            peak_price = _safe_nonneg_price(
                portfolio_state.get("peak_close_price", peak_close_price)
            )
        else:
            pos = float(current_position) if current_position is not None else float(position)
            entry_price = _safe_nonneg_price(avg_entry_price)
            peak_price = _safe_nonneg_price(peak_close_price)

        n_bars = len(prices.close)
        if n_bars < bars_count:
            raise ValueError(
                f"Data length {n_bars} is shorter than required window {bars_count}"
            )

        start = n_bars - bars_count
        end = n_bars

        info_list = list(BasicState.MARKET_FEATURES)

        data_res = np.zeros(
            shape=(bars_count, len(info_list) + PORTFOLIO_FEATURE_DIM),
            dtype=np.float32,
        )

        for idx, field in enumerate(info_list):
            data_res[:, idx] = getattr(prices, field)[start:end]

        window_closes = prices.close[start:end]
        prev_close = float(window_closes[-1])
        sigma_prev = compute_causal_sigma(window_closes)
        pos_enc, pnl_z, dd_z = encode_portfolio_features(
            position=pos,
            prev_close=prev_close,
            avg_entry_price=entry_price,
            peak_close_price=peak_price,
            sigma_prev=sigma_prev,
            pnl_sigma_scale=pnl_sigma_scale,
            dd_sigma_scale=dd_sigma_scale,
        )

        p_start = len(info_list)
        data_res[:, p_start] = pos_enc  # Position ratio in [0, 1]
        data_res[:, p_start + 1] = pnl_z  # Normalized unrealized profit and loss z-score in (-1, 1)
        data_res[:, p_start + 2] = dd_z  # Normalized trailing drawdown z-score in [0, 1)

        return {"states": data_res}
