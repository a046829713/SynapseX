"""
Verification test suite for pure NumPy market feature computation in
Brain/Common/DataFeature.py (spec/feature/numpy_market_features.md).

Run with:
    /home/b0457812963/Mamba3RL/bin/python tests/test_data_feature_numpy.py
"""

import inspect
import os
import sys
import time
from typing import Sequence

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Brain.Common.DataFeature import (  # noqa: E402
    OriginalDataFeature,
    SOFT_CLIP_LIMIT,
    VOL_EMA_SPAN,
    VOL_FLOOR,
    VOL_LONG_MIN_PERIODS,
    VOL_LONG_SPAN,
    VOL_SHORT_MIN_PERIODS,
    VOL_SHORT_SPAN,
    _causal_ewma_mean_loop,
    causal_ewma_mean,
    rolling_sma,
    shift_1d,
    soft_clip,
)
from Brain.Common.env_components import BasicState  # noqa: E402


def legacy_pandas_add_market_features(
    df: pd.DataFrame,
    periods: Sequence[int] = (30, 60, 120, 240, 360),
) -> pd.DataFrame:
    """Exact pre-refactor pandas Series reference implementation for parity auditing."""
    out = df.copy()
    if len(out) == 0:
        for col in BasicState.MARKET_FEATURES:
            out[col] = np.empty(0, dtype=np.float64)
        return out

    o = out["Open"].to_numpy(dtype=np.float64)
    h = out["High"].to_numpy(dtype=np.float64)
    l = out["Low"].to_numpy(dtype=np.float64)
    c = out["Close"].to_numpy(dtype=np.float64)

    oc_max = np.maximum(o, c)
    oc_min = np.minimum(o, c)
    h_safe = np.maximum(h, oc_max)
    l_safe = np.minimum(l, oc_min)

    close_s = pd.Series(c, index=out.index, dtype=np.float64)
    prev_c = close_s.shift(1).to_numpy(dtype=np.float64)
    log_ret = np.log(c / prev_c)
    log_ret_s = pd.Series(log_ret, index=out.index, dtype=np.float64)

    sigma_long_s = np.sqrt(
        log_ret_s.pow(2)
        .ewm(span=VOL_LONG_SPAN, min_periods=VOL_LONG_MIN_PERIODS, adjust=False)
        .mean()
    ).clip(lower=VOL_FLOOR)
    sigma_short_s = np.sqrt(
        log_ret_s.pow(2)
        .ewm(span=VOL_SHORT_SPAN, min_periods=VOL_SHORT_MIN_PERIODS, adjust=False)
        .mean()
    ).clip(lower=VOL_FLOOR)

    sigma_prev = sigma_long_s.shift(1).to_numpy(dtype=np.float64)
    sigma_long = sigma_long_s.to_numpy(dtype=np.float64)
    sigma_short = sigma_short_s.to_numpy(dtype=np.float64)

    out["ret_gap"] = soft_clip(np.log(o / prev_c) / sigma_prev)
    out["candle_body"] = soft_clip(np.log(c / o) / sigma_prev)
    out["upper_wick"] = soft_clip(np.log(h_safe / oc_max) / sigma_prev)
    out["lower_wick"] = soft_clip(np.log(oc_min / l_safe) / sigma_prev)

    for p in periods:
        p_int = int(p)
        sma = close_s.rolling(window=p_int).mean().to_numpy(dtype=np.float64)
        scale_p = sigma_prev * np.sqrt(float(p_int) / 3.0)
        out[f"ma_dev_{p_int}"] = soft_clip(np.log(c / sma) / scale_p)

    out["vol_expansion"] = soft_clip(np.log(sigma_short / sigma_long))

    q = np.maximum(out["quote_av"].to_numpy(dtype=np.float64), 0.0)
    trades = np.maximum(out["trades"].to_numpy(dtype=np.float64), 0.0)
    tbq = np.maximum(out["tb_quote_av"].to_numpy(dtype=np.float64), 0.0)

    log_q_s = pd.Series(np.log1p(q), index=out.index, dtype=np.float64)
    log_t_s = pd.Series(np.log1p(trades), index=out.index, dtype=np.float64)
    log_q_ema = (
        log_q_s.ewm(span=VOL_EMA_SPAN, adjust=False).mean().to_numpy(dtype=np.float64)
    )
    log_t_ema = (
        log_t_s.ewm(span=VOL_EMA_SPAN, adjust=False).mean().to_numpy(dtype=np.float64)
    )

    out["rel_quote_vol"] = soft_clip(log_q_s.to_numpy(dtype=np.float64) - log_q_ema)
    out["rel_trades"] = soft_clip(log_t_s.to_numpy(dtype=np.float64) - log_t_ema)
    imb = np.where(q > 0.0, 2.0 * (tbq / np.maximum(q, 1e-12)) - 1.0, 0.0)
    out["taker_imbalance"] = np.clip(imb, -1.0, 1.0)

    out = out.dropna(subset=list(BasicState.MARKET_FEATURES)).copy()
    return out


def _assert_allclose_with_nan(actual: np.ndarray, expected: np.ndarray, atol: float, msg: str) -> None:
    assert actual.shape == expected.shape, f"{msg}: shape mismatch {actual.shape} vs {expected.shape}"
    nan_a = np.isnan(actual)
    nan_e = np.isnan(expected)
    assert np.array_equal(nan_a, nan_e), f"{msg}: NaN mask mismatch"
    inf_a = np.isinf(actual)
    inf_e = np.isinf(expected)
    assert np.array_equal(inf_a, inf_e), f"{msg}: Inf mask mismatch"
    if np.any(inf_a):
        assert np.array_equal(np.sign(actual[inf_a]), np.sign(expected[inf_e])), f"{msg}: Inf sign mismatch"
    fin = np.isfinite(actual)
    if np.any(fin):
        max_diff = float(np.max(np.abs(actual[fin] - expected[fin])))
        assert max_diff <= atol, f"{msg}: max_abs_diff={max_diff:.3e} > atol={atol:.3e}"


def test_primitives() -> None:
    rng = np.random.default_rng(42)

    # 1. shift_1d
    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    for periods in (-10, -2, -1, 0, 1, 2, 5, 10):
        got = shift_1d(x, periods=periods)
        exp = pd.Series(x).shift(periods).to_numpy(dtype=np.float64)
        _assert_allclose_with_nan(got, exp, atol=0.0, msg=f"shift_1d(periods={periods})")

    assert shift_1d(np.empty(0), periods=1).size == 0
    try:
        shift_1d(np.zeros((2, 2)))
        raise AssertionError("shift_1d should reject 2D array")
    except ValueError:
        pass

    # 2. causal_ewma_mean vs _causal_ewma_mean_loop vs pandas
    long_x = rng.normal(loc=0.5, scale=2.0, size=5000)
    long_x_lead_nan = np.concatenate(([np.nan, np.nan, np.nan], long_x))
    for arr_name, arr in [("finite", long_x), ("lead_nan", long_x_lead_nan)]:
        for span, min_p in [(1, 1), (1, 3), (12, 6), (60, 1), (60, 20), (60, 10000)]:
            got_vec = causal_ewma_mean(arr, span=span, min_periods=min_p)
            got_loop = _causal_ewma_mean_loop(arr, span=span, min_periods=min_p)
            exp_pd = (
                pd.Series(arr)
                .ewm(span=span, min_periods=min_p, adjust=False)
                .mean()
                .to_numpy(dtype=np.float64)
            )
            _assert_allclose_with_nan(
                got_loop, exp_pd, atol=0.0, msg=f"ewma_loop({arr_name}, span={span}, min_p={min_p})"
            )
            _assert_allclose_with_nan(
                got_vec, exp_pd, atol=1e-13, msg=f"ewma_vec({arr_name}, span={span}, min_p={min_p})"
            )

    # Internal NaNs (ignore_na=False exact weight decay) & Inf fallback
    nan_gap = np.array([np.nan, 1.0, 2.0, np.nan, np.nan, 5.0, 6.0, np.nan, 3.0], dtype=np.float64)
    for span, min_p in [(1, 1), (4, 1), (4, 2), (12, 3)]:
        got = causal_ewma_mean(nan_gap, span=span, min_periods=min_p)
        exp = pd.Series(nan_gap).ewm(span=span, min_periods=min_p, adjust=False).mean().to_numpy(dtype=np.float64)
        _assert_allclose_with_nan(got, exp, atol=0.0, msg=f"ewma_nan_gap(span={span}, min_p={min_p})")

    for inf_case in (
        [np.nan, 1.0, np.inf, 2.0, 3.0],
        [np.nan, np.inf, 2.0, 3.0],
        [1.0, -np.inf, 2.0, 3.0],
        [np.nan, np.inf, -np.inf],
    ):
        inf_arr = np.array(inf_case, dtype=np.float64)
        got_inf = causal_ewma_mean(inf_arr, span=5, min_periods=1)
        exp_inf = pd.Series(inf_arr).ewm(span=5, min_periods=1, adjust=False).mean().to_numpy(dtype=np.float64)
        _assert_allclose_with_nan(got_inf, exp_inf, atol=1e-14, msg=f"ewma_inf_fallback({inf_case})")

    all_nan = np.full(10, np.nan, dtype=np.float64)
    assert np.all(np.isnan(causal_ewma_mean(all_nan, span=10, min_periods=1)))
    assert causal_ewma_mean(np.empty(0), span=10, min_periods=1).size == 0

    for bad_span, bad_mp in [(0, 1), (-5, 1), (5, 0)]:
        try:
            causal_ewma_mean(x, span=bad_span, min_periods=bad_mp)
            raise AssertionError(f"Should reject span={bad_span}, min_periods={bad_mp}")
        except ValueError:
            pass

    # 3. rolling_sma
    for win in (1, 3, 5, 30, 6000):
        got_sma = rolling_sma(long_x, window=win)
        exp_sma = pd.Series(long_x).rolling(window=win).mean().to_numpy(dtype=np.float64)
        _assert_allclose_with_nan(got_sma, exp_sma, atol=1e-13, msg=f"rolling_sma(win={win})")

    # Local NaN scoping in rolling_sma (must NOT poison windows after the NaN leaves)
    sma_nan_input = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    got_sma_nan = rolling_sma(sma_nan_input, window=3)
    exp_sma_nan = np.array([np.nan, np.nan, 2.0, np.nan, np.nan, np.nan, 6.0, 7.0], dtype=np.float64)
    _assert_allclose_with_nan(got_sma_nan, exp_sma_nan, atol=1e-15, msg="rolling_sma_nan_locality")

    assert rolling_sma(np.empty(0), window=5).size == 0
    try:
        rolling_sma(x, window=0)
        raise AssertionError("rolling_sma should reject window=0")
    except ValueError:
        pass

    print("[PASS] test_primitives")


def test_manual_analytical_audit() -> None:
    """Step-by-step hand-verifiable scalar audit of OriginalDataFeature._compute_market_features_numpy."""
    loader = OriginalDataFeature()
    rng = np.random.default_rng(7)
    n = 40
    # Synthetic positive OHLCV
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    open_ = shift_1d(close, 1, fill_value=100.0) * np.exp(rng.normal(0.0, 0.002, size=n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.005, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.005, size=n))
    quote_av = rng.uniform(1000.0, 50000.0, size=n)
    trades = rng.integers(10, 500, size=n).astype(np.float64)
    tb_quote_av = quote_av * rng.uniform(0.0, 1.0, size=n)

    periods = (3, 5)
    feats = loader._compute_market_features_numpy(
        open_=open_,
        high=high,
        low=low,
        close=close,
        quote_av=quote_av,
        trades=trades,
        tb_quote_av=tb_quote_av,
        periods=periods,
    )
    assert all(v.shape == (n,) for v in feats.values())

    # Manual scalar verification at bar t = 35
    t = 35
    alpha_long = 2.0 / (VOL_LONG_SPAN + 1.0)
    alpha_short = 2.0 / (VOL_SHORT_SPAN + 1.0)
    alpha_vol = 2.0 / (VOL_EMA_SPAN + 1.0)

    log_rets = [np.log(close[i] / close[i - 1]) for i in range(1, t + 1)]
    sq_rets = [r * r for r in log_rets]

    var_long = sq_rets[0]
    var_short = sq_rets[0]
    var_long_prev = np.nan
    for idx in range(1, len(sq_rets)):
        if idx == len(sq_rets) - 1:
            var_long_prev = var_long
        var_long = (1.0 - alpha_long) * var_long + alpha_long * sq_rets[idx]
        var_short = (1.0 - alpha_short) * var_short + alpha_short * sq_rets[idx]

    sigma_long_t = max(np.sqrt(var_long), VOL_FLOOR)
    sigma_short_t = max(np.sqrt(var_short), VOL_FLOOR)
    sigma_prev_t = max(np.sqrt(var_long_prev), VOL_FLOOR)

    oc_max_t = max(open_[t], close[t])
    oc_min_t = min(open_[t], close[t])

    expected_vals = {
        "ret_gap": SOFT_CLIP_LIMIT * np.tanh((np.log(open_[t] / close[t - 1]) / sigma_prev_t) / SOFT_CLIP_LIMIT),
        "candle_body": SOFT_CLIP_LIMIT * np.tanh((np.log(close[t] / open_[t]) / sigma_prev_t) / SOFT_CLIP_LIMIT),
        "upper_wick": SOFT_CLIP_LIMIT * np.tanh((np.log(high[t] / oc_max_t) / sigma_prev_t) / SOFT_CLIP_LIMIT),
        "lower_wick": SOFT_CLIP_LIMIT * np.tanh((np.log(oc_min_t / low[t]) / sigma_prev_t) / SOFT_CLIP_LIMIT),
        "vol_expansion": SOFT_CLIP_LIMIT * np.tanh(np.log(sigma_short_t / sigma_long_t) / SOFT_CLIP_LIMIT),
    }
    for p in periods:
        sma_t = sum(close[t - p + 1 : t + 1]) / float(p)
        scale_p = sigma_prev_t * np.sqrt(float(p) / 3.0)
        expected_vals[f"ma_dev_{p}"] = SOFT_CLIP_LIMIT * np.tanh((np.log(close[t] / sma_t) / scale_p) / SOFT_CLIP_LIMIT)

    ema_q = np.log1p(quote_av[0])
    ema_tr = np.log1p(trades[0])
    for i in range(1, t + 1):
        ema_q = (1.0 - alpha_vol) * ema_q + alpha_vol * np.log1p(quote_av[i])
        ema_tr = (1.0 - alpha_vol) * ema_tr + alpha_vol * np.log1p(trades[i])
    expected_vals["rel_quote_vol"] = SOFT_CLIP_LIMIT * np.tanh((np.log1p(quote_av[t]) - ema_q) / SOFT_CLIP_LIMIT)
    expected_vals["rel_trades"] = SOFT_CLIP_LIMIT * np.tanh((np.log1p(trades[t]) - ema_tr) / SOFT_CLIP_LIMIT)
    expected_vals["taker_imbalance"] = float(np.clip(2.0 * (tb_quote_av[t] / quote_av[t]) - 1.0, -1.0, 1.0))

    for col, exp_val in expected_vals.items():
        diff = abs(float(feats[col][t]) - float(exp_val))
        assert diff < 1e-14, f"Manual audit mismatch on {col} at t={t}: diff={diff:.3e}"

    # Input length mismatch validation
    try:
        loader._compute_market_features_numpy(open_[:-1], high, low, close, quote_av, trades, tb_quote_av)
        raise AssertionError("Should reject mismatched array lengths")
    except ValueError:
        pass

    print("[PASS] test_manual_analytical_audit")


def test_real_market_data_parity() -> None:
    loader = OriginalDataFeature()
    candidate_paths = [
        "Brain/simulation/train_data/ADAUSDT-F-30-Min.csv",
        "Brain/simulation/train_data/AAOIUSDT-F-30-Min.csv",
        "Brain/simulation/test_data/AAVEUSDT-F-30-Min.csv",
        "Brain/simulation/test_data/ACUUSDT-F-30-Min.csv",
    ]
    existing_paths = [os.path.join(REPO_ROOT, p) for p in candidate_paths if os.path.isfile(os.path.join(REPO_ROOT, p))]
    assert len(existing_paths) >= 1, "Expected at least one real CSV under Brain/simulation/"

    ewma_only_cols = (
        "ret_gap",
        "candle_body",
        "upper_wick",
        "lower_wick",
        "vol_expansion",
        "rel_quote_vol",
        "rel_trades",
        "taker_imbalance",
    )

    for csv_path in existing_paths:
        symbol = os.path.basename(csv_path)
        raw_df = pd.read_csv(csv_path).set_index("Datetime")
        cleaned = loader.cleanData(raw_df)

        t0 = time.perf_counter()
        ref_df = legacy_pandas_add_market_features(cleaned)
        t_ref_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        new_df = loader.add_market_features(cleaned)
        t_new_ms = (time.perf_counter() - t0) * 1000.0

        assert len(new_df) == len(ref_df), f"{symbol}: row count mismatch {len(new_df)} vs {len(ref_df)}"
        assert new_df.index.equals(ref_df.index), f"{symbol}: index mismatch"
        assert list(new_df.columns) == list(ref_df.columns), f"{symbol}: column order mismatch"

        worst_f64 = 0.0
        worst_f32_ewma = 0.0
        worst_f32_all = 0.0
        for col in BasicState.MARKET_FEATURES:
            a = new_df[col].to_numpy(dtype=np.float64)
            b = ref_df[col].to_numpy(dtype=np.float64)
            assert np.all(np.isfinite(a)), f"{symbol}.{col}: non-finite values found"
            diff_f64 = float(np.max(np.abs(a - b)))
            diff_f32 = float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))
            worst_f64 = max(worst_f64, diff_f64)
            worst_f32_all = max(worst_f32_all, diff_f32)
            if col in ewma_only_cols:
                worst_f32_ewma = max(worst_f32_ewma, diff_f32)
            assert diff_f64 < 1e-12, f"{symbol}.{col}: float64 diff {diff_f64:.3e} >= 1e-12"
            assert diff_f32 < 1e-6, f"{symbol}.{col}: float32 diff {diff_f32:.3e} >= 1e-6"
            if col in ewma_only_cols:
                assert diff_f32 == 0.0, f"{symbol}.{col}: float32 EWMA diff {diff_f32:.3e} != 0.0"

        # End-to-end pipeline verification: cleanData -> add_market_features -> add_time_feature -> load_relative
        prices = loader.get_train_net_work_data_by_pd(symbol, raw_df)[symbol]
        assert len(prices._fields) == 23
        expected_len = len(new_df)
        for field in prices._fields:
            arr = getattr(prices, field)
            assert arr.shape == (expected_len,), f"{symbol}.Prices.{field}: shape mismatch"
            assert np.all(np.isfinite(arr)), f"{symbol}.Prices.{field}: non-finite values"

        print(
            f"  {symbol:25s} | rows={len(new_df):6d} | pandas={t_ref_ms:6.2f}ms | numpy={t_new_ms:6.2f}ms "
            f"| max_f64={worst_f64:.2e} | ewma_f32={worst_f32_ewma:.1e} | all_f32={worst_f32_all:.2e}"
        )

    print("[PASS] test_real_market_data_parity")


def test_causality_and_edge_cases() -> None:
    loader = OriginalDataFeature()
    rng = np.random.default_rng(123)

    # 1. Strict No Look-Ahead Bias test
    n = 700
    idx = pd.date_range("2025-01-01", periods=n, freq="30min")
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n)))
    open_ = shift_1d(close, 1, fill_value=50.0) * np.exp(rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.01, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.01, size=n))
    quote_av = rng.uniform(100.0, 1e5, size=n)
    trades = rng.integers(1, 2000, size=n).astype(np.float64)
    tb_quote_av = quote_av * rng.uniform(0.0, 1.0, size=n)

    base_df = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": quote_av / close,
            "quote_av": quote_av,
            "trades": trades,
            "tb_base_av": tb_quote_av / close,
            "tb_quote_av": tb_quote_av,
        },
        index=idx,
    )
    base_snapshot = base_df.copy(deep=True)
    out_base = loader.add_market_features(base_df)
    # Input DataFrame must not be mutated
    pd.testing.assert_frame_equal(base_df, base_snapshot)

    cutoff = 500
    perturbed_df = base_df.copy()
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("Close")] *= 5.0
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("Open")] *= 4.5
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("High")] *= 6.0
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("Low")] *= 0.2
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("quote_av")] *= 100.0
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("trades")] *= 100.0
    perturbed_df.iloc[cutoff + 1 :, perturbed_df.columns.get_loc("tb_quote_av")] = 0.0

    out_pert = loader.add_market_features(perturbed_df)
    cutoff_ts = idx[cutoff]
    sub_base = out_base.loc[out_base.index <= cutoff_ts]
    sub_pert = out_pert.loc[out_pert.index <= cutoff_ts]
    assert len(sub_base) > 100 and len(sub_base) == len(sub_pert)
    for col in BasicState.MARKET_FEATURES:
        diff = float(np.max(np.abs(sub_base[col].to_numpy() - sub_pert[col].to_numpy())))
        assert diff == 0.0, f"Look-ahead bias detected in {col}: max_diff={diff:.3e}"

    # 2. Empty DataFrames (0-column and OHLCV-typed)
    empty_bare = loader.add_market_features(pd.DataFrame())
    assert len(empty_bare) == 0
    for col in BasicState.MARKET_FEATURES:
        assert col in empty_bare.columns and empty_bare[col].dtype == np.float64

    empty_typed = loader.add_market_features(base_df.iloc[0:0])
    assert len(empty_typed) == 0
    for col in BasicState.MARKET_FEATURES:
        assert col in empty_typed.columns and empty_typed[col].dtype == np.float64

    # 3. Short DataFrame (< 360 rows)
    short_out = loader.add_market_features(base_df.iloc[:100])
    assert len(short_out) == 0
    for col in BasicState.MARKET_FEATURES:
        assert col in short_out.columns

    # 4. Duplicate Datetime index
    dup_df = base_df.copy()
    dup_df.index = pd.Index([idx[0]] * len(dup_df))
    dup_new = loader.add_market_features(dup_df)
    dup_ref = legacy_pandas_add_market_features(dup_df)
    assert len(dup_new) == len(dup_ref)
    for col in BasicState.MARKET_FEATURES:
        assert np.max(np.abs(dup_new[col].to_numpy() - dup_ref[col].to_numpy())) < 1e-12

    # 5. Flat prices (VOL_FLOOR), zero/negative volume, tbq > q, OHLC envelope violation
    n_edge = 400
    edge_df = pd.DataFrame(
        {
            "Open": np.full(n_edge, 100.0),
            "High": np.full(n_edge, 99.0),  # Deliberately below Open/Close
            "Low": np.full(n_edge, 101.0),  # Deliberately above Open/Close
            "Close": np.full(n_edge, 100.0),
            "quote_av": np.where(np.arange(n_edge) % 2 == 0, 0.0, -5.0),
            "trades": np.full(n_edge, -1.0),
            "tb_quote_av": np.full(n_edge, 999.0),
        },
        index=pd.date_range("2025-01-01", periods=n_edge, freq="30min"),
    )
    edge_out = loader.add_market_features(edge_df)
    assert len(edge_out) == n_edge - 359
    for col in BasicState.MARKET_FEATURES:
        vals = edge_out[col].to_numpy()
        assert np.all(np.isfinite(vals)), f"edge_df.{col} contains non-finite values"
    assert np.all(edge_out["upper_wick"].to_numpy() >= 0.0)
    assert np.all(edge_out["lower_wick"].to_numpy() >= 0.0)
    assert np.allclose(edge_out["ret_gap"].to_numpy(), 0.0, atol=1e-15)
    assert np.allclose(edge_out["candle_body"].to_numpy(), 0.0, atol=1e-15)
    assert np.allclose(edge_out["vol_expansion"].to_numpy(), 0.0, atol=1e-15)
    assert np.allclose(edge_out["taker_imbalance"].to_numpy(), 0.0, atol=1e-15)

    # tb_quote_av > quote_av > 0 clamps taker_imbalance to +1.0
    edge_df2 = edge_df.copy()
    edge_df2["quote_av"] = 100.0
    edge_df2["tb_quote_av"] = 500.0
    edge_out2 = loader.add_market_features(edge_df2)
    assert np.allclose(edge_out2["taker_imbalance"].to_numpy(), 1.0, atol=1e-15)

    # 6. Source purity check: zero pd.Series / pandas window calls inside market feature computation
    for fn in (OriginalDataFeature.add_market_features, OriginalDataFeature._compute_market_features_numpy):
        src = inspect.getsource(fn)
        for forbidden in ("pd.Series", ".ewm(", ".rolling(", ".dropna("):
            assert forbidden not in src, f"Forbidden pandas call '{forbidden}' found in {fn.__name__}"

    print("[PASS] test_causality_and_edge_cases")


if __name__ == "__main__":
    test_primitives()
    test_manual_analytical_audit()
    test_real_market_data_parity()
    test_causality_and_edge_cases()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
