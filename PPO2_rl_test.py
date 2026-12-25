import os
from typing import Any, Dict, List, Optional
import pandas as pd
from omegaconf import OmegaConf
from Brain.Common.DataFeature import OriginalDataFeature
from Brain.PPO2.lib.engine import PPO2Engine
import time
# =============================================================================
# PPO2 測試、回測與下單設定（直接修改此區變數即可，無須命令列參數）
# =============================================================================
CONFIG_PATH: str = "configs/training/ppo_v2.yaml"

# 一鍵評估預設模式：
#   - "oos"    : 樣本外回測（test_data、TEST_START_DATE ~ TEST_END_DATE、輸出 results/ppo2_orders）
#   - "is"     : 真樣本內回測（train_data、自動篩選訓練集 83 檔、IS_START_DATE ~ IS_END_DATE、輸出 results/ppo2_orders_is）
#   - "custom" : 完全依下方手動設定執行（須指定 BASE_DATA_DIR 與 OUTPUT_DIR，區間使用 TEST_START_DATE ~ TEST_END_DATE）
EVAL_PRESET: str = "is"

# 測試區間設定：
#   - "oos" / "custom" 使用 TEST_START_DATE ~ TEST_END_DATE（None 或 "" 皆代表不限邊界）
#   - "is" 使用 IS_START_DATE ~ IS_END_DATE（IS_END_DATE 設為 None 時自動沿用 YAML 的 TRAIN_END_DATE；填 "" 則不限迄日）
TEST_START_DATE: Optional[str] = "2026-01-01 00:00:00"
TEST_END_DATE: Optional[str] = None
IS_START_DATE: Optional[str] = ""
IS_END_DATE: Optional[str] = None

# 資料與篩選覆寫（設為 None 時套用 EVAL_PRESET 預設值；手動填值則優先覆寫）
BASE_DATA_DIR: Optional[str] = None             # 例："Brain/simulation/test_data" 或 "Brain/simulation/train_data"
OUTPUT_DIR: Optional[str] = None                # 例："results/ppo2_orders" 或 "results/ppo2_orders_is"
FILTER_TRAINED_SYMBOLS: Optional[bool] = None   # True = 自動依 YAML EXCLUDE_SYMBOLS + TRAIN_END_DATE + min_bars 篩選

# 商品與模型設定
SYMBOLS: Optional[List[str]] = None             # None = 自動；若手動填清單（如 ["BTCUSDT", "ETHUSDT"]）則優先於 FILTER_TRAINED_SYMBOLS
MODEL_DIR: Optional[str] = None                 # 例："saves/..." 或 "Brain/PPO2/Meta"
MODELS: Optional[List[str]] = None              # 例：["Brain/PPO2/Meta/checkpoint_iter_44600.pt"]（優先於 MODEL_DIR）

# 執行模式與效能設定
FORMAL: bool = False                            # True = 實盤下單模式（輸出 formal_if_order_map.json）
TOP_K: int = 5                                  # Leaderboard 推薦前 K 顆模型
USE_CACHE: bool = True                          # False = 忽略 manifest.json 快取強制重跑
BATCH_SIZE: Optional[int] = None                # None = 沿用 YAML 中的 EVAL_BATCH_SIZE

VALID_EVAL_PRESETS = ("oos", "is", "custom")


def _load_training_cfg(config_path: str) -> Any:
    """Loads YAML config and returns its training sub-config if present."""
    assert os.path.isfile(config_path), f"Configuration file not found: {config_path}"
    raw_cfg = OmegaConf.load(config_path)
    return raw_cfg.training if hasattr(raw_cfg, "training") else raw_cfg


def _normalize_optional_date(value: Optional[str], field_name: str) -> Optional[str]:
    """Normalizes empty/None date bounds to None and validates non-empty timestamps."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        pd.to_datetime(text)
    except Exception as exc:
        raise ValueError(f"Invalid timestamp for {field_name}: '{value}'") from exc
    return text


def resolve_eval_config(
    cfg: Any,
    eval_preset: str = EVAL_PRESET,
    base_data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    test_start_date: Optional[str] = TEST_START_DATE,
    test_end_date: Optional[str] = TEST_END_DATE,
    is_start_date: Optional[str] = IS_START_DATE,
    is_end_date: Optional[str] = IS_END_DATE,
    filter_trained_symbols: Optional[bool] = None,
    top_k: int = TOP_K,
    batch_size: Optional[int] = BATCH_SIZE,
) -> Dict[str, Any]:
    """
    Resolves effective evaluation directory, date window, output path, and symbol
    filtering mode from EVAL_PRESET plus preset-isolated date windows.
    """
    preset = str(eval_preset).strip().lower()
    assert preset in VALID_EVAL_PRESETS, (
        f"Unsupported EVAL_PRESET '{eval_preset}'; expected one of {VALID_EVAL_PRESETS}"
    )
    assert isinstance(top_k, int) and top_k >= 1, (
        f"TOP_K must be an integer >= 1, got {top_k}"
    )
    assert batch_size is None or (isinstance(batch_size, int) and batch_size >= 1), (
        f"BATCH_SIZE must be None or an integer >= 1, got {batch_size}"
    )

    if preset == "oos":
        eff_data_dir = (
            base_data_dir
            if (base_data_dir is not None and str(base_data_dir).strip() != "")
            else "Brain/simulation/test_data"
        )
        eff_output_dir = (
            output_dir
            if (output_dir is not None and str(output_dir).strip() != "")
            else "results/ppo2_orders"
        )
        eff_start = _normalize_optional_date(test_start_date, "TEST_START_DATE")
        eff_end = _normalize_optional_date(test_end_date, "TEST_END_DATE")
        eff_filter = (
            bool(filter_trained_symbols)
            if filter_trained_symbols is not None
            else False
        )
    elif preset == "is":
        eff_data_dir = (
            base_data_dir
            if (base_data_dir is not None and str(base_data_dir).strip() != "")
            else "Brain/simulation/train_data"
        )
        eff_output_dir = (
            output_dir
            if (output_dir is not None and str(output_dir).strip() != "")
            else "results/ppo2_orders_is"
        )
        eff_start = _normalize_optional_date(is_start_date, "IS_START_DATE")
        if is_end_date is None:
            eff_end = _normalize_optional_date(
                getattr(cfg, "TRAIN_END_DATE", None), "TRAIN_END_DATE"
            )
        else:
            eff_end = _normalize_optional_date(is_end_date, "IS_END_DATE")
        eff_filter = (
            bool(filter_trained_symbols)
            if filter_trained_symbols is not None
            else True
        )
    else:  # custom
        assert base_data_dir is not None and str(base_data_dir).strip() != "", (
            "EVAL_PRESET='custom' requires BASE_DATA_DIR to be explicitly set."
        )
        assert output_dir is not None and str(output_dir).strip() != "", (
            "EVAL_PRESET='custom' requires OUTPUT_DIR to be explicitly set."
        )
        eff_data_dir = str(base_data_dir)
        eff_output_dir = str(output_dir)
        eff_start = _normalize_optional_date(test_start_date, "TEST_START_DATE")
        eff_end = _normalize_optional_date(test_end_date, "TEST_END_DATE")
        eff_filter = (
            bool(filter_trained_symbols)
            if filter_trained_symbols is not None
            else False
        )

    if eff_start is not None and eff_end is not None:
        assert pd.to_datetime(eff_start) <= pd.to_datetime(eff_end), (
            f"Evaluation start date '{eff_start}' must be <= end date '{eff_end}'."
        )

    return {
        "eval_preset": preset,
        "base_data_dir": eff_data_dir,
        "output_dir": eff_output_dir,
        "test_start_date": eff_start,
        "test_end_date": eff_end,
        "filter_trained_symbols": eff_filter,
    }


def resolve_trained_symbols(base_data_dir: str, cfg: Any) -> List[str]:
    """
    Replicates PPO2_rl_train._prepare_symbols() filtering exactly:
      1. Exclude YAML EXCLUDE_SYMBOLS.
      2. Truncate timestamps <= TRAIN_END_DATE and require > 360 raw/cleaned bars.
      3. Apply cleanData() + add_market_features() and require >= BARS_COUNT + EPISODE_STEPS + 2 bars.
    Returns sorted base symbol names (e.g., ['ADAUSDT', ...]).
    """
    assert os.path.isdir(base_data_dir), f"Data directory not found: {base_data_dir}"

    exclude_cfg = getattr(cfg, "EXCLUDE_SYMBOLS", None) or []
    exclude_set = set(str(s) for s in exclude_cfg)
    train_end_date = getattr(cfg, "TRAIN_END_DATE", None)
    cutoff_ts = (
        pd.to_datetime(train_end_date)
        if train_end_date is not None and str(train_end_date).strip() != ""
        else None
    )
    min_bars = int(cfg.BARS_COUNT) + int(cfg.EPISODE_STEPS) + 2

    feature_loader = OriginalDataFeature()
    retained: List[str] = []

    for fname in sorted(os.listdir(base_data_dir)):
        if not fname.endswith(".csv"):
            continue
        stem = fname[:-4]
        if stem in exclude_set:
            continue
        fpath = os.path.join(base_data_dir, fname)

        # Fast pre-check on Datetime column to skip post-cutoff / short CSVs cheaply
        dt_df = pd.read_csv(fpath, usecols=["Datetime"])
        if cutoff_ts is not None:
            if int((pd.to_datetime(dt_df["Datetime"]) <= cutoff_ts).sum()) <= 360:
                continue
        elif len(dt_df) <= 360:
            continue

        df = pd.read_csv(fpath)
        df.set_index("Datetime", inplace=True)
        if cutoff_ts is not None:
            df = df[pd.to_datetime(df.index) <= cutoff_ts]
        if len(df) <= 360:
            continue

        cleaned = feature_loader.cleanData(df)
        if len(cleaned) <= 360:
            continue

        cleaned = feature_loader.add_market_features(cleaned)
        if len(cleaned) < max(1, int(min_bars)):
            continue

        retained.append(stem.split("-")[0])

    resolved = sorted(list(set(retained)))
    assert len(resolved) > 0, (
        f"No symbols matched training filter in '{base_data_dir}' "
        f"(TRAIN_END_DATE={train_end_date}, min_bars={min_bars})."
    )
    return resolved


def _warn_if_train_dir_uses_oos_window(
    base_data_dir: str,
    effective_start: Optional[str],
    cfg: Any,
) -> bool:
    """Warns when train_data directory is paired with a post-TRAIN_END_DATE window."""
    path_parts = os.path.normpath(base_data_dir).split(os.sep)
    if "train_data" not in path_parts:
        return False

    train_end_cfg = getattr(cfg, "TRAIN_END_DATE", None)
    if (
        train_end_cfg is None
        or str(train_end_cfg).strip() == ""
        or effective_start is None
        or str(effective_start).strip() == ""
    ):
        return False

    if pd.to_datetime(effective_start) > pd.to_datetime(train_end_cfg):
        print(
            f"[PPO2_rl_test] WARNING: BASE_DATA_DIR='{base_data_dir}' points to train_data, "
            f"but evaluation starts at '{effective_start}' (> TRAIN_END_DATE='{train_end_cfg}'). "
            f"This evaluates Temporal OOS, NOT true In-Sample!"
        )
        return True
    return False


def _print_leaderboard_summary(engine: PPO2Engine, top_k: int = 5):
    lb_df = engine.last_leaderboard_df
    summary = engine.last_selection_summary or {}
    if lb_df is None or lb_df.empty:
        return

    print("\n" + "=" * 70)
    print(f" Top-{min(top_k, len(lb_df))} Checkpoints Leaderboard Summary")
    print("=" * 70)
    display_cols = [
        "rank",
        "model_name",
        "gate_pass",
        "plateau_score",
        "iqm_ir_2x",
        "iqm_sharpe",
        "median_mdd_pct",
        "beat_bh_ratio",
        "dsr_prob",
    ]
    existing_cols = [c for c in display_cols if c in lb_df.columns]
    print(lb_df[existing_cols].head(top_k).to_string(index=False))

    selected_paths = summary.get("selected_ensemble_paths", [])
    if selected_paths:
        print("\n[Recommended Formal Ensemble Settings (paste into PPO2_rl_test.py)]:")
        print("FORMAL = True")
        print(f"MODELS = {selected_paths!r}")
    elif summary.get("fallback_top_paths"):
        fallback_paths = summary["fallback_top_paths"]
        print("\n[Note: No checkpoint passed all strict hard gates. Top fallback settings]:")
        print("FORMAL = True")
        print(f"MODELS = {fallback_paths!r}")
    print("=" * 70)


def main():
    cfg = _load_training_cfg(CONFIG_PATH)
    resolved = resolve_eval_config(
        cfg=cfg,
        eval_preset=EVAL_PRESET,
        base_data_dir=BASE_DATA_DIR,
        output_dir=OUTPUT_DIR,
        test_start_date=TEST_START_DATE,
        test_end_date=TEST_END_DATE,
        is_start_date=IS_START_DATE,
        is_end_date=IS_END_DATE,
        filter_trained_symbols=FILTER_TRAINED_SYMBOLS,
        top_k=TOP_K,
        batch_size=BATCH_SIZE,
    )

    data_dir = resolved["base_data_dir"]
    output_dir = resolved["output_dir"]

    mode_str = (
        "Formal Live Execution"
        if FORMAL
        else "Historical Backtest & Leaderboard Ranking"
    )

    # Resolve target symbols (explicit SYMBOLS takes precedence over auto-filtering)
    if SYMBOLS is not None and len(SYMBOLS) > 0:
        target_symbols: Optional[List[str]] = list(SYMBOLS)
        symbols_mode_str = f"Explicit ({len(target_symbols)} symbols)"
    elif resolved["filter_trained_symbols"]:
        target_symbols = resolve_trained_symbols(data_dir, cfg)
        symbols_mode_str = f"Auto-Filtered Trained Universe ({len(target_symbols)} symbols)"
    else:
        target_symbols = None
        symbols_mode_str = "All symbols in data_dir"

    print("=" * 70)
    print(" PPO2 Dedicated Testing, Leaderboard & Order Export Environment")
    print(f" Mode: {mode_str}")
    print(f" Preset: {resolved['eval_preset']}")
    print(f" Config: {CONFIG_PATH}")
    print(f" Data Dir: {data_dir}")
    print(f" Symbols: {symbols_mode_str}")
    print(f" Output Directory: {output_dir}")
    print(f" Use Cache: {USE_CACHE}")
    print("=" * 70)


    # 1. Initialize PPO2Engine
    engine = PPO2Engine(
        formal=FORMAL,
        config=CONFIG_PATH,
        base_data_dir=data_dir,
        test_start_date=resolved["test_start_date"],
        test_end_date=resolved["test_end_date"],
        eval_batch_size=BATCH_SIZE,
    )
    print(f"[PPO2_rl_test] Parallel Symbol Batch Size: {engine.eval_batch_size}")
    if not FORMAL:
        print(
            f"[PPO2_rl_test] Evaluation Window: "
            f"[{engine.test_start_date or 'START'} -> {engine.test_end_date or 'END'}]"
        )
        _warn_if_train_dir_uses_oos_window(data_dir, engine.test_start_date, cfg)

    # 2. Prepare symbols and models
    engine.prepare(
        target_symbols=target_symbols,
        model_paths=MODELS,
        model_dir=MODEL_DIR,
    )

    if FORMAL:
        # Formal Live Mode: Export formal_if_order_map.json
        print("\n[PPO2_rl_test] Generating latest target order map for live execution...")
        order_map_path = os.path.join(output_dir, "formal_if_order_map.json")
        if_order_map = engine.get_if_order_map(output_path=order_map_path)
        print(f"[PPO2_rl_test] Completed. Total symbols in order map: {len(if_order_map)}")
        return if_order_map
    else:
        # Batch Test Mode: Stream evaluate all models & symbols, export CSV orders, manifests & leaderboard.csv
        print("\n[PPO2_rl_test] Starting streaming evaluation loop...")
        manifest_df = engine.run_test(
            output_dir=output_dir,
            top_k=TOP_K,
            use_cache=USE_CACHE,
        )
        _print_leaderboard_summary(engine, top_k=TOP_K)
        print(f"[PPO2_rl_test] Completed. Total records in consolidated manifest: {len(manifest_df)}")
        return manifest_df


if __name__ == "__main__":
    main()
