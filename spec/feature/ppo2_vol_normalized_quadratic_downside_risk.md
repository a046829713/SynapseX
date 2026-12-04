# 規格文件 (Specification): PPO2 因果波動率歸一化二次下行風險懲罰設計 (Volatility-Normalized Quadratic Downside Risk Penalty)

- **類別 (Category)**: `feature`
- **規格路徑 (Spec Path)**: [`spec/feature/ppo2_vol_normalized_quadratic_downside_risk.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_vol_normalized_quadratic_downside_risk.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
在完成前三步單變因消融實驗（[`spec/feature/ppo2_remove_vol_regime_abs.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_remove_vol_regime_abs.md) 移除 `vol_regime_abs`、[`spec/feature/ppo2_remove_time_states.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_remove_time_states.md) 移除 `time_states` 與 Time2Vec、[`spec/feature/ppo2_decouple_position_from_mamba.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_decouple_position_from_mamba.md) 解耦 `position` 不進入 Mamba2 骨幹）後，PPO2 策略在實測表現上仍呈現明顯的**「不是全開就是全關（Bang-Bang Control，$p_t \in \{0, 1\}$）」**行為，缺乏依據盤面信念與下行風險強弱而動態配置中間倉位（如 `0.2 -> 0.5 -> 0.8 -> 1.0`）的逐步建倉能力。

本規格作為**嚴格單變因消融實驗第四步（Step 4）**，目標是在**完全不動用共用特徵層 [`Brain/Common/DataFeature.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py)、不更動 14 維觀測空間、不更動解耦版 Mamba2 網路架構、不更動策略分佈與交易摩擦排程**的前提下，將現行停用中且具一次齊次性缺陷的 60 步半標準差增量懲罰，重構為**100% 封裝於 PPO2 環境層 [`State_time_step`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L13) 之嚴格馬可夫、因果波動率歸一化 $C^1$ Huber 二次下行風險（Semi-Variance）懲罰**（方案 A：風險與信念驅動之連續動態倉位定價），並於訓練日誌補齊唯讀倉位分佈觀測指標。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **獎勵函數與倉位最優解** | [`configs/training/ppo_v2.yaml:L67`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L67) 設 `W2_DOWNSIDE_RATIO: 0.0`，獎勵純粹為 $100 \cdot r_{p,t}^{\text{net}}$。30m K 棒 Kelly 曲率 $-\frac{1}{2}p_t^2 \sigma_t^2$ 極微弱，獎勵對倉位 $p_t$ 近乎線性，理論最優解落於端點 $\{0, 1\}$（開關機）。 | 導入因果波動率歸一化 Huber 二次下行風險懲罰：$R_t = \text{scale}\cdot(w_1 r_{p,t}^{\text{net}} - w_2 \cdot h_C(x_t)\sigma_{t-1})$，對 $p_t \in [0, 1]$ 具嚴格凹性，解析最優倉位為下行版 Fractional Kelly：$p_t^* \approx \text{clip}\!\left(\frac{w_1 \tilde{\mu}_t}{2 w_2 \mathbb{E}[\max(0,-z_t)^2]}, 0, 1\right)$，自然產生連續中間倉位與信念型逐步建倉。 |
| **既有下行風險設計缺陷** | [`State_time_step.calculate_step_downside_penalty`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L106-L133) 計算 60 步半標準差增量 $\Delta DR_t$：<br>1. 一次齊次（空手進場時 $\Delta DR_t = p_t \max(0, -r_t)/\sqrt{W}$ 嚴格線性於 $p_t$），無法產生內部解；<br>2. 深套時分母 $\sqrt{S_{t-1}}$ 反而鈍化邊際懲罰；<br>3. 具 60 步路徑記憶但 `PORTFOLIO_DIM=1` 不可觀測（POMDP）。 | 1. **嚴格二次凸性**：正常虧損區間（$x_t \le C$）懲罰 $\propto p_t^2$，滿倉承受半倉 $4\times$ 的下行懲罰；<br>2. **嚴格單步馬可夫**：移除 60 步 `return_history` 記憶與 `DOWNSIDE_WINDOW_SIZE`，與 `PORTFOLIO_DIM=1` 零 POMDP 衝突；<br>3. **嚴格單調遞增無鈍化**：進入 $>C\sigma$ 極端插針尾端時平滑銜接為常數斜率 $2C$，不鈍化也不爆炸。 |
| **職責邊界與跨幣種尺度一致性** | 若直接懲罰未歸一化平方虧損 $\max(0, -r_{p,t})^2 \propto \sigma_{t-1}^2$，在缺乏 `vol_regime_abs` 的 13 維市場特徵下，BTC（$\sigma \approx 0.3\%$）與高波動山寨幣（$\sigma \approx 3\%$）風險懲罰強度相差 $10\times$ 以上；且若為此修改共用 `DataFeature.py` 的 `Prices` 結構，將違背單一職責原則並污染非 PPO2 演算法。 | 在 [`State_time_step`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L13) **內部自給自足**維護嚴格因果 EWMA 方差 `self._ewma_var`（僅匯入共用常數 `VOL_LONG_SPAN=60`、`VOL_FLOOR=1e-4` 保持數學口徑一致）：`reset()` 依 `bars_count` 歷史收盤價暖機，`step()` 先取 $\sigma_{t-1}$ 算懲罰後再 $O(1)$ 更新。**`Brain/Common/DataFeature.py`、`Prices`（23 欄）與 `PPO2DataAdapter` 全數零改動！** |
| **停損平倉摩擦干擾** | 原實作將包含交易手續費的淨報酬 `current_p_return` 送入下行懲罰，導致空手進場或停損平倉（`1.0 -> 0.0`）產生的負手續費額外遭受下行懲罰。 | 改以**毛曝險對數報酬** `gross_p_return` 計罰，只針對方向性市場曝險虧損課徵下行懲罰；停損砍倉（`target_pos = 0`）所付之手續費與滑點絕不觸發額外下行懲罰，杜絕深套死扛誘因。 |
| **訓練遙測可視性** | [`PPO2_rl_train.py:L653-L669`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L653-L669) 僅印出 `Avg|Pos|(100)`，無法區分「一半時間滿倉＋一半時間空手」與「持續持有半倉」。 | 新增三個零侵入唯讀遙測指標：`MidPos(100)`（$0.10 < |p_t| < 0.90$ 步數佔比）、`StepDelta(100)`（交易時平均單次調倉幅度 `Turnover / Trades`）、`DownPen(100)`（回合累積加權下行懲罰量級）。 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
1. **現行獎勵停用下行約束且原計算具一次齊次與鈍化缺陷**：
   - 獎勵公式與呼叫位置：[`Brain/PPO2/lib/environment.py:L189-L196`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L189-L196)（以含手續費的 `current_p_return` 呼叫 `calculate_step_downside_penalty`）。
   - 60 步半標準差增量計算位置：[`Brain/PPO2/lib/environment.py:L95-L133`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L95-L133)。
   - 現行設定檔停用位置：[`configs/training/ppo_v2.yaml:L65-L68`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L65-L68)（`W2_DOWNSIDE_RATIO: 0.0`、`DOWNSIDE_WINDOW_SIZE: 60`）。
2. **因果波動率常數單一真相來源與 SRP 封裝**：
   - [`Brain/Common/DataFeature.py:L19-L20`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py#L19-L20) 定義 `VOL_FLOOR = 1e-4`、`VOL_LONG_SPAN = 60`（EWMA 遞迴係數 $\alpha = 2 / (60 + 1)$）。
   - 於 [`State_time_step`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L13) 內部以 `bars_count = 300` 根歷史收盤價暖機時，初始截斷誤差僅 $(59/61)^{300} \approx 4.5 \times 10^{-5}$，且不污染共用 `Prices` 結構。
3. **舊參數 `DOWNSIDE_WINDOW_SIZE` 傳遞鏈**：
   - [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`tests/diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py)。
4. **係數量級校準（30m K 棒數學推導）**：
   - 30 分鐘線一年共 $48 \times 365 = 17,520$ 根（$\sqrt{17520} \approx 132.4$）；標準化下行二階矩 $\mathbb{E}[\max(0, -z_t)^2] \approx 0.50$。
   - 在 $x_t \le C$ 區間，解析最優倉位 $p_t^* \approx \text{clip}(\tilde{\mu}_t / w_2, 0, 1)$（$w_1 = 1.0$）。設初始基準 `W2_DOWNSIDE_RATIO: 0.10` 與 `DOWNSIDE_CLIP_SIGMA: 5.0`：條件年化 Sharpe `2.6 / 6.6 / 13.2` 分別對應最優倉位 `0.20 / 0.50 / 1.00`，波動擴張（`vol_expansion > 0`）時自然自動降倉。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`Brain/PPO2/lib/environment.py:L1-L220,L315-L345`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L1-L220) | **In-Scope** | ① 移除未使用之 `deque`、`self.downside_window_size`、`self.return_history` 與舊版 `calculate_downside_risk_numpy()`；<br>② `State_time_step.__init__()` 移除 `downside_window_size` 與冗餘 `**kwargs`，改為嚴格必填參數 `downside_clip_sigma: float` 並加正值斷言，初始化 `_vol_alpha = 2 / (VOL_LONG_SPAN + 1)` 與 `_ewma_var`；<br>③ 新增 `_init_causal_ewma_var()` 與 `_current_sigma_prev()`，於 `reset()` 以 `close[start : offset]` 暖機因果 EWMA 方差，並於 `step()` 先取 $\sigma_{t-1}$ 算懲罰後再以 `log(close / prev_close)^2` 做 $O(1)$ 更新；<br>④ 重寫 `calculate_step_downside_penalty(gross_p_return, sigma_prev)` 為因果波動率歸一化 $C^1$ Huber 二次下行風險懲罰；<br>⑤ `TrainingEnv.__init__()` 直接嚴格綁定 `cfg_training.DOWNSIDE_CLIP_SIGMA`。 |
| **項目 2** | [`configs/training/ppo_v2.yaml:L62-L68`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L62-L68) | **In-Scope** | 移除廢棄鍵 `DOWNSIDE_WINDOW_SIZE: 60`，新增 `DOWNSIDE_CLIP_SIGMA: 5.0`，並將 `W2_DOWNSIDE_RATIO` 由 `0.0` 調整為 `0.10`。其餘所有超參數 100% 維持不變。 |
| **項目 3** | [`Brain/PPO2/lib/Evaluator.py:L90-L141`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L90-L141)、[`Brain/PPO2/lib/engine.py:L90-L94,L334-L337,L522-L526,L820-L824,L873-L877`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py#L90-L94)、[`tests/diagnose_ppo2_feature_attribution.py:L258-L270`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py#L258-L270) | **In-Scope** | 將 `downside_window_size` / `DOWNSIDE_WINDOW_SIZE` 徹底替換為 `downside_clip_sigma` / `DOWNSIDE_CLIP_SIGMA`，採嚴格 fail-fast 直接讀取（不保留 `getattr` 舊設定相容層），並同步傳遞至 `State_time_step` 與 `PPO2Evaluator`。 |
| **項目 4** | [`PPO2_rl_train.py:L469-L695`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L469-L695) | **In-Scope** | 新增 strictly read-only 訓練遙測指標：`MidPos(100)`（$0.10 < |p_t| < 0.90$ 佔比）、`StepDelta(100)`（有交易時之平均單步調倉幅度 `Turnover / Trades`）與 `DownPen(100)`（回合累積 `weight_scale * w2 * downside_penalty`），零干預訓練邏輯與梯度計算。 |
| **項目 5** | [`tests/test_ppo2_quadratic_downside_risk.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_quadratic_downside_risk.py) (新增) | **In-Scope** | 建立專責單元與整合測試套件，完整驗證數學性質（二次凸性、$C^1$ Huber 尾端連續可微性、跨幣種尺度不變性、內部因果 EWMA 與 `DataFeature` 精確對齊及零前視、停損手續費零連坐、$w_2=0$ 零回歸、`Prices` 23 欄與 `(300, 14)` 觀測不變、及 `PPO2Engine`/`PPO2Evaluator`/`SubprocVecEnv` 端到端整合）。 |
| **項目 6** | [`Brain/Common/DataFeature.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py)、[`Brain/Common/env_components.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/env_components.py)、[`Brain/PPO2/lib/data_adapter.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py)、[`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/leaderboard.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/leaderboard.py)、[`Brain/PPO2/lib/statistics.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/statistics.py)、[`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py)、`Brain/DQN/*`、`Brain/HopeDQN/*` | **Out-of-Scope** | **明確保留 100% 不更動**：共用資料層 `DataFeature.py`（`Prices` 嚴格維持 23 欄）、`PPO2DataAdapter`、觀測空間 `(300, 14)`、解耦 Mamba2 網路（`4,964,643` 參數）、Sigmoid Squashed-Gaussian 策略、6-tuple `RolloutBuffer`、回測 Leaderboard / Manifest 欄位結構及舊版 DQN/HopeDQN 環境全數零更動，嚴格守住單一職責與單變因邊界。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **嚴格單一職責封裝 (SRP)**：因果波動率估計 `self._ewma_var` 屬於 PPO2 獎勵塑形之私有環境狀態，100% 封裝於 [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py) 之 `State_time_step`，不對共用層 `Brain/Common/DataFeature.py`、`Prices` 或 `PPO2DataAdapter` 產生任何耦合。
  - **嚴格因果性保證**：第 $t$ 步（`offset = t`）先以僅依賴 $0 \dots t-1$ 收盤價之 `self._current_sigma_prev()` 計算懲罰，之後才以第 $t$ 根收盤報酬遞推更新 `self._ewma_var` 供第 $t+1$ 步使用，零前視偏差。
  - **嚴格 Fail-Fast 最新介面（不保留舊版相容層）**：徹底移除 `DOWNSIDE_WINDOW_SIZE` / `downside_window_size`、`return_history`、`calculate_downside_risk_numpy` 以及 `State_time_step.__init__` 的 `**kwargs` 與 `getattr` 回退；所有設定檔與呼叫端皆強制對齊最新的 `DOWNSIDE_CLIP_SIGMA` / `downside_clip_sigma`。
  - **觀測與模型張量形狀不變**：模型輸入輸出形狀 `(300, 14) -> (1,)` 與網路結構 100% 不變，可與 Step 3 基線進行嚴格單變因對照。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不更動** 共用特徵層 [`Brain/Common/DataFeature.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py) 與 [`Brain/PPO2/lib/data_adapter.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py)。
  - **不導入** 方案 B 之非對稱進場步幅懲罰（$\eta_{\text{in}} \max(0, \Delta p_t)^2$）：保留至未來 Step 5 視 Step 4 實證倉位分佈再行決定。
  - **不更動** `DEADZONE_THRESHOLD: 0.03`、`REBALANCE_THRESHOLD: 0.05`、`ENT_COEF: 0.0002`、`LEARNING_RATE`、`FRICTION_ANNEAL_*`、`PORTFOLIO_DIM: 1` 或任何 `SSM_CFG` 設定。
  - **不新增** `unrealized_return`、帳戶 MDD 等路徑依賴狀態至觀測空間，亦不更動 `PPO2Evaluator.compute_symbol_metrics()` 回傳鍵名或 `leaderboard.csv` 結構。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 在 PPO2 環境層自封裝因果波動率與二次下行風險懲罰 ([`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py))**
  - [x] 僅從 `Brain.Common.DataFeature` 匯入既有常數 `VOL_FLOOR, VOL_LONG_SPAN`（零更動 `DataFeature.py` 與 `data_adapter.py`）。
  - [x] 移除不再使用的 `collections.deque` 匯入、`self.downside_window_size`、`self.return_history` 與舊版 `calculate_downside_risk_numpy()`。
  - [x] 更新 `State_time_step.__init__()` 移除 `downside_window_size` 與 `**kwargs`，改收嚴格必填參數 `downside_clip_sigma: float` 並加上正值斷言，初始化 `_vol_alpha` 與 `_ewma_var`。
  - [x] 新增 `_init_causal_ewma_var()` 與 `_current_sigma_prev()`，於 `reset()` 以 `close[max(0, offset - bars_count) : offset]` 暖機嚴格因果 EWMA 方差。
  - [x] 重寫 `calculate_step_downside_penalty(self, gross_p_return: float, sigma_prev: float) -> float` 實作因果波動率歸一化 $C^1$ Huber 二次下行風險懲罰。
  - [x] 在 `State_time_step.step()` 先取 `sigma_prev = self._current_sigma_prev()` 搭配 `gross_p_return` 計算 `downside_penalty`，再以 `log(close_price / safe_prev_close)^2` 做 $O(1)$ 遞推更新 `self._ewma_var`。
  - [x] 更新 `TrainingEnv.__init__()` 直接嚴格綁定 `cfg_training.DOWNSIDE_CLIP_SIGMA`。
- [x] **步驟 2: 對齊設定檔與介面參數傳遞 ([`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`tests/diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py))**
  - [x] 更新 `configs/training/ppo_v2.yaml`：移除 `DOWNSIDE_WINDOW_SIZE: 60`，新增 `DOWNSIDE_CLIP_SIGMA: 5.0`，設 `W2_DOWNSIDE_RATIO: 0.10`。
  - [x] 更新 `PPO2Evaluator`、`PPO2Engine` 與 `tests/diagnose_ppo2_feature_attribution.py`，將 `downside_window_size` / `DOWNSIDE_WINDOW_SIZE` 徹底替換為嚴格綁定的 `downside_clip_sigma` / `DOWNSIDE_CLIP_SIGMA`。
- [x] **步驟 3: 新增唯讀倉位分佈與懲罰量級訓練遙測 ([`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 在 `PPO2.train()` 追蹤每個 worker 的 `episode_mid_pos_steps`（`0.10 < abs(pos) < 0.90`）與 `episode_downside_pen`（累積 `weight_scale * w2_downside_ratio * downside_penalty`）。
  - [x] 在 `[Iter #...]` 輸出尾端新增 `MidPos(100)`、`StepDelta(100)` 與 `DownPen(100)`，並在 episode 結束重置對應累加器。
- [x] **步驟 4: 代碼防禦、清理與測試撰寫**
  - [x] 確認 `Brain/Common/DataFeature.py` 與 `Brain/PPO2/lib/data_adapter.py` 零改動，且 `Brain/PPO2/` 與 `PPO2_rl_train.py` 不再殘留 `DOWNSIDE_WINDOW_SIZE`、`downside_window_size`、`return_history` 或 `calculate_downside_risk_numpy` 死代碼。
  - [x] 新增並執行 [`tests/test_ppo2_quadratic_downside_risk.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_quadratic_downside_risk.py) 驗證全部數學、因果與整合驗收條件。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`Brain/PPO2/lib/environment.py:L1-L225,L320-L345`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L1-L225)
```python
from Brain.Common.DataFeature import Prices, OriginalDataFeature, VOL_FLOOR, VOL_LONG_SPAN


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
    ):
        super().__init__(
            bars_count=bars_count,
            commission_perc=commission_perc,
            model_train=model_train,
            default_slippage=default_slippage,
            N_steps=N_steps,
        )
        assert float(w2_downside_ratio) >= 0.0, "w2_downside_ratio must be >= 0.0"
        assert float(downside_clip_sigma) > 0.0, "downside_clip_sigma must be > 0.0"
        assert float(weight_scale) > 0.0, "weight_scale must be > 0.0"

        self.deadzone_threshold = deadzone_threshold
        self.rebalance_threshold = rebalance_threshold
        self.downside_clip_sigma = float(downside_clip_sigma)
        self._vol_alpha = 2.0 / (float(VOL_LONG_SPAN) + 1.0)
        self._ewma_var = float(VOL_FLOOR * VOL_FLOOR)
        ...

    def _init_causal_ewma_var(self) -> float:
        start = max(0, self._offset - self.bars_count)
        window_closes = np.maximum(
            np.asarray(self._prices.close[start : self._offset], dtype=np.float64),
            1e-8,
        )
        if window_closes.size < 2:
            return float(VOL_FLOOR * VOL_FLOOR)

        log_rets = np.log(window_closes[1:] / window_closes[:-1])
        sq_rets = log_rets * log_rets
        ewma_var = float(sq_rets[0])
        one_minus_alpha = 1.0 - self._vol_alpha
        for r_sq in sq_rets[1:]:
            ewma_var = one_minus_alpha * ewma_var + self._vol_alpha * float(r_sq)
        return ewma_var

    def _current_sigma_prev(self) -> float:
        return max(float(np.sqrt(max(self._ewma_var, 0.0))), float(VOL_FLOOR))

    def calculate_step_downside_penalty(
        self, gross_p_return: float, sigma_prev: float
    ) -> float:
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
```
在 `State_time_step.step()` 中：
```python
        # Evaluate causal ex-ante sigma_{t-1} BEFORE incorporating current bar close
        sigma_prev = self._current_sigma_prev()
        downside_penalty = self.calculate_step_downside_penalty(
            gross_p_return=gross_p_return,
            sigma_prev=sigma_prev,
        )
        self.last_downside_penalty = downside_penalty

        # Advance causal EWMA variance state with current bar close-to-close return for step t+1
        bar_cc_log_ret = float(np.log(close_price / safe_prev_close))
        self._ewma_var = (
            (1.0 - self._vol_alpha) * self._ewma_var
            + self._vol_alpha * (bar_cc_log_ret * bar_cc_log_ret)
        )
        self._prev_close = close_price

        # Risk-adjusted single-step net portfolio reward
        reward = float(
            self.weights["weight_scale"] * self.weights["w1_step_return"] * current_p_return
            - self.weights["weight_scale"] * self.weights["w2_downside_ratio"] * downside_penalty
        )
```

#### 3.2.2 [`configs/training/ppo_v2.yaml:L62-L68`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L62-L68)
```yaml
# Environment Rebalance & Reward Parameters
DEADZONE_THRESHOLD: 0.03
REBALANCE_THRESHOLD: 0.05
W1_STEP_RETURN: 1.0
W2_DOWNSIDE_RATIO: 0.10
DOWNSIDE_CLIP_SIGMA: 5.0
WEIGHT_SCALE: 100.0
```

#### 3.2.3 [`PPO2_rl_train.py:L469-L695`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L469-L695)
於 `PPO2.train()` 補齊唯讀遙測累加器並於 `[Iter #...]` 輸出尾端附加 `MidPos(100)`、`StepDelta(100)`、`DownPen(100)`。

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 執行專責二次下行風險數學、因果與整合單元測試套件:
/home/b0457812963/Mamba3RL/bin/python -m unittest tests/test_ppo2_quadratic_downside_risk.py -v

# 2. 驗證 PPO2Engine 載入最新設定與參數綁定:
/home/b0457812963/Mamba3RL/bin/python -c "from Brain.PPO2.lib.engine import PPO2Engine; e = PPO2Engine(formal=False, config='configs/training/ppo_v2.yaml'); print('Engine OK:', e.w2_downside_ratio, e.downside_clip_sigma)"
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. 數學性質與功能正確性 (Mathematical & Functional Correctness)**:
  - [x] **零上漲懲罰**：當 `gross_p_return >= 0.0` 時，`calculate_step_downside_penalty()` 嚴格回傳 `0.0`。
  - [x] **零回歸等價性**：當 `w2_downside_ratio == 0.0` 時，`downside_penalty == 0.0` 且 `reward == weight_scale * w1_step_return * current_p_return`（誤差 `< 1e-12`）。
  - [x] **嚴格二次凸性與內部最優解**：$p = 1.0$ 懲罰約為 $p = 0.5$ 之 $4\times$，且預期優勢 $\tilde{\mu} = 0.05$、`w2 = 0.10` 下之期望獎勵最大值嚴格落於內部點 $p^* \in (0.4, 0.6)$。
  - [x] **跨幣種尺度不變性**：$\sigma = 0.003$ 與 $\sigma = 0.030$ 同標準化跌幅下之無因次懲罰比 `downside_penalty / abs(gross_p_return)` 完全相等（誤差 `< 1e-12`）。
  - [x] **停損手續費零連坐**：持倉 `1.0` 執行清倉 `0.0`（`gap = 0`），儘管 `current_p_return < 0`，`gross_p_return == 0.0` 且 `downside_penalty == 0.0`。
  - [x] **嚴格馬可夫獨立性**：連續 11 根相同跌幅之等波動序列，其第 11 步懲罰與首步完全相等（誤差 `< 1e-12`），無視窗棘輪與鈍化。
- [x] **2. 因果性、精度對齊與邊界處理 (Causality, Parity & Edge Cases)**:
  - [x] **內部 EWMA 精度與零前視因果性**：驗證 `State_time_step._current_sigma_prev()` 在 `reset()` 與後續 50 步遞推中與 `DataFeature.py` 原始全歷史 EWMA 公式相對誤差 `< 1e-4`；篡改第 `t` 根及之後價格時，第 `t` 步 `sigma_prev` 嚴格不變（誤差 `== 0.0`），第 `t+1` 步才反映變化。
  - [x] **$C^1$ Huber 尾端平滑性**：在 $z = C = 5.0$ 左右函數值與一階導數連續；極端暴跌 $z = 20.0$ 精確輸出 $175\sigma$（單調大於 $z = 10.0$ 且顯著小於 $400\sigma$）。
  - [x] **防禦與嚴格 Fail-Fast 檢查**：平盤價格與零波動安全鉗制至 `VOL_FLOOR`；非法參數觸發 `AssertionError`；傳入舊鍵 `downside_window_size` 觸發 `TypeError`。
- [x] **3. 職責邊界與端到端整合驗證 (SRP Boundaries & Integration Verification)**:
  - [x] **共用特徵層零修改與觀測不變**：確認 `Brain/Common/DataFeature.py` 與 `Brain/PPO2/lib/data_adapter.py` 零 diff、`len(Prices._fields) == 23`、`"sigma_prev" not in Prices._fields`、`State_time_step.getStateShape() == (300, 14)` 且與 `PPO2DataAdapter.extract_latest_obs()` bit-for-bit 一致。
  - [x] **端到端管線與真實 CSV 實跑驗證**：驗證 `TrainingEnv`（含真實 `ADAUSDT-F-30-Min` CSV）、`SubprocVecEnv`、`PPO2Engine` 與 `PPO2Evaluator` 皆正常運作且無 NaN/Inf 或例外。
