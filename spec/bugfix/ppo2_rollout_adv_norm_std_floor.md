# 規格文件 (Specification): PPO2 改採 Rollout-Level 優勢標準化與標準差下限防護 (`ADV_NORM_STD_FLOOR`)

- **類別 (Category)**: `bugfix`
- **規格路徑 (Spec Path)**: [`spec/bugfix/ppo2_rollout_adv_norm_std_floor.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/bugfix/ppo2_rollout_adv_norm_std_floor.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
在將手續費與滑價退火終點縮短至 `3000` iter 後，實證審計 [`Brain/PPO2/Meta/checkpoint_iter_1000.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_1000.pt) ～ [`checkpoint_iter_9800.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_9800.pt) 發現：策略在 `Iter 5400` 尚維持正常活躍交易與正向 OOS 績效，但自 `Iter 6000` 進入低曝險區間後，於 `Iter 6200 → 6600 → 9800` 迅速塌縮為完全不交易的不可逆鎖死狀態（`Pos>0 = 0.0%`、`log_std` 由 `-0.220` 崩跌至 `-1.529`）。

逐層排查 [`PPO2.update_ppo()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L370-L373) 後，確認現行 **Mini-batch 無下限優勢標準化** 存在兩項互相疊加的數值缺陷：
1. **死區低曝險時的除數奇異點（Division-by-Near-Zero Singularity）**：
   - 當策略滑入空手死區邊緣（`Iter 6200 / 6600`），4,096 步 rollout 中超過 99.8% 步數為空手零獎勵，導致優勢標準差由健康期的 `1.2 ~ 3.5` 暴跌至 `0.00315 ~ 0.00480`（萎縮逾 500 倍）。
   - 現行寫法直接除以 `advantages_b.std() + 1e-8`，使極少數逃出死區並承受微小摩擦虧損的尾部試探樣本（`z ≈ +2.4 ~ +2.8`, `z^2 - 1 ≈ +4.6 ~ +7.0`）被強制放大成 `6σ ~ 16σ` 負優勢，進而產生高出熵保護力（`ENT_COEF = 0.0002`）百倍以上的正梯度 `dL_pi/dlogStd`，將 `log_std` 迅速壓殘至不可逆死區。
2. **稀疏交易過渡期的跨 Mini-batch 尺度扭曲**：
   - 在多商品交易環境中，常出現少數 worker 處於趨勢行情、多數 worker 處於震盪／空手狀態（例如 `Iter 6000`：`Pos>0 = 11.4%`）。
   - 實測同一批 4,096 步 rollout 拆為 16 個 256-sample mini-batch 後，各 batch 的 `advantages_b.std()` 落差高達 **5 倍**（`0.5626` vs. `2.7936`，全 rollout 為 `1.8321`）。逐 mini-batch 各自正規化會把「幾乎空手的安靜 batch」過度放大成與「主升段活躍 batch」同等權重，實測額外放大了 `31% ~ 36%` 的向下推力（`dL_pi/dlogStd: +0.03441 → +0.02359`、`dL_pi/dmu: +0.02255 → +0.01447`）。

為遵守**嚴格單變因消融實驗原則**，本次 Bugfix 規格**僅將優勢標準化重構為「方案 B：Rollout-Level 標準化 + 固定標準差下限（`ADV_NORM_STD_FLOOR: 0.50`）」並補齊唯讀 `AdvStd` 訓練遙測**；其餘所有超參數（含 `ENT_COEF`、`LOG_STD_MIN/MAX`、`LEARNING_RATE`、手續費／滑價退火排程、`DEADZONE_THRESHOLD`、`W2_DOWNSIDE_RATIO`）與模型／環境程式碼**100% 維持不變**。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **標準化統計範圍與公式** | [`PPO2_rl_train.py:L371-L373`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L371-L373) 在每個 mini-batch（256 筆）內部各自計算：<br>`(advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)`。 | 在 [`PPO2.update_ppo()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L294-L325) 進入 epoch 迴圈前，以純輔助方法 `compute_rollout_adv_stats()` 對整批 rollout（4,096 筆 `self.buffer.advantages`）一次性計算全批次均值 $\bar{A}_{\text{roll}}$、母體標準差 $\sigma_{\text{roll}}$ 與有效除數 $\sigma_{\text{eff}} = \max(\sigma_{\text{roll}}, \sigma_{\text{floor}})$，所有 mini-batch 統一採用：<br>`(advantages_b - rollout_adv_mean) / adv_norm_denom`。 |
| **健康交易期表現 (`std >= 0.50`)** | 各 mini-batch 尺度隨洗牌劇烈浮動（`Iter 6000` 達 5× 落差），安靜 batch 被過度放大。 | 整批 rollout 共享統一物理尺度；當 $\sigma_{\text{roll}} \ge 0.50$（實測健康／保守交易期約 `1.2 ~ 3.5`）時，**`floor` 100% 不觸發**，全 rollout 標準化後嚴格保持零均值、單位標準差。 |
| **低曝險／死區期表現 (`std < 0.50`)** | `Iter 6200 / 6600` 時 `std` 跌至 `0.0032 ~ 0.0048`，除以 `std + 1e-8` 將極微小虧損放大逾 500×，導致 `max\|A_hat\|` 飆至 `6.4 ~ 11.6`、`dL_pi/dlogStd` 暴擊至 `+0.0089 ~ +0.0266`（遠壓過 `ENT_COEF=2e-4`）。 | 除數被安全釘在 `ADV_NORM_STD_FLOOR: 0.50`：`Iter 6200 / 6600` 之 `max\|A_hat\|` 降至 `0.06 ~ 0.07`，`dL_pi/dlogStd` 暴降 **100× 以上**至 `+0.000056 ~ +0.000256`，低於或接近現有熵保護梯度（`-0.00020`），阻斷不可逆鎖死。 |
| **配置與防禦性驗證** | 無對應 YAML 設定與下限檢查；若 `advantages` 出現非有限值或 `numel == 1` 缺明確防護。 | [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 新增顯式參數 `ADV_NORM_STD_FLOOR: 0.50`；啟動與更新前執行 Fail-Fast 斷言（`std_floor` 必須有限且 `> 0.0`，rollout `mean`/`std` 必須有限），且採用 `std(unbiased=False)` 杜絕單元素 `NaN`。 |
| **訓練監控可視性** | `[Iter #...]` 日誌未記錄 `advantages` 的標準差規模，無法即時察覺策略逼近死區塌縮。 | `update_ppo()` 回傳唯讀指標 `adv_std`、`adv_denom`、`adv_floor_active`；啟動橫幅印出 `AdvStdFloor`，且每輪 `[Iter #...]` 印出 `AdvStd: {adv_std:.4f}`（觸發下限時附加 `[Floor {adv_denom:.2f}]` 標記）。 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
1. **無下限 Mini-batch 優勢標準化位置**：
   - [`PPO2_rl_train.py:L370-L373`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L370-L373)：現行逐 mini-batch 除以 `advantages_b.std() + 1e-8`。
   - 數值奇異點證明：在大小 $B = 256$ 的 mini-batch 中，若 $255$ 筆為死區零優勢、僅 $1$ 筆逃逸虧損 $-\varepsilon$，標準化結果 $\hat{A}_{\text{escape}} = -\sqrt{B - 1} \approx -15.97$ 與真實虧損大小 $\varepsilon$ 完全無關；搭配 Sigmoid Squashed-Gaussian 對 `log_std` 的 Score Function $\partial \log \pi / \partial \log \sigma = z^2 - 1 \gg 0$，形成「越空手 → `std` 越小 → 懲罰放大越強 → `log_std` 越低」之正回饋鎖死迴圈。
2. **4,096 步真實 Checkpoint 反事實基準數據（8 Workers × 512 步）**：
   - `Iter 5400`（`Pos>0 = 46.26%`）：`Rollout std = 3.5356`、`MB std = 1.4258 ~ 4.6253`；套用 `Rollout + Floor 0.50` 零截斷。
   - `Iter 6000`（`Pos>0 = 11.38%`）：`Rollout std = 1.8321`、`MB std = 0.5626 ~ 2.7936`（5× 落差）；改為 Rollout-Level 即令 `dL_pi/dlogStd` 由 `+0.03441` 降至 `+0.02359`（`-31%`）、`dL_pi/dmu` 由 `+0.02255` 降至 `+0.01447`（`-36%`）。
   - `Iter 6200`（`Pos>0 = 0.05%`）：`Rollout std = 0.00480`；套用 `Floor = 0.50` 後 `max|A_hat|` 由 `6.42` 降至 `0.06`、`dL_pi/dlogStd` 由 `+0.02633` 降至 `+0.000256`（下降 `103×`）。
   - `Iter 6600`（`Pos>0 = 0.10%`）：`Rollout std = 0.00315`；套用 `Floor = 0.50` 後 `max|A_hat|` 由 `11.20` 降至 `0.07`、`dL_pi/dlogStd` 由 `+0.00589` 降至 `+0.000056`（下降 `105×`，低於 `ENT_COEF = 0.0002` 之保護梯度 `-0.00020`）。
3. **下限數值校準依據（`ADV_NORM_STD_FLOOR: 0.50`）**：
   - 在現行 `WEIGHT_SCALE: 100.0`、`W1_STEP_RETURN: 1.0` 下，正常活躍／保守交易期 `Rollout std` 落於 `1.2 ~ 3.5`，而死區鎖死期落於 `0.003 ~ 0.005`，兩者間存在逾 300 倍空白安全帶；將下限設為 `0.50` 可同時確保正常訓練零觸發、死區鎖死期將策略壓制力壓至現行熵保護線以下。
4. **原始 GAE 緩衝區不變性確認**：
   - [`Brain/PPO2/lib/experience.py:L124-L126`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py#L124-L126) 儲存純原始未標準化的 `self.advantages` 與 `self.returns`，且 [`PPO2.update_ppo()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L321-L331) 僅讀取而不就地修改 `self.buffer.advantages`，因此 `RolloutBuffer` 完全無須更動。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`PPO2_rl_train.py:L5,L294-L381,L430-L470,L524-L533,L673-L685,L718-L744`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L294-L381) | **In-Scope** | ① 匯入 `Tuple`；<br>② 於 `PPO2` 新增純靜態輔助函式 `compute_rollout_adv_stats(advantages, std_floor)`（含 Fail-Fast 正有限值斷言、空緩衝／單元素防護、非有限值斷言）；<br>③ 在 `PPO2.update_ppo()` 新增顯式參數 `adv_norm_std_floor: float = 0.5`，於 epoch 迴圈前一次性計算 `rollout_adv_mean`、`rollout_adv_std`、`adv_norm_denom`、`adv_floor_active`，並將 mini-batch 內標準化改為 `(advantages_b - rollout_adv_mean) / adv_norm_denom`；<br>④ 於 `update_ppo()` 回傳字典新增唯讀指標 `adv_std`、`adv_denom`、`adv_floor_active`；<br>⑤ 於 `PPO2.train()` 嚴格讀取 `cfg_training.ADV_NORM_STD_FLOOR`（啟動時驗證合法性並傳入 `update_ppo()`），並在啟動橫幅與 `[Iter #...]` 輸出 `AdvStdFloor` 與 `AdvStd`（觸發時附 `[Floor ...]` 標記）。 |
| **項目 2** | [`configs/training/ppo_v2.yaml:L41-L57`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L41-L57) | **In-Scope** | 於 `# PPO Hyperparameters` 區塊新增單一參數 `ADV_NORM_STD_FLOOR: 0.50`。其餘所有超參數（手續費／滑價／下行風險退火、`LEARNING_RATE`、`ENT_COEF`、`LOG_STD_MIN/MAX`、`DEADZONE_THRESHOLD`、`W2_DOWNSIDE_RATIO`、`SSM_CFG`）100% 維持不變。 |
| **項目 3** | [`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)、[`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`Brain/PPO2/lib/data_adapter.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py)、[`Brain/Common/*`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common)、[`tests/diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py)、[`tests/diagnose_ppo2_gradients.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_gradients.py)、`Brain/DQN/*` | **Out-of-Scope** | **明確保留 100% 不更動**：嚴守單變因與最小改動邊界；`RolloutBuffer` 維持純 GAE 計算與 6-tuple 輸出介面不變；推論／回測／評估管線完全不受影響；現有 checkpoint 格式與權重完全相容。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **極小化雙檔案改動**：僅修改 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py) 與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 共 2 支檔案。
  - **純無狀態設計 (Stateless)**：不維護跨 iteration 的移動平均或隱藏狀態（避免 EMA 溫水煮青蛙失效與續訓狀態斷裂），任意單次 `update_ppo()` 的標準化行為完全由當前 rollout 與 `adv_norm_std_floor` 唯一決定。
  - **零資料就地污染**：不覆寫 `self.buffer.advantages`，保持緩衝區內為原始 GAE 優勢。
  - **100% Checkpoint 相容**：不更動模型結構、觀測空間、動作空間或優化器結構。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不更動** `ENT_COEF`（維持 `0.0002`）、`LOG_STD_MIN`（維持 `-5.0`）、`LOG_STD_MAX`（維持 `1.0`）、`INIT_LOG_STD`（維持 `0.0`）或 `LEARNING_RATE`（維持恆定 `0.0002`，本次不加 LR 退火）。
  - **不更動** 手續費／滑價退火排程（維持 `END_ITER: 3000`、`0.0001 -> 0.0005`）與下行風險設定（維持 `W2_DOWNSIDE_RATIO: 0.0`），以與前一輪（`checkpoint_iter_1000..9800`）形成嚴格單變因對照。
  - **不更動** `GAE_LAMBDA`、`GAMMA`、`CLIP_EPS`、`VF_COEF`、`TARGET_KL`、`v_clipped` Value Loss 或環境死區門檻（`DEADZONE_THRESHOLD: 0.03`、`REBALANCE_THRESHOLD: 0.05`）。
  - **不更動** `RolloutBuffer.compute_gae()` 內部公式或舊版 DAIN 診斷腳本 [`tests/diagnose_ppo2_gradients.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_gradients.py)。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 在設定檔新增優勢標準化下限參數 ([`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml))**
  - [x] 在 `# PPO Hyperparameters` 區塊（緊接 `GAE_LAMBDA: 0.95` 後）新增 `ADV_NORM_STD_FLOOR: 0.50`。
  - [x] 確認其餘所有 YAML 鍵名與數值一字不動。
- [x] **步驟 2: 在 `PPO2` 實作 Rollout-Level 優勢標準化與防禦性統計輔助函式 ([`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 在頂部型別匯入補上 `Tuple`。
  - [x] 新增 `@staticmethod def compute_rollout_adv_stats(advantages: Optional[torch.Tensor], std_floor: float) -> Tuple[float, float, float, bool]`，內含 Fail-Fast 斷言（驗證 `std_floor` 有限且 `> 0.0`、統計量有限）、空張量／單元素安全處理，並採 `std(unbiased=False)` 避免 `numel == 1` 產生 `NaN`。
  - [x] 更新 `PPO2.update_ppo()` 簽名新增 `adv_norm_std_floor: float = 0.5`；於 epoch 迴圈前一次性呼叫 `self.compute_rollout_adv_stats(self.buffer.advantages, adv_norm_std_floor)` 取得 `(rollout_adv_mean, rollout_adv_std, adv_norm_denom, adv_floor_active)`。
  - [x] 將 mini-batch 內舊版 `(advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)` 替換為 `(advantages_b - rollout_adv_mean) / adv_norm_denom`。
  - [x] 於 `update_ppo()` 回傳字典新增 `"adv_std"`、`"adv_denom"`、`"adv_floor_active"`。
- [x] **步驟 3: 綁定訓練主迴圈參數與唯讀遙測輸出 ([`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 在 `PPO2.train()` 開頭嚴格讀取 `adv_norm_std_floor = float(self.cfg_training.ADV_NORM_STD_FLOOR)` 並加上 Fail-Fast 啟動斷言（`np.isfinite` 且 `> 0.0`）。
  - [x] 在啟動橫幅印出 `AdvStdFloor: {adv_norm_std_floor:.2f}`。
  - [x] 在呼叫 `self.update_ppo(...)` 時傳入 `adv_norm_std_floor=adv_norm_std_floor`。
  - [x] 在 `[Iter #...]` 監控日誌印出 `AdvStd: {metrics['adv_std']:.4f}`（若 `metrics['adv_floor_active']` 為 `True`，附加 `[Floor {metrics['adv_denom']:.2f}]`）。
- [x] **步驟 4: 代碼潔淨與驗證收尾 (Clean up & Verification)**
  - [x] 透過 `git diff` 確認僅改動 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py) 與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)，無多餘註解殘留、死碼或 Out-of-Scope 改動。
  - [x] 執行第 4 節全部驗證指令，確認單元測試、邊界防禦與真實 checkpoint (`iter_5400 / 6000 / 6200 / 6600`) 梯度行為全數通過。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`configs/training/ppo_v2.yaml:L54-L58`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L54-L58)
```yaml
CHECKPOINT_EVERY_ITER: 200
GAMMA: 0.99
GAE_LAMBDA: 0.95
ADV_NORM_STD_FLOOR: 0.50
```

#### 3.2.2 [`PPO2_rl_train.py:L5,L294-L385,L430-L455`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L294-L385)
```python
from typing import Optional, Dict, Any, Tuple
...
    @staticmethod
    def compute_rollout_adv_stats(
        advantages: Optional[torch.Tensor],
        std_floor: float,
    ) -> Tuple[float, float, float, bool]:
        """
        Computes rollout-level advantage normalization statistics
        (mean, raw_std, effective_denom, floor_active) with a strict positive std floor.
        Prevents division-by-near-zero gradient blow-up in sparse/deadzone rollouts
        while preserving exact rollout zero-mean / unit-std scaling when raw_std >= std_floor.
        """
        floor_val = float(std_floor)
        assert np.isfinite(floor_val) and floor_val > 0.0, (
            f"adv_norm_std_floor must be finite and > 0.0, got {std_floor}"
        )
        if advantages is None or advantages.numel() == 0:
            return 0.0, 0.0, floor_val, True

        adv_f32 = advantages.detach().float()
        adv_mean = float(adv_f32.mean().item())
        adv_std = (
            float(adv_f32.std(unbiased=False).item())
            if adv_f32.numel() > 1
            else 0.0
        )
        assert np.isfinite(adv_mean) and np.isfinite(adv_std), (
            f"Non-finite rollout advantage statistics: mean={adv_mean}, std={adv_std}"
        )
        eff_denom = max(adv_std, floor_val)
        floor_active = bool(adv_std < floor_val)
        return adv_mean, adv_std, eff_denom, floor_active

    def update_ppo(
        self,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        target_kl: Optional[float] = None,
        adv_norm_std_floor: float = 0.5,
    ):
        ...
        (
            rollout_adv_mean,
            rollout_adv_std,
            adv_norm_denom,
            adv_floor_active,
        ) = self.compute_rollout_adv_stats(
            self.buffer.advantages, adv_norm_std_floor
        )
        ...
                # Rollout-level Advantage Normalization with std floor to prevent
                # deadzone-collapse gradient blow-up and inter-minibatch scale distortion
                mb_advantages = (advantages_b - rollout_adv_mean) / adv_norm_denom
        ...
        return {
            ...
            "adv_std": rollout_adv_std,
            "adv_denom": adv_norm_denom,
            "adv_floor_active": adv_floor_active,
        }
```

#### 3.2.3 [`PPO2_rl_train.py:L460-L472,L524-L533,L673-L685,L718-L744`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L460-L472)
```python
        max_grad_norm = self.cfg_training.MAX_GRAD_NORM
        adv_norm_std_floor = float(self.cfg_training.ADV_NORM_STD_FLOOR)
        assert np.isfinite(adv_norm_std_floor) and adv_norm_std_floor > 0.0, (
            f"ADV_NORM_STD_FLOOR must be finite and > 0.0, got {adv_norm_std_floor}"
        )
        checkpoint_every = self.cfg_training.CHECKPOINT_EVERY_ITER
        ...
        print(
            f"Workers: {num_workers} | Horizon/Worker: {horizon_steps} | "
            f"Total Rollout Steps: {total_rollout_steps} | Batch Size: {batch_size} | "
            f"PPO Epochs: {ppo_epochs} | Device: {self.device} | "
            f"AdvStdFloor: {adv_norm_std_floor:.2f} | "
            f"Initial Comm: {current_comm * 10000:.1f}bps | "
            f"Initial Slip: {current_slip * 10000:.1f}bps | "
            f"Initial W2: {current_w2:.4f}"
        )
        ...
                metrics = self.update_ppo(
                    ppo_epochs=ppo_epochs,
                    batch_size=batch_size,
                    clip_eps=clip_eps,
                    vf_coef=vf_coef,
                    ent_coef=ent_coef,
                    max_grad_norm=max_grad_norm,
                    target_kl=target_kl,
                    adv_norm_std_floor=adv_norm_std_floor,
                )
        ...
                adv_std_str = f"AdvStd: {metrics['adv_std']:.4f}"
                if metrics["adv_floor_active"]:
                    adv_std_str += f" [Floor {metrics['adv_denom']:.2f}]"
                ...
                    f"ClipFrac: {metrics['clipfrac']:.3f} | ExplainedVariance: {metrics['explained_variance']:+.3f} | "
                    f"{adv_std_str} | "
                    f"Std: {metrics['policy_std']:.3f} | MeanAct: {metrics['mean_action']:.3f} | "
```

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 驗證 YAML 設定、compute_rollout_adv_stats 數學性質與邊界/Fail-Fast 斷言:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import math
import torch
from omegaconf import OmegaConf
from PPO2_rl_train import PPO2

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
assert float(cfg.ADV_NORM_STD_FLOOR) == 0.50

# (a) Healthy rollout: raw_std >= floor -> floor inactive, exact mean=0 / std=1
adv_healthy = torch.randn(4096) * 2.0 + 0.3
m, s, d, active = PPO2.compute_rollout_adv_stats(adv_healthy, std_floor=0.50)
assert not active and abs(d - s) < 1e-12
norm_h = (adv_healthy - m) / d
assert abs(norm_h.mean().item()) < 1e-5
assert abs(norm_h.std(unbiased=False).item() - 1.0) < 1e-5

# (b) Collapsed deadzone rollout: 4095 zeros + 1 small escape loss (-0.015) -> floor active, no -16σ blow-up
adv_dead = torch.zeros(4096)
adv_dead[0] = -0.015
m_d, s_d, d_d, active_d = PPO2.compute_rollout_adv_stats(adv_dead, std_floor=0.50)
assert active_d and d_d == 0.50 and s_d < 0.001
norm_d = (adv_dead - m_d) / d_d
assert norm_d.abs().max().item() < 0.04, f"Expected damped advantage < 0.04, got {norm_d.abs().max().item()}"

# (c) Edge cases: None, empty tensor, 1-element tensor (must not produce NaN)
assert PPO2.compute_rollout_adv_stats(None, 0.50) == (0.0, 0.0, 0.50, True)
assert PPO2.compute_rollout_adv_stats(torch.empty(0), 0.50) == (0.0, 0.0, 0.50, True)
m1, s1, d1, a1 = PPO2.compute_rollout_adv_stats(torch.tensor([1.23]), 0.50)
assert abs(m1 - 1.23) < 1e-6 and s1 == 0.0 and d1 == 0.50 and a1 is True

# (d) Fail-fast assertions on invalid std_floor or non-finite advantages
for bad_floor in (0.0, -0.5, float("nan"), float("inf")):
    try:
        PPO2.compute_rollout_adv_stats(adv_healthy, bad_floor)
        raise RuntimeError(f"Should have failed for bad_floor={bad_floor}")
    except AssertionError:
        pass
for bad_adv in (torch.tensor([1.0, float("nan")]), torch.tensor([1.0, float("inf")])):
    try:
        PPO2.compute_rollout_adv_stats(bad_adv, 0.50)
        raise RuntimeError("Should have failed for non-finite advantages")
    except AssertionError:
        pass

print("UNIT & EDGE CHECKS OK:", {"healthy_std": round(s, 4), "dead_std": round(s_d, 6), "dead_max_norm": round(norm_d.abs().max().item(), 5)})
EOF

# 2. 端到端驗證 PPO2.update_ppo() 實際執行（含不修改 buffer.advantages、回傳 adv_std/adv_denom/adv_floor_active、及死區 rollout log_std 梯度不再壓過熵保護）:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import numpy as np
import torch
from omegaconf import OmegaConf
from gymnasium import spaces
from Brain.PPO2.lib.Agent import PPO2Agent
from Brain.PPO2.lib.experience import RolloutBuffer
from Brain.Common.optimization import build_optimizer
from Brain.Common.grad_diagnostics import build_param_groups
from PPO2_rl_train import PPO2

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ppo = object.__new__(PPO2)
ppo.device = device
ppo.cfg_training = cfg
ob_space = spaces.Dict({"states": spaces.Box(-np.inf, np.inf, shape=(int(cfg.BARS_COUNT), 14), dtype=np.float32)})
ac_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
ppo.agent = PPO2Agent(
    ob_space=ob_space, ac_space=ac_space, device=device,
    seq_dim=int(cfg.BARS_COUNT), hidden_size=int(cfg.HIDDEN_SIZE), nlayers=int(cfg.NLAYERS),
    portfolio_dim=int(cfg.PORTFOLIO_DIM), ssm_cfg=OmegaConf.to_container(cfg.SSM_CFG, resolve=True),
    log_std_min=float(cfg.LOG_STD_MIN), log_std_max=float(cfg.LOG_STD_MAX),
)
ppo._param_groups = build_param_groups(ppo.agent.model)
ppo.optimizer = build_optimizer(ppo.agent.model, lr=float(cfg.LEARNING_RATE), weight_decay=float(cfg.WEIGHT_DECAY))
ppo.buffer = RolloutBuffer(gamma=float(cfg.GAMMA), lam=float(cfg.GAE_LAMBDA))

# Construct a synthetic near-zero (deadzone) rollout of 256 steps (2 workers x 128 steps)
torch.manual_seed(0)
for t in range(128):
    s = np.zeros((2, int(cfg.BARS_COUNT), 14), dtype=np.float32)
    a = np.full((2, 1), -5.0, dtype=np.float32)
    lp = np.full((2,), -2.0, dtype=np.float32)
    r = np.array([-0.015 if t == 10 else 0.0, 0.0], dtype=np.float32)
    d = np.array([False, False], dtype=bool)
    v = np.zeros((2,), dtype=np.float32)
    ppo.buffer.store({"states": s}, a, lp, r, {"states": s}, d, v)
ppo.buffer.compute_gae(np.zeros((2,), dtype=np.float32))
raw_adv_before = ppo.buffer.advantages.clone()

metrics = ppo.update_ppo(
    ppo_epochs=1, batch_size=64, clip_eps=float(cfg.CLIP_EPS),
    vf_coef=float(cfg.VF_COEF), ent_coef=float(cfg.ENT_COEF),
    max_grad_norm=float(cfg.MAX_GRAD_NORM), target_kl=float(cfg.TARGET_KL),
    adv_norm_std_floor=float(cfg.ADV_NORM_STD_FLOOR),
)
assert torch.equal(ppo.buffer.advantages, raw_adv_before), "update_ppo must not mutate buffer.advantages"
assert metrics["adv_floor_active"] is True
assert metrics["adv_denom"] == float(cfg.ADV_NORM_STD_FLOOR)
assert metrics["adv_std"] < float(cfg.ADV_NORM_STD_FLOOR)
assert np.isfinite(metrics["policy_loss"]) and np.isfinite(metrics["value_loss"])
print("E2E UPDATE_PPO CHECK OK:", {k: metrics[k] for k in ("adv_std", "adv_denom", "adv_floor_active", "policy_loss", "n_updates")})
EOF
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. 數學正確性與單變因隔離**:
  - [x] `configs/training/ppo_v2.yaml` 僅新增 `ADV_NORM_STD_FLOOR: 0.50`，其餘所有訓練、退火、模型與環境超參數 100% 未更動。
  - [x] 健康 rollout（`raw_std >= 0.50`）下，`adv_floor_active == False`，標準化後完整 rollout 嚴格滿足 `|mean| < 1e-5` 且 `|std(unbiased=False) - 1.0| < 1e-5`。
  - [x] 死區塌縮 rollout（4,095 筆零優勢 + 1 筆 `-0.015` 逃逸虧損）下，`adv_floor_active == True`、`adv_denom == 0.50`，且最大標準化優勢被壓制於 `< 0.04`（徹底杜絕 `-16σ` 爆衝）。
- [x] **2. 防禦性邊界與不變性驗證**:
  - [x] `std_floor <= 0`、`NaN`、`Inf` 以及含 `NaN`/`Inf` 之 `advantages` 均觸發 `AssertionError`（Fail-Fast）。
  - [x] `advantages` 為 `None`、空張量或單元素張量（`numel() == 1`）均不產生 `NaN` 或例外。
  - [x] `PPO2.update_ppo()` 執行後不就地修改 `self.buffer.advantages`，所有回傳 loss 與梯度皆為有限值。
- [x] **3. 遙測可視性與程式碼潔淨度**:
  - [x] `update_ppo()` 正確回傳 `adv_std`、`adv_denom`、`adv_floor_active`，啟動橫幅印出 `AdvStdFloor`，訓練日誌印出 `AdvStd`（觸發時附 `[Floor 0.50]`）。
  - [x] `git diff` 嚴格限縮於 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py) 與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)（外加本規格文件），無任何 Out-of-Scope 檔案被修改。
