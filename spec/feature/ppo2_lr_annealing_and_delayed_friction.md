# 規格文件 (Specification): PPO2 全域學習率餘弦退火與延遲零摩擦課程排程 (`LR Annealing` & `Delayed 2000→14000 Friction`)

- **類別 (Category)**: `feature`
- **規格路徑 (Spec Path)**: [`spec/feature/ppo2_lr_annealing_and_delayed_friction.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_lr_annealing_and_delayed_friction.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
在套用 [`spec/bugfix/ppo2_rollout_adv_norm_std_floor.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/bugfix/ppo2_rollout_adv_norm_std_floor.md)（Rollout-Level 優勢標準化與 `ADV_NORM_STD_FLOOR: 0.50`）後，對新一輪訓練產出的 [`Brain/PPO2/Meta/checkpoint_iter_1800.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_1800.pt) ～ [`checkpoint_iter_4200.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_4200.pt) 進行深度逐層診斷與梯度消融後，定位出兩個尚未解決的上游根因，導致策略在 `ADV_NORM_STD_FLOOR` 尚未觸發前（`Iter 3600–3800`）便提前崩潰並鎖死於全空手常數輸出（`mu = -5.89`、`a2_cos = 0.999`）：

1. **全域學習率恆定過高（`LEARNING_RATE: 0.0002` 無退火），導致 Mamba2 Backbone 單步 `KL` 爆炸與 59%～91% 更新被腰斬**：
   - 歷史設定 `LEARNING_RATE: 0.0002` 是於舊版小型模型（`HIDDEN_SIZE: 96, NLAYERS: 2`，55.8 萬參數）時期校準；後續模型擴容 **8.9 倍**至 `HIDDEN_SIZE: 256, NLAYERS: 4`（496.5 萬參數，其中 Mamba2 Backbone 佔 `85.0%`）後從未下調或加入衰減。
   - 依各 checkpoint 的 Adam 累計步數反推：從訓練一開始（`Iter 0 → 1800`）即有 **58.7%** 的 PPO mini-batch 更新被 `TARGET_KL: 0.015` 強制中止；進入 `Iter 3200 → 3800` 後更高達 **85.9% ～ 91.3%** 被中止（平均每輪僅執行 `2.8 ~ 4.5 / 32` 步）。
   - 反事實學習率掃描實證：將學習率降至 `5e-5` 後，`Iter 1800` 立即由 `3/32` 恢復為完整 **`32/32`** 步（`maxKL` 由 `0.0587` 降至 `0.0162`），`Iter 2600` 有效更新提升 **7×**（`2/32 → 14/32`），`Iter 3600` 第 1 步 `KL` 更從 `0.26458` 暴降 **508×** 至 `0.00052`；降至 `2e-5` 時 `Batch1_KL` 降 **3,780×** 至 `0.00007`。
2. **手續費與滑價退火過短（`1 → 3000` iter）且無零摩擦純 alpha 學習期**：
   - 在現行 `1 → 3000` iter 短退火下，模型早在 `Iter 1800–2600` 尚未在 OOS 學出穩定正向擇時 alpha 前，就已迎面撞上單邊 `7.2 ~ 10.0 bps`（來回 `14.4 ~ 20.0 bps`）的高摩擦牆；搭配 `Std ≈ 0.90` 的高探索噪聲摩擦稅（中間倉位每 512 根 K 棒達 `2.9% ~ 11.2%`）與訓練集加權買進持有負對數漂移（`-1.32%`），策略被迫退縮成 `-6.1 ↔ +3.1` 斷崖，最終於滿摩擦後迅速跌入全空手死區。

為同時解決**優化步長過大（KL 爆炸與後期微調不穩）**與**前期無足夠零摩擦期學習強效 alpha** 兩大核心瓶頸，本次 Feature 規格以最小改動複用既有純無狀態 [`ScalarAnnealer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L4-L71)，同步引入：
1. **全域學習率餘弦退火（Global LR Cosine Annealing）**：初始降至 **`5e-5`**，前 `2000` iter 維持 `5e-5` 專注學習表徵與方向性 alpha，自 `Iter 2000` 起平滑餘弦退火至 `Iter 14000` 穩定落於 **`1e-5`** 微調區間；
2. **延遲零摩擦暖身與長區間手續費／滑價退火（Delayed Zero-Friction Curriculum）**：前 `2000` iter 手續費與滑價皆維持 **`0.0 bps`**，讓模型在無摩擦干擾下充分建立擇時 alpha，再於 **`Iter 2000 → 14000`**（共 12,000 iter）以 `cosine` 曲線平滑遞增至滿摩擦各 `5.0 bps`（單邊合計 `10.0 bps`、來回 `20.0 bps`）。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **全域學習率策略** | [`configs/training/ppo_v2.yaml:L42`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L42) 恆定 `LEARNING_RATE: 0.0002`，[`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L286-L292) 全程不調整 `optimizer.param_groups` 之 `lr`，造成 59%～91% PPO 更新因 KL 爆炸遭腰斬，且後期無法微調收斂。 | 複用 [`ScalarAnnealer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L4-L71) 於 [`PPO2._prepare_annealers()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L156) 新增第四組獨立退火器 `self.lr_annealer`；設定 `LEARNING_RATE: 0.00005`、`ENABLE_LR_ANNEALING: true`、`LR_START: 0.00005`、`LR_TARGET: 0.00001`、`LR_ANNEAL_START_ITER: 2000`、`LR_ANNEAL_END_ITER: 14000`、`LR_SCHEDULE: "cosine"`。前 2000 輪穩定 `5.00e-05`，2000→14000 平滑衰減，14000 後鎖定 `1.00e-05` 進行後期微調。 |
| **手續費／滑價課程排程** | [`configs/training/ppo_v2.yaml:L13-L28`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L28) 自 `Iter 1` 即施加 `1 bps + 1 bps = 2 bps` 單邊摩擦，且於 `Iter 3000` 迅速升至滿摩擦 `10 bps`。 | 改為延遲零摩擦暖身＋長區間餘弦退火：`COMMISSION_START: 0.0`、`SLIPPAGE_START: 0.0`、`*_ANNEAL_START_ITER: 2000`、`*_ANNEAL_END_ITER: 14000`、`*_TARGET: 0.0005`、`*_SCHEDULE: "cosine"`。前 2000 輪完全 `0.0 bps` 專注學 alpha，`Iter 8000` 達一半摩擦（單邊 `5.0 bps`），`Iter 14000` 達滿摩擦（單邊 `10.0 bps`）。 |
| **防禦性驗證與介面一致性** | `_prepare_optimizer()` 直接讀取 `LEARNING_RATE`，未驗證 `lr > 0`；亦無統一更新 `param_groups["lr"]` 之防禦輔助方法。 | `_prepare_annealers()` 對啟用中之 `LR_START` / `LR_TARGET` 嚴格斷言有限且 `> 0.0`（杜絕衰減至 `0.0` 凍結訓練）；新增 `PPO2._set_optimizer_lr(lr)` 斷言 `np.isfinite(val) and val > 0.0` 後同步更新全部 `param_groups`；停用 `ENABLE_LR_ANNEALING: false` 時自動退回靜態 `LEARNING_RATE`（同樣驗證 `> 0.0`）。 |
| **訓練監控日誌可視性** | 啟動橫幅與 `[Iter #...]` 僅印出 `Comm`、`Slip`、`W2`，未顯示當前有效學習率 `LR`。 | 啟動橫幅新增 `Initial LR: {current_lr:.2e}`，每輪 `[Iter #...]` 監控日誌新增 `LR: {current_lr:.2e}`，與 `Comm` / `Slip` / `W2` 並列呈現。 |

#### 預期排程里程碑對照表（已以 [`ScalarAnnealer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L43-L60) 精確驗算）
| Iteration | 全域 `LR` | 單邊手續費 (`Comm`) | 單邊滑價 (`Slip`) | 單邊總摩擦 | 來回總摩擦 (RT) | 訓練階段定位 |
| ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`0 ~ 2000`** | **`5.00e-05`** | `0.00 bps` | `0.00 bps` | **`0.00 bps`** | **`0.00 bps`** | 零摩擦純 alpha 發現與 Mamba2 表徵建立期 |
| **`4000`** | `4.73e-05` | `0.33 bps` | `0.33 bps` | `0.67 bps` | `1.34 bps` | 極輕摩擦導入，開始淘汰純雜訊高頻交易 |
| **`6000`** | `4.00e-05` | `1.25 bps` | `1.25 bps` | `2.50 bps` | `5.00 bps` | 低摩擦剪枝，強化波段持倉續航 |
| **`8000`** | **`3.00e-05`** | `2.50 bps` | `2.50 bps` | **`5.00 bps`** | **`10.00 bps`** | 退火精確中點（50% 進度） |
| **`10000`** | `2.00e-05` | `3.75 bps` | `3.75 bps` | `7.50 bps` | `15.00 bps` | 中高摩擦適應＋步長收斂 |
| **`12000`** | `1.27e-05` | `4.67 bps` | `4.67 bps` | `9.33 bps` | `18.66 bps` | 逼近實盤摩擦＋精細調優 |
| **`14000+`** | **`1.00e-05`** | `5.00 bps` | `5.00 bps` | **`10.00 bps`** | **`20.00 bps`** | 滿實盤摩擦＋長期 `1e-5` 穩定微調區間 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
1. **既有模組化退火器天然相容遞減與零起始排程**：
   - [`Brain/PPO2/lib/annealing.py:L43-L60`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L43-L60) 的 `ScalarAnnealer.compute(iteration)` 採 `start_value + (target_value - start_value) * prog`，已完整支援 `start_value > target_value`（學習率遞減）、`start_value == 0.0`（零摩擦暖身）及 `start_iter > 1`（延遲至 `Iter 2000` 啟動），**完全無須更動 `annealing.py`**。
2. **環境端零摩擦相容性確認**：
   - [`Brain/PPO2/lib/environment.py:L66-L84`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L84)（`State_time_step.set_commission` / `set_slippage`）與 [`L588-L617`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L588-L617)（`SubprocVecEnv._broadcast_scalar`）均驗證 `val >= 0.0`，`0.0` 為完全合法輸入；在 [`State_time_step.step:L212-L220`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L212-L220) 中 `friction_rate == 0.0` 時嚴格滿足 `m_net == m_gross`、`effective_cost == 0.0`。
3. **訓練入口整合位置**：
   - [`PPO2._prepare_annealers()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L156)：目前建構 3 組退火器，可對稱補上 `self.lr_annealer`。
   - [`PPO2._prepare_optimizer()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L286-L292)：目前直接取 `self.cfg_training.LEARNING_RATE` 建立 AdamW（內含 `decay_params` 與 `no_decay_params` 兩個 `param_groups`）。調整為若啟用 `self.lr_annealer` 則以 `self.lr_annealer.compute(0)` 作為初始 LR，否則回退靜態 `LEARNING_RATE`，確保初始化瞬間與 `train()` 第 0 輪完全一致。
   - [`PPO2.train()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L546-L606) 與 [`L768-L798`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L768-L798)：比照 `comm` / `slip` / `w2` 獨立追蹤 `current_lr` / `last_lr`，僅於 `current_lr != last_lr` 時呼叫 `_set_optimizer_lr(current_lr)` 並輸出遙測。
4. **評估／回測端靜態摩擦隔離確認**：
   - [`configs/training/ppo_v2.yaml:L10-L11`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L10-L11) 的靜態基準鍵 `MODEL_DEFAULT_COMMISSION_PERC_TRAING: 0.0005` 與 `DEFAULT_SLIPPAGE: 0.0005` 專供 [`PPO2Engine`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py#L85-L86) 與 [`PPO2Evaluator`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py) 做滿摩擦正式回測，本次**維持不變**，確保回測與排行榜評分口徑 100% 維持實盤單邊 10 bps 標準。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`configs/training/ppo_v2.yaml:L13-L28,L41-L58`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L58) | **In-Scope** | ① 將 Commission 與 Slippage 退火更新為延遲零摩擦長排程（`START_ITER: 2000`、`END_ITER: 14000`、`START: 0.0`、`TARGET: 0.0005`、`SCHEDULE: "cosine"`）；<br>② 將靜態 `LEARNING_RATE` 由 `0.0002` 下調至 `0.00005`；<br>③ 新增對稱的 Learning Rate Annealing 區塊：`ENABLE_LR_ANNEALING: true`、`LR_ANNEAL_START_ITER: 2000`、`LR_ANNEAL_END_ITER: 14000`、`LR_START: 0.00005`、`LR_TARGET: 0.00001`、`LR_SCHEDULE: "cosine"`；<br>④ 其餘所有 PPO、模型、環境與評估超參數維持原封不動。 |
| **項目 2** | [`PPO2_rl_train.py:L120-L157,L286-L294,L546-L606,L768-L798`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L157) | **In-Scope** | ① 於 `_prepare_annealers()` 新增 `self.lr_annealer` 建構與 `LR_START > 0`、`LR_TARGET > 0` Fail-Fast 斷言；<br>② 新增輔助方法 `_set_optimizer_lr(self, lr: float)`（含有限且 `> 0.0` 斷言，同步更新全部 `optimizer.param_groups`）；<br>③ 更新 `_prepare_optimizer()` 驗證初始 `lr > 0.0` 並於啟用 LR 退火時使用 `self.lr_annealer.compute(0)`；<br>④ 於 `train()` 初始化與主迴圈內對稱維護 `current_lr` / `last_lr`，變動時呼叫 `_set_optimizer_lr(current_lr)`；<br>⑤ 於啟動橫幅與 `[Iter #...]` 日誌加入 `Initial LR` 與 `LR` 遙測欄位。 |
| **項目 3** | [`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py)、[`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)、[`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`Brain/Common/optimization.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py)、[`Brain/Common/*`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common)、`Brain/DQN/*` | **Out-of-Scope** | **明確保留 100% 不更動**：`ScalarAnnealer`、`State_time_step`、`build_optimizer`、模型架構、優勢標準化與正式評估管線皆原生相容，零回歸風險。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **極簡雙檔案改動**：僅修改 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 與 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py) 共 2 支檔案。
  - **全系統無狀態排程統一**：LR、Commission、Slippage、Downside 四組退火皆統一由無狀態 `ScalarAnnealer` 驅動，YAML 鍵命名與程式結構完全對稱。
  - **100% Checkpoint 與回測相容**：不更動模型參數量、觀測空間、動作空間、優化器群組結構與正式評估滿摩擦口徑（`MODEL_DEFAULT_COMMISSION_PERC_TRAING: 0.0005` / `DEFAULT_SLIPPAGE: 0.0005`）。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不導入** Backbone / Head 分組差異學習率（本次採統一全域 LR 退火）。
  - **不更動** `ADV_NORM_STD_FLOOR: 0.50`、`ENT_COEF: 0.0002`、`INIT_LOG_STD: 0.0`、`LOG_STD_MIN/MAX`、`TARGET_KL: 0.015`、`CLIP_EPS: 0.2`、`MAX_GRAD_NORM: 0.5`、`WEIGHT_DECAY: 0`、`W2_DOWNSIDE_RATIO: 0.0`、`DEADZONE_THRESHOLD: 0.03`、`REBALANCE_THRESHOLD: 0.05` 或任何網路層結構。
  - **不改動** `ScalarAnnealer` 本身（保持既有非負語意通用性，LR 嚴格大於 0 之業務約束由 `PPO2` 端斷言把關）。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 更新退火與學習率設定檔 ([`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml))**
  - [x] 將 Commission Annealing 更新為 `COMMISSION_ANNEAL_START_ITER: 2000`、`COMMISSION_ANNEAL_END_ITER: 14000`、`COMMISSION_START: 0.0`（保留 `ENABLE_COMMISSION_ANNEALING: true`、`COMMISSION_TARGET: 0.0005`、`COMMISSION_SCHEDULE: "cosine"`）。
  - [x] 將 Slippage Annealing 更新為 `SLIPPAGE_ANNEAL_START_ITER: 2000`、`SLIPPAGE_ANNEAL_END_ITER: 14000`、`SLIPPAGE_START: 0.0`（保留 `ENABLE_SLIPPAGE_ANNEALING: true`、`SLIPPAGE_TARGET: 0.0005`、`SLIPPAGE_SCHEDULE: "cosine"`）。
  - [x] 新增 Learning Rate Annealing 區塊（緊接 Downside Annealing 區塊之後）：`ENABLE_LR_ANNEALING: true`、`LR_ANNEAL_START_ITER: 2000`、`LR_ANNEAL_END_ITER: 14000`、`LR_START: 0.00005`、`LR_TARGET: 0.00001`、`LR_SCHEDULE: "cosine"`。
  - [x] 將 `# PPO Hyperparameters` 中的靜態基準鍵 `LEARNING_RATE` 由 `0.0002` 調整為 `0.00005`（確保關閉 LR 退火時亦對齊安全低學習率）。
  - [x] 確認靜態回測基準 `MODEL_DEFAULT_COMMISSION_PERC_TRAING: 0.0005`、`DEFAULT_SLIPPAGE: 0.0005` 及所有其餘超參數一字不動。
- [x] **步驟 2: 在 `PPO2` 接入無狀態全域學習率退火器與安全更新方法 ([`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 在 [`PPO2._prepare_annealers()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L156) 依 `ENABLE_LR_ANNEALING` 建立 `self.lr_annealer: Optional[ScalarAnnealer]`，並加上 `LR_START` / `LR_TARGET` 必須有限且 `> 0.0` 之 Fail-Fast 斷言。
  - [x] 在 [`PPO2._prepare_optimizer()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L286-L292) 計算初始學習率（啟用退火時為 `self.lr_annealer.compute(0)`，否則為 `float(self.cfg_training.LEARNING_RATE)`）並斷言有限且 `> 0.0`，傳入 `build_optimizer()`。
  - [x] 新增 [`PPO2._set_optimizer_lr(self, lr: float)`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L286-L294) 輔助方法，驗證 `lr` 有限且 `> 0.0` 後同步寫入所有 `self.optimizer.param_groups`。
  - [x] 在 [`PPO2.train()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L546-L606) 初始化與 `while True:` 迴圈開頭對稱計算 `current_lr`、比對 `last_lr` 並於變動時呼叫 `self._set_optimizer_lr(current_lr)`。
  - [x] 在啟動橫幅加入 `Initial LR: {current_lr:.2e}`，並在 `[Iter #...]` 監控日誌加入 `LR: {current_lr:.2e}`。
- [x] **步驟 3: 代碼潔淨與驗收測試 (Clean up & Verification)**
  - [x] 透過 `git diff` 確認僅改動 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 與 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py)，無死碼、多餘註解或 Out-of-Scope 改動。
  - [x] 執行第 4 節全部驗證指令（含退火曲線精確點、Fail-Fast 防禦、optimizer `param_groups` 動態同步、零摩擦 `State_time_step` 成本為 0、`PPO2Engine` 滿摩擦回測無回歸）。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`configs/training/ppo_v2.yaml:L13-L50`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L50)
```yaml
# Commission Annealing / Curriculum Learning Configuration
ENABLE_COMMISSION_ANNEALING: true
COMMISSION_ANNEAL_START_ITER: 2000
COMMISSION_ANNEAL_END_ITER: 14000
COMMISSION_START: 0.0
COMMISSION_TARGET: 0.0005
COMMISSION_SCHEDULE: "cosine"

# Slippage Annealing / Curriculum Learning Configuration
ENABLE_SLIPPAGE_ANNEALING: true
SLIPPAGE_ANNEAL_START_ITER: 2000
SLIPPAGE_ANNEAL_END_ITER: 14000
SLIPPAGE_START: 0.0
SLIPPAGE_TARGET: 0.0005
SLIPPAGE_SCHEDULE: "cosine"

# Downside Risk Penalty Annealing / Curriculum Learning Configuration
ENABLE_DOWNSIDE_ANNEALING: false
DOWNSIDE_ANNEAL_START_ITER: 2000
DOWNSIDE_ANNEAL_END_ITER: 14000
W2_DOWNSIDE_START: 0.0
W2_DOWNSIDE_TARGET: 0.0
DOWNSIDE_SCHEDULE: "cosine"

# Learning Rate Annealing / Late-Stage Fine-Tuning Configuration
ENABLE_LR_ANNEALING: true
LR_ANNEAL_START_ITER: 2000
LR_ANNEAL_END_ITER: 14000
LR_START: 0.00005
LR_TARGET: 0.00001
LR_SCHEDULE: "cosine"

NUM_WORKERS: 8
HORIZON_STEPS: 512
EPISODE_STEPS: 512

# PPO Hyperparameters
LEARNING_RATE: 0.00005
```

#### 3.2.2 [`PPO2_rl_train.py:L120-L175,L286-L315,L546-L615,L768-L805`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L157)
```python
    def _prepare_annealers(self):
        ...  # commission_annealer, slippage_annealer, downside_annealer unchanged
        if getattr(self.cfg_training, "ENABLE_LR_ANNEALING", False):
            lr_start = float(self.cfg_training.LR_START)
            lr_target = float(self.cfg_training.LR_TARGET)
            assert np.isfinite(lr_start) and lr_start > 0.0, (
                f"[lr] LR_START must be finite and > 0.0, got {self.cfg_training.LR_START}"
            )
            assert np.isfinite(lr_target) and lr_target > 0.0, (
                f"[lr] LR_TARGET must be finite and > 0.0, got {self.cfg_training.LR_TARGET}"
            )
            self.lr_annealer: Optional[ScalarAnnealer] = ScalarAnnealer(
                start_value=lr_start,
                target_value=lr_target,
                start_iter=int(self.cfg_training.LR_ANNEAL_START_ITER),
                end_iter=int(self.cfg_training.LR_ANNEAL_END_ITER),
                schedule=str(self.cfg_training.LR_SCHEDULE),
                name="lr",
            )
        else:
            self.lr_annealer = None

    def _prepare_optimizer(self):
        lr = (
            self.lr_annealer.compute(0)
            if self.lr_annealer is not None
            else float(self.cfg_training.LEARNING_RATE)
        )
        assert np.isfinite(lr) and lr > 0.0, (
            f"Initial learning rate must be finite and > 0.0, got {lr}"
        )
        weight_decay = self.cfg_training.WEIGHT_DECAY
        self.optimizer = build_optimizer(
            self.agent.model, lr=lr, weight_decay=weight_decay
        )
        print(f"--Optimizer--: AdamW created (lr={lr:.2e}, weight_decay={weight_decay})")

    def _set_optimizer_lr(self, lr: float):
        """
        Synchronously updates the global learning rate across all optimizer param groups.
        """
        val = float(lr)
        assert np.isfinite(val) and val > 0.0, (
            f"optimizer lr must be finite and > 0.0, got {lr}"
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = val
```
在 `PPO2.train()` 初始化與主迴圈內：
```python
        current_lr = (
            self.lr_annealer.compute(iteration)
            if self.lr_annealer is not None
            else float(self.cfg_training.LEARNING_RATE)
        )
        self._set_optimizer_lr(current_lr)
        last_lr = current_lr
        ...
        # 啟動橫幅
        f"AdvStdFloor: {adv_norm_std_floor:.2f} | "
        f"Initial LR: {current_lr:.2e} | "
        f"Initial Comm: {current_comm * 10000:.1f}bps | "
        f"Initial Slip: {current_slip * 10000:.1f}bps | "
        f"Initial W2: {current_w2:.4f}"
        ...
        while True:
            if self.lr_annealer is not None:
                current_lr = self.lr_annealer.compute(iteration)
                if current_lr != last_lr:
                    self._set_optimizer_lr(current_lr)
                    last_lr = current_lr
            ...
        # [Iter #...] 監控日誌
        lr_str = f"LR: {current_lr:.2e}"
        ...
        f"{upd_str} | {lr_str} | {comm_str} | {slip_str} | {w2_str} | "
```

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 驗證 YAML 設定、PPO2._prepare_annealers()、四組退火器精確里程碑、optimizer param_groups 同步與 Fail-Fast 防禦:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import math
import torch
from omegaconf import OmegaConf
from gymnasium import spaces
import numpy as np
from Brain.PPO2.lib.Agent import PPO2Agent
from PPO2_rl_train import PPO2

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
assert float(cfg.LEARNING_RATE) == 5e-5
assert cfg.ENABLE_LR_ANNEALING is True
assert int(cfg.LR_ANNEAL_START_ITER) == 2000 and int(cfg.LR_ANNEAL_END_ITER) == 14000
assert float(cfg.LR_START) == 5e-5 and float(cfg.LR_TARGET) == 1e-5
assert int(cfg.COMMISSION_ANNEAL_START_ITER) == 2000 and int(cfg.COMMISSION_ANNEAL_END_ITER) == 14000
assert float(cfg.COMMISSION_START) == 0.0 and float(cfg.COMMISSION_TARGET) == 0.0005
assert int(cfg.SLIPPAGE_ANNEAL_START_ITER) == 2000 and int(cfg.SLIPPAGE_ANNEAL_END_ITER) == 14000
assert float(cfg.SLIPPAGE_START) == 0.0 and float(cfg.SLIPPAGE_TARGET) == 0.0005
assert float(cfg.MODEL_DEFAULT_COMMISSION_PERC_TRAING) == 0.0005
assert float(cfg.DEFAULT_SLIPPAGE) == 0.0005

# Instantiate lightweight PPO2 to test _prepare_annealers, _prepare_optimizer, _set_optimizer_lr
ppo = object.__new__(PPO2)
ppo.cfg_training = cfg
ppo.device = torch.device("cpu")
ppo._prepare_annealers()
assert ppo.lr_annealer is not None
assert ppo.commission_annealer is not None
assert ppo.slippage_annealer is not None
assert ppo.downside_annealer is None

# Verify exact schedule milestones (Iter 0, 2000, 8000, 14000, 20000)
for it, exp_lr, exp_fr in [
    (0, 5e-5, 0.0),
    (2000, 5e-5, 0.0),
    (8000, 3e-5, 0.00025),
    (14000, 1e-5, 0.0005),
    (20000, 1e-5, 0.0005),
]:
    assert abs(ppo.lr_annealer.compute(it) - exp_lr) < 1e-12, f"LR mismatch at {it}"
    assert abs(ppo.commission_annealer.compute(it) - exp_fr) < 1e-12, f"Comm mismatch at {it}"
    assert abs(ppo.slippage_annealer.compute(it) - exp_fr) < 1e-12, f"Slip mismatch at {it}"

# Verify optimizer initialization & dynamic param_groups LR update
ob_space = spaces.Dict({"states": spaces.Box(-np.inf, np.inf, shape=(int(cfg.BARS_COUNT), 14), dtype=np.float32)})
ac_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
ppo.agent = PPO2Agent(
    ob_space=ob_space, ac_space=ac_space, device=ppo.device,
    seq_dim=int(cfg.BARS_COUNT), hidden_size=int(cfg.HIDDEN_SIZE), nlayers=int(cfg.NLAYERS),
    portfolio_dim=int(cfg.PORTFOLIO_DIM), ssm_cfg=OmegaConf.to_container(cfg.SSM_CFG, resolve=True),
)
ppo._prepare_optimizer()
assert len(ppo.optimizer.param_groups) == 2
assert all(abs(pg["lr"] - 5e-5) < 1e-12 for pg in ppo.optimizer.param_groups)

ppo._set_optimizer_lr(ppo.lr_annealer.compute(8000))
assert all(abs(pg["lr"] - 3e-5) < 1e-12 for pg in ppo.optimizer.param_groups)
ppo._set_optimizer_lr(ppo.lr_annealer.compute(14000))
assert all(abs(pg["lr"] - 1e-5) < 1e-12 for pg in ppo.optimizer.param_groups)

# Verify disabled LR annealing fallback to static LEARNING_RATE
cfg_off = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
cfg_off.ENABLE_LR_ANNEALING = False
cfg_off.LEARNING_RATE = 4e-5
ppo.cfg_training = cfg_off
ppo._prepare_annealers()
assert ppo.lr_annealer is None
ppo._prepare_optimizer()
assert all(abs(pg["lr"] - 4e-5) < 1e-12 for pg in ppo.optimizer.param_groups)

# Fail-fast assertions on non-positive / non-finite LR
for bad_lr in (0.0, -1e-5, float("nan"), float("inf")):
    try:
        ppo._set_optimizer_lr(bad_lr)
        raise RuntimeError(f"Should fail for bad_lr={bad_lr}")
    except AssertionError:
        pass

    cfg_bad = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg_bad.LR_TARGET = bad_lr
    ppo.cfg_training = cfg_bad
    try:
        ppo._prepare_annealers()
        raise RuntimeError(f"Should fail for bad LR_TARGET={bad_lr}")
    except AssertionError:
        pass

print("LR & DELAYED FRICTION ANNEALING CHECKS OK")
EOF

# 2. 驗證零摩擦暖身期環境端 set_commission(0.0) / set_slippage(0.0) 嚴格零成本，以及 PPO2Engine 正式評估維持滿摩擦 10bps 無回歸:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import numpy as np
from omegaconf import OmegaConf
from Brain.Common.DataFeature import Prices
from Brain.Common.env_components import BasicState
from Brain.PPO2.lib.environment import State_time_step
from Brain.PPO2.lib.engine import PPO2Engine

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
engine = PPO2Engine(formal=False, config="configs/training/ppo_v2.yaml")
assert engine.commission_perc == 0.0005 and engine.default_slippage == 0.0005, (
    f"Eval engine must preserve full 5+5bps friction, got {engine.commission_perc}, {engine.default_slippage}"
)

# Synthetic 350-bar price series to verify exact zero cost when comm=0.0, slip=0.0
n = 350
close = np.linspace(100.0, 120.0, n)
prices = Prices(
    open=close, high=close * 1.01, low=close * 0.99, close=close,
    **{k: np.zeros(n) for k in BasicState.MARKET_FEATURES},
    **{k: np.zeros(n) for k in BasicState.STATIONARY_TIME_FEATURES},
)
st = State_time_step(
    bars_count=300, commission_perc=0.0, model_train=True, default_slippage=0.0, N_steps=30,
    deadzone_threshold=float(cfg.DEADZONE_THRESHOLD), rebalance_threshold=float(cfg.REBALANCE_THRESHOLD),
    w1_step_return=float(cfg.W1_STEP_RETURN), w2_downside_ratio=float(cfg.W2_DOWNSIDE_RATIO),
    downside_clip_sigma=float(cfg.DOWNSIDE_CLIP_SIGMA), weight_scale=float(cfg.WEIGHT_SCALE),
)
st.reset(prices, 300)
st.step(1.0)
assert st.last_traded is True and st.last_cost == 0.0 and abs(st.last_step_return - st.last_gross_return) < 1e-12
st.set_commission(0.0005)
st.set_slippage(0.0005)
st.step(0.0)
assert st.last_traded is True and st.last_cost > 0.0
print("ZERO-FRICTION ENV & FULL-FRICTION ENGINE CHECKS OK:", {"eval_comm": engine.commission_perc, "eval_slip": engine.default_slippage, "full_exit_cost": round(st.last_cost, 6)})
EOF
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. 排程數學精確性與零摩擦暖身**:
  - [x] `Iter 0 ~ 2000` 期間：`LR == 5.00e-05`、`Comm == 0.0 bps`、`Slip == 0.0 bps`。
  - [x] `Iter 8000`（餘弦中點）：`LR == 3.00e-05`、`Comm == 2.5 bps`、`Slip == 2.5 bps`。
  - [x] `Iter >= 14000`：`LR == 1.00e-05`、`Comm == 5.0 bps`、`Slip == 5.0 bps`（不再低於 `1e-5` 或超過 `5 bps`）。
  - [x] `State_time_step` 於 `comm = 0.0, slip = 0.0` 開倉時 `last_cost == 0.0` 且 `last_step_return == last_gross_return`。
- [x] **2. Optimizer 同步與防禦邊界**:
  - [x] `_prepare_optimizer()` 啟動即套用 `LR_START`（停用退火時回退 `LEARNING_RATE`）；`_set_optimizer_lr()` 同步更新所有 `optimizer.param_groups`。
  - [x] `LR_START` / `LR_TARGET` / `_set_optimizer_lr()` 收到 `<= 0.0`、`NaN` 或 `Inf` 均即時觸發 `AssertionError`（Fail-Fast）。
- [x] **3. 回歸隔離與潔淨度**:
  - [x] `PPO2Engine` 載入更新後 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 仍嚴格維持實盤滿摩擦 `0.0005 + 0.0005`（單邊 10 bps）。
  - [x] `git diff` 嚴格限縮於 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 與 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py)（外加本規格文件），無任何 Out-of-Scope 檔案改動。
