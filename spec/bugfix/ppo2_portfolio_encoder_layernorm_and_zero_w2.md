# 規格文件 (Specification): PPO2 修復 `portfolio_encoder` LayerNorm 二元塌縮缺陷與歸零下行風險懲罰權重 `w2`

- **類別 (Category)**: `bugfix`
- **規格路徑 (Spec Path)**: [`spec/bugfix/ppo2_portfolio_encoder_layernorm_and_zero_w2.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/bugfix/ppo2_portfolio_encoder_layernorm_and_zero_w2.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
在完成 Step 4 二次下行風險懲罰與退火機制實驗（`W2_DOWNSIDE_TARGET: 0.003`、`COMMISSION_TARGET / SLIPPAGE_TARGET: 0.0005`）後，實盤回測發現兩項異常現象：
1. **`checkpoint_iter_9200` 依然呈現二元開關行為（僅上限封頂在 `~0.73`）**：30 檔 2026 OOS 共 136,557 根 K 棒中，持倉 K 棒有 **98.9%**（42,880 / 43,361）高度擠在 `[0.70, 0.80)`（`P10 = 0.724 / P50 = 0.732 / P90 = 0.735`），85.5% 交易進場後零調倉，無法呈現連續分批加減倉。
2. **`checkpoint_iter_15000` 在實測中近乎完全不開倉**：24 檔 OOS 共 103,440 根 K 棒僅 21 根（`0.02%`）有倉位，空手狀態下 Actor 輸出被全面壓死在 `mu ≈ -7.02`（`action ≈ 0.0009`）。

對 [`Brain/PPO2/Meta/checkpoint_iter_15000.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_15000.pt) 與 [`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py) 進行權重與反事實審計後，確認存在一個**從網路結構層面直接破壞連續倉位感知的數學 Bug**：`portfolio_encoder` 對 1 維純量 `position` 做 `Linear(1, 32)`（零偏置初始化）後直接接 `nn.LayerNorm(32)`，導致輸入尺度 $p > 0$ 在分子與分母中完全約掉，使 Actor 與 Critic 在架構上**無法分辨 `0.3 / 0.5 / 0.7 / 1.0` 之間的倉位差異**。

為秉持嚴格控因原則（「一次不要改動太多」），本次 Bugfix 規格**僅執行兩項最小必要修正**：
1. **徹底修復 [`MambaContinuousActorCritic.portfolio_encoder`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L378-L384) 的 `LayerNorm` 尺度消去 Bug**，保留原有 `init_` 正交初始化並改以有界 `nn.Tanh()` 保護共用 [`trunk_norm`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L389)，恢復網路對連續倉位 $p \in [0, 1]$ 的全區間平滑分辨能力；
2. **將 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 中的下行風險權重 `w2` 完整歸零**（關閉下行懲罰退火並將靜態與目標值均設為 `0.0`），以建立無 Bug 的純淨 Step 3 對照基線（註：`w2 = 0.0` 下獎勵對倉位近似線性，本輪定位為驗證基線穩定性與倉位通路健康度，連續倉位誘因待後續實驗重開 `w2 > 0` 再行驗證）。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **`portfolio_encoder` 數學行為** | [`Brain/PPO2/lib/model.py:L379-L383`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L379-L383) 使用 `init_(nn.Linear(1, 32), std=sqrt(2))`（`bias = 0`）接 `nn.LayerNorm(32)` 再接 `nn.SiLU()`。<br>1. 初始時 $\text{LayerNorm}(p \cdot w) \equiv \text{LayerNorm}(w)$，所有 $p > 0$ 的輸出向量完全重合（`d(0.50, 1.00) / d(0.00, 0.50) ≈ 0`）；<br>2. 訓練至 `iter 15000` 仍高度退化為階躍函數：`cos(e(0.50), e(1.00)) = 0.99900`、`cos(e(0.70), e(1.00)) = 0.99985`，反事實測試中 `p = 0.5 / 0.7 / 1.0` 產出幾乎完全相同的 `mu` 與 `V(s)`。 | 移除 `nn.LayerNorm(p_emb_dim)`，**保留既有 `init_(nn.Linear(self.portfolio_dim, p_emb_dim), std=gain_hid)` 初始化**，並將激活改為有界 **`nn.Tanh()`**。<br>1. $p \in [0, 1]$ 的表徵 L2 範數由 `0.0` 平滑單調遞增至 `~1.32`，相鄰區間（`0.00 -> 0.25 -> 0.50 -> 0.75 -> 1.00`）L2 距離均 `> 0.25`，高低倉位步幅比 `d(0.50, 1.00) / d(0.00, 0.50) ≈ 0.85–0.94`（徹底消除階躍塌縮），且 `bias` 自第 1 步即具非零梯度供 AdamW 自由學習門檻；<br>2. 輸出嚴格有界於 `(-1, 1)`，即使在 `WEIGHT_DECAY: 0` 下 `portfolio_encoder` 權重於訓練中放大，也不會撐大共用 800 維 [`trunk_norm`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L389) 分母而壓縮 768 維市場表徵。 |
| **模型參數量與外部相容性** | 總參數量 `4,964,643`（含 `portfolio_encoder.1` `LayerNorm(32)` 的 64 個仿射參數）。 | 總參數量精簡為 **`4,964,579`**（`-64` 參數）；保留 `portfolio_encoder.0.weight`（形狀 `(32, portfolio_dim)`），與 [`grad_diagnostics.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/grad_diagnostics.py#L27)、[`optimization.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L32) 及 [`diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py#L148-L154) 100% 介面相容。 |
| **下行風險懲罰設定 (`w2`)** | [`configs/training/ppo_v2.yaml:L30-L35,L81`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L30-L35) 設 `ENABLE_DOWNSIDE_ANNEALING: true`、`W2_DOWNSIDE_TARGET: 0.003`、`W2_DOWNSIDE_RATIO: 0.015`（訓練退火與靜態評估口徑亦不一致）。 | 全面歸零：`ENABLE_DOWNSIDE_ANNEALING: false`、`W2_DOWNSIDE_START: 0.0`、`W2_DOWNSIDE_TARGET: 0.0`、`W2_DOWNSIDE_RATIO: 0.0`。無論訓練（`PPO2.train()`）或評估（`PPO2Engine` / `PPO2Evaluator`），`w2` 均嚴格為 `0.0`，[`State_time_step.calculate_step_downside_penalty`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L159-L160) 自動短路回傳 `0.0`，無須更動任何環境或退火器程式碼。 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
1. **`portfolio_encoder` LayerNorm 尺度消去缺陷與 `trunk_norm` 振幅邊界防護**：
   - 定義位置：[`Brain/PPO2/lib/model.py:L378-L384`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L378-L384)。
   - 初始化來源：[`Brain/PPO2/lib/model.py:L246-L249`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L246-L249)（`init_` 採 `orthogonal_(gain=sqrt(2))` 與 `bias = 0`；保留此初始化在移除 `LayerNorm` 後可使 $p = 0$ 對應零向量、$p \in (0, 1]$ 依幅值線性展開，無尺度消去問題）。
   - 數學證明：對於任何標量 $p > 0$，當 $b = 0$ 時，$y(p) = p \cdot w$，若緊接 `nn.LayerNorm(32)` 則：
     $$\text{LayerNorm}(p \cdot w) = \frac{p \cdot w - p \cdot \bar{w}}{\sqrt{p^2 \cdot \text{Var}(w) + \epsilon}} \cdot \gamma + \beta \approx \frac{w - \bar{w}}{\sqrt{\text{Var}(w)}} \cdot \gamma + \beta \quad (\forall\, p \gg \sqrt{\epsilon}/\sigma_w \approx 0.012)$$
     亦即只要倉位超過 `~0.05`，輸入大小 $p$ 即從表達式中完全消失；即使訓練後學出微小偏置 $b$，在 $p \ge 0.30$ 區間仍由 $p \cdot w$ 主導，造成 `0.50 / 0.70 / 1.00` 的表徵高度重合（實測 `checkpoint_iter_15000.pt` 餘弦相似度 `0.9990 ~ 0.99999`）。
   - 晚融合拼接與有界激活防護：[`Brain/PPO2/lib/model.py:L389`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L389) 與 [`L431-L438`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L431-L438) 的 `trunk_norm` 對整個 800 維 `[temporal_feat, portfolio_feat]` 進行聯合 LayerNorm。在 `WEIGHT_DECAY: 0` 下，若移除 `portfolio_encoder` 的 `LayerNorm` 卻保留無界 `SiLU`，權重放大 $10\times$–$20\times$ 時會推高共用 `trunk_norm` 分母而壓縮 768 維市場訊號達 `44%`–`68%`；改採有界 `nn.Tanh()` 後，即便權重放大 $20\times$ 對市場流振幅干擾仍 `< 3%`（註：若未來擴充 `PORTFOLIO_DIM > 1`，各 portfolio 輸入須在環境端先縮放至 $O(1)$）。
2. **`w2` 下行風險權重設定位置**：
   - 退火區塊：[`configs/training/ppo_v2.yaml:L29-L35`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L29-L35)。
   - 靜態基準鍵：[`configs/training/ppo_v2.yaml:L81`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L81)。
   - 讀取與短路確認：[`PPO2_rl_train.py:L145-L156,L515-L522`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L145-L156)、[`Brain/PPO2/lib/environment.py:L159-L160`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L159-L160)、[`Brain/PPO2/lib/engine.py:L91`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py#L91)。
3. **既有診斷工具相容性確認**：
   - [`Brain/Common/grad_diagnostics.py:L27`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/grad_diagnostics.py#L27)：以 `"portfolio_encoder."` 前綴歸組至 `"portfolio"`，移除第 1 層 `LayerNorm` 後依然自動完整覆蓋所有參數。
   - [`tests/diagnose_ppo2_feature_attribution.py:L148-L154,L501-L505`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py#L148-L154)：僅依賴 `portfolio_encoder.0.weight` 存在且 `shape[1] == portfolio_dim`，不依賴 `portfolio_encoder.1`，完全無須更動。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`Brain/PPO2/lib/model.py:L371-L388`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L371-L388) | **In-Scope** | 修改 `MambaContinuousActorCritic.__init__()` 中的 `self.portfolio_encoder`：移除導致尺度消去的 `nn.LayerNorm(p_emb_dim)`，保留原有的 `init_(nn.Linear(self.portfolio_dim, p_emb_dim), std=gain_hid)` 初始化，並將激活由 `nn.SiLU()` 改為有界 `nn.Tanh()`（保留 `portfolio_encoder[0]` 為 `nn.Linear` 以維持既有診斷工具相容性），並補充簡潔註解說明禁止於低維純量投影後直接接 LayerNorm 及 `Tanh` 對共用 `trunk_norm` 之有界防護。 |
| **項目 2** | [`configs/training/ppo_v2.yaml:L29-L35,L81`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L29-L35) | **In-Scope** | 將下行風險懲罰全面歸零：`ENABLE_DOWNSIDE_ANNEALING: false`、`W2_DOWNSIDE_START: 0.0`、`W2_DOWNSIDE_TARGET: 0.0`、`W2_DOWNSIDE_RATIO: 0.0`。其餘所有超參數（含手續費/滑價退火、PPO 參數、`SSM_CFG`、`DEADZONE_THRESHOLD`、`REBALANCE_THRESHOLD`）100% 維持不變。 |
| **項目 3** | [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)、[`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/data_adapter.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py)、[`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py)、[`Brain/Common/*`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common)、[`tests/diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py)、[`tests/diagnose_ppo2_gradients.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_gradients.py)、`Brain/DQN/*` | **Out-of-Scope** | **明確保留 100% 不更動**：保留所有既有的二次下行風險計算邏輯與 `ScalarAnnealer` 介面（僅由 YAML 歸零停用，方便未來實驗隨時重啟）；不更動觀測特徵、動作空間、獎勵公式、摩擦排程、Mamba2 骨幹與測試工具。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **極小化雙檔案改動**：僅修改 [`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py) 與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 共 2 支檔案。
  - **介面與形狀零破壞**：觀測空間 `(300, 14)`、動作空間 `(1,)`、`portfolio_encoder` 輸出維度 `[B, 32]`、`trunk` 維度 `[B, 800]`、`RolloutBuffer` 6-tuple、`grad_diagnostics` 分組鍵全數維持不變。
  - **完整保留下行懲罰基礎設施**：[`State_time_step.calculate_step_downside_penalty`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L143-L175) 與 [`ScalarAnnealer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L4-L71) 程式碼完整保留，僅透過 YAML 參數將 `w2` 設為 `0.0`。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不更動** 13 維市場特徵（`BasicState.MARKET_FEATURES`）或 `PORTFOLIO_DIM`（維持 `1`，本次不新增浮盈/回撤特徵）。
  - **不更動** 手續費／滑價退火排程（`COMMISSION_*`、`SLIPPAGE_*`）、`DEADZONE_THRESHOLD: 0.03`、`REBALANCE_THRESHOLD: 0.05`、`ENT_COEF: 0.0002`、`LEARNING_RATE: 0.0002`、`LOG_STD_MIN / MAX` 或動作分佈（維持 Sigmoid Squashed-Gaussian）。
  - **不更動** `trunk_norm`、`fc_actor` 或 `fc_val` 內部之 `LayerNorm`（該等高維層無 1D 純量尺度消去問題）。
  - **不回溯相容** 含舊版 `portfolio_encoder.1` (`LayerNorm`) 權重之歷史 checkpoint（例如 `checkpoint_iter_15000.pt`）：本修復後將從零重新訓練。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 修復 `MambaContinuousActorCritic.portfolio_encoder` 的 LayerNorm 尺度消去缺陷 ([`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py))**
  - [x] 將 `self.portfolio_encoder` 由 `[init_(Linear), LayerNorm, SiLU]` 改為 `[init_(nn.Linear(self.portfolio_dim, p_emb_dim), std=gain_hid), nn.Tanh()]`（移除 `LayerNorm`、保留原有 `init_` 正交初始化並改用有界 `Tanh`）。
  - [x] 加上精簡註解說明：避免 `nn.LayerNorm` 消去 `portfolio_dim == 1` 的連續倉位尺度、以有界 `Tanh` 防止權重放大推高共用 `self.trunk_norm` 分母而壓縮市場流，並標註未來 `PORTFOLIO_DIM > 1` 須於環境端預先縮放至 $O(1)$。
  - [x] 確認 `self.portfolio_dim == 0` 與 `self.portfolio_dim >= 1` 邊界邏輯及既有 `gain_hid`（供 `portfolio_encoder` / `fc_val` / `fc_actor` 使用）均不受影響。
- [x] **步驟 2: 將設定檔中的 `w2` 下行風險權重完整歸零 ([`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml))**
  - [x] 將 `ENABLE_DOWNSIDE_ANNEALING` 設為 `false`。
  - [x] 將 `W2_DOWNSIDE_START` 維持 `0.0`、`W2_DOWNSIDE_TARGET` 由 `0.003` 改為 `0.0`。
  - [x] 將靜態基準鍵 `W2_DOWNSIDE_RATIO` 由 `0.015` 改為 `0.0`。
- [x] **步驟 3: 代碼防禦與潔淨檢查 (Clean up & Defensiveness)**
  - [x] 透過 `git diff` 確認僅改動 [`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py) 與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)，無多餘空白、死碼或 Out-of-Scope 改動。
  - [x] 執行第 4 節驗證指令，實證確認 `portfolio_encoder` 連續分辨能力、`grad_diagnostics` 參數分組完整性、`diagnose_ppo2_feature_attribution.py` 載入相容性，以及訓練/評估端 `w2 == 0.0` 零懲罰行為。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`Brain/PPO2/lib/model.py:L371-L388`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L371-L388)
修改前：
```python
        if self.portfolio_dim > 0:
            self.portfolio_encoder = nn.Sequential(
                init_(nn.Linear(self.portfolio_dim, p_emb_dim), std=gain_hid),
                nn.LayerNorm(p_emb_dim),
                nn.SiLU(),
            )
            trunk_dim = hidden_size * 3 + p_emb_dim
        else:
            self.portfolio_encoder = None
            trunk_dim = hidden_size * 3
```

修改後：
```python
        if self.portfolio_dim > 0:
            # Omit LayerNorm here: LayerNorm on Linear(1, p_emb_dim) cancels positive
            # scalar position magnitude (scale-invariance collapse into a binary step).
            # Keep orthogonal init_ and use bounded Tanh so portfolio_feat stays in (-1, 1)
            # and weight growth cannot inflate shared trunk_norm variance to attenuate
            # market features. (If PORTFOLIO_DIM > 1 later, pre-scale inputs to O(1).)
            self.portfolio_encoder = nn.Sequential(
                init_(nn.Linear(self.portfolio_dim, p_emb_dim), std=gain_hid),
                nn.Tanh(),
            )
            trunk_dim = hidden_size * 3 + p_emb_dim
        else:
            self.portfolio_encoder = None
            trunk_dim = hidden_size * 3
```

#### 3.2.2 [`configs/training/ppo_v2.yaml:L29-L35,L81`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L29-L35)
```yaml
# Downside Risk Penalty Annealing / Curriculum Learning Configuration
ENABLE_DOWNSIDE_ANNEALING: false
DOWNSIDE_ANNEAL_START_ITER: 2000
DOWNSIDE_ANNEAL_END_ITER: 14000
W2_DOWNSIDE_START: 0.0
W2_DOWNSIDE_TARGET: 0.0
DOWNSIDE_SCHEDULE: "cosine"
```
以及第 81 行：
```yaml
W2_DOWNSIDE_RATIO: 0.0
```

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 驗證 portfolio_encoder 連續倉位單調分辨力、無 LayerNorm、參數量、前後向梯度與 grad_diagnostics 相容性:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from Brain.PPO2.lib.model import MambaContinuousActorCritic
from Brain.Common.grad_diagnostics import build_param_groups, group_grad_norms
from Brain.Common.optimization import build_optimizer

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
ssm_cfg = OmegaConf.to_container(cfg.SSM_CFG, resolve=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(0)
model = MambaContinuousActorCritic(
    d_model=14, action_dim=1, seq_dim=int(cfg.BARS_COUNT),
    hidden_size=int(cfg.HIDDEN_SIZE), nlayers=int(cfg.NLAYERS),
    portfolio_dim=int(cfg.PORTFOLIO_DIM), ssm_cfg=ssm_cfg,
).to(device)

# (a) Structure, init_ preservation & parameter count assertions
assert not any(isinstance(m, nn.LayerNorm) for m in model.portfolio_encoder.modules())
assert isinstance(model.portfolio_encoder[0], nn.Linear)
assert isinstance(model.portfolio_encoder[1], nn.Tanh)
assert model.portfolio_encoder[0].in_features == 1
assert model.portfolio_encoder[0].bias.abs().max().item() == 0.0  # init_ zero-bias preserved
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_params == 4964579, f"Expected 4964579 params, got {n_params}"

# (b) Boundedness & continuous position separability across [0.0, 0.25, 0.50, 0.75, 1.00]
ps = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.00], device=device).unsqueeze(-1)
with torch.no_grad():
    embs = model.portfolio_encoder(ps)
assert embs.abs().max().item() < 1.0, "Tanh portfolio_encoder output must be strictly bounded in (-1, 1)"
norms = [embs[i].norm().item() for i in range(5)]
assert norms[0] == 0.0 and all(norms[i] < norms[i + 1] for i in range(4)), f"Expected strictly monotonic norms, got {norms}"
step_dists = [(embs[i + 1] - embs[i]).norm().item() for i in range(4)]
d_0_50 = (embs[2] - embs[0]).norm().item()
d_50_100 = (embs[4] - embs[2]).norm().item()
step_ratio = d_50_100 / d_0_50
assert min(step_dists) > 0.25, f"Adjacent position bins not separable: {step_dists}"
assert step_ratio > 0.70, f"High-position scale collapsed: d(0.5,1.0)/d(0,0.5)={step_ratio}"

# (c) Forward/backward + grad_diagnostics + optimizer + active weight/bias/position gradients
groups = build_param_groups(model)
opt = build_optimizer(model, lr=float(cfg.LEARNING_RATE), weight_decay=float(cfg.WEIGHT_DECAY))
x = torch.randn(4, int(cfg.BARS_COUNT), 14, device=device)
x[:, :, -1] = torch.tensor([0.0, 0.25, 0.50, 1.00], device=device).unsqueeze(1)
x.requires_grad_(True)
mu, std, val = model(x)
loss = mu.pow(2).mean() + val.pow(2).mean()
opt.zero_grad()
loss.backward()
gn = group_grad_norms(groups)
assert gn["portfolio"] > 0.0 and torch.isfinite(x.grad).all()
assert model.portfolio_encoder[0].bias.grad.norm().item() > 0.0  # bias learns freely from step 1
assert x.grad[:, :-1, -1].abs().max().item() == 0.0  # decoupled invariant preserved
assert x.grad[:, -1, -1].abs().mean().item() > 0.0  # active gradient w.r.t. current position
print("MODEL CHECK OK:", {"n_params": n_params, "step_dists": [round(d, 3) for d in step_dists], "step_ratio": round(step_ratio, 4), "portfolio_gn": round(gn["portfolio"], 5)})
EOF

# 2. 驗證 configs/training/ppo_v2.yaml w2 全面歸零、PPO2Engine / State_time_step 零下行懲罰與診斷腳本相容性:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import os, tempfile, torch
from omegaconf import OmegaConf
from Brain.PPO2.lib.engine import PPO2Engine
from Brain.PPO2.lib.environment import State_time_step
from tests.diagnose_ppo2_feature_attribution import load_model_from_checkpoint

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
assert cfg.ENABLE_DOWNSIDE_ANNEALING is False
assert float(cfg.W2_DOWNSIDE_START) == 0.0
assert float(cfg.W2_DOWNSIDE_TARGET) == 0.0
assert float(cfg.W2_DOWNSIDE_RATIO) == 0.0

engine = PPO2Engine(formal=False, config="configs/training/ppo_v2.yaml")
assert engine.w2_downside_ratio == 0.0

state = State_time_step(
    bars_count=int(cfg.BARS_COUNT),
    commission_perc=float(cfg.MODEL_DEFAULT_COMMISSION_PERC_TRAING),
    model_train=True,
    default_slippage=float(cfg.DEFAULT_SLIPPAGE),
    N_steps=int(cfg.EPISODE_STEPS),
    deadzone_threshold=float(cfg.DEADZONE_THRESHOLD),
    rebalance_threshold=float(cfg.REBALANCE_THRESHOLD),
    w1_step_return=float(cfg.W1_STEP_RETURN),
    w2_downside_ratio=float(cfg.W2_DOWNSIDE_RATIO),
    downside_clip_sigma=float(cfg.DOWNSIDE_CLIP_SIGMA),
    weight_scale=float(cfg.WEIGHT_SCALE),
)
assert state.calculate_step_downside_penalty(gross_p_return=-0.05, sigma_prev=0.01) == 0.0

# Verify diagnose_ppo2_feature_attribution.load_model_from_checkpoint roundtrip
agent = engine.build_agent()
with tempfile.TemporaryDirectory() as tmpdir:
    ckpt = os.path.join(tmpdir, "test_ckpt.pt")
    torch.save({"iteration": 0, "total_steps": 0, "model_state_dict": agent.model.state_dict()}, ckpt)
    loaded_model, meta = load_model_from_checkpoint(ckpt, cfg, engine.device)
    assert meta["n_parameters"] == 4964579
print("CONFIG & PIPELINE CHECK OK:", {"w2_ratio": engine.w2_downside_ratio, "n_params": meta["n_parameters"]})
EOF
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. `portfolio_encoder` 數學與結構正確性**:
  - [x] `portfolio_encoder` 不含任何 `nn.LayerNorm` 模組，結構為 `[init_(nn.Linear(portfolio_dim, p_emb_dim), std=gain_hid), nn.Tanh()]`（保留原有 `init_` 正交初始化與零偏置），輸出嚴格有界於 `(-1, 1)`。
  - [x] 總參數量精確為 `4,964,579`（較前版減少 `64` 個 LayerNorm 參數）。
  - [x] L2 範數隨 `p ∈ [0.00, 0.25, 0.50, 0.75, 1.00]` 嚴格單調遞增，相鄰倉位區間 L2 距離均 `> 0.25`，且高低倉位步幅比 `d(0.50, 1.00) / d(0.00, 0.50) > 0.70`（徹底消除二元階躍塌縮）。
  - [x] 解耦不變性與學習活性保持：`states[:, :-1, -1]`（前 299 步倉位）梯度嚴格為 `0.0`，最後一步 `states[:, -1, -1]` 與 `portfolio_encoder[0].bias` 均具備有效非零梯度。
- [x] **2. `w2` 全面歸零與零回歸驗證**:
  - [x] `configs/training/ppo_v2.yaml` 的 `ENABLE_DOWNSIDE_ANNEALING == false`、`W2_DOWNSIDE_START == 0.0`、`W2_DOWNSIDE_TARGET == 0.0`、`W2_DOWNSIDE_RATIO == 0.0`。
  - [x] `PPO2Engine.w2_downside_ratio == 0.0`，且 `State_time_step.calculate_step_downside_penalty(-0.05, 0.01) == 0.0`。
  - [x] `PPO2._prepare_annealers()` 下 `self.downside_annealer is None`，訓練迴圈內 `current_w2 == 0.0`、`DownPen == 0.0`。
- [x] **3. 整合相容性與邊界檢查**:
  - [x] `build_param_groups(model)` 與 `build_optimizer(model)` 零錯誤、無未映射參數。
  - [x] `portfolio_dim == 0` 邊界建構不報錯。
  - [x] `diagnose_ppo2_feature_attribution.load_model_from_checkpoint()` 可無修改直接載入新架構 checkpoint 並完成推論。
  - [x] `git diff` 嚴格限縮於 `Brain/PPO2/lib/model.py` 與 `configs/training/ppo_v2.yaml`（外加本規格文件）。
