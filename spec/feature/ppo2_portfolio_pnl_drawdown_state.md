# 規格文件 (Specification): PPO2 擴充 3 維因果盈虧／回撤帳戶狀態 (`PORTFOLIO_DIM: 3`) 與雙向獎懲閉環退火 (`W2` + `W3` + `W4`)

- **類別 (Category)**: `feature`
- **規格路徑 (Spec Path)**: [`spec/feature/ppo2_portfolio_pnl_drawdown_state.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_portfolio_pnl_drawdown_state.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
在完成解耦 Mamba2 骨幹（[`spec/feature/ppo2_decouple_position_from_mamba.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_decouple_position_from_mamba.md)）、移除 `portfolio_encoder` LayerNorm 改採有界 `Tanh()`（[`spec/bugfix/ppo2_portfolio_encoder_layernorm_and_zero_w2.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/bugfix/ppo2_portfolio_encoder_layernorm_and_zero_w2.md)）、Rollout-Level `ADV_NORM_STD_FLOOR`（[`spec/bugfix/ppo2_rollout_adv_norm_std_floor.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/bugfix/ppo2_rollout_adv_norm_std_floor.md)）與全域 LR＋延遲零摩擦課程（[`spec/feature/ppo2_lr_annealing_and_delayed_friction.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_lr_annealing_and_delayed_friction.md)）後，最新一輪 `checkpoint_iter_41800 ~ 59800` 已完全克服空手鎖死問題，並在 197 檔 2026 OOS 訓練集未見標的上學出顯著毛利 Alpha（`52800` 在 0 bps 下等權組合 Sharpe 達 `+1.934`）。

然而，對全市場 197 檔逐筆交易歸因與 [`checkpoint_iter_53800.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_53800.pt) 輸入梯度審計顯示，現行 `PORTFOLIO_DIM: 1`、`W2: 0.0` 基線呈現嚴重的**「獲利早跑、虧損滿倉死扛」**反向不對稱，導致 19 顆 checkpoint 無一通過 `IQM IR 2x > 0` 硬閘門：
1. **僅佔 `7.0% ~ 8.6%` 的 `> 48 根（> 24h）` 滿倉死扛單吞噬全部利潤**：
   - `52800`（9,054 筆）：`<= 24 根` 合計淨賺 `+25.87`（其中 `5~24 根` 勝率 `74%~78%`、單筆淨利 `+136 ~ +140 bps`），但 `637` 筆 `> 48 根` 滿倉單（`AvgPkP = 1.00`、`MAE = -10.01%`）一口氣倒虧 `-27.38`；
   - `54800`（12,938 筆）：`<= 24 根` 合計狂賺 `+45.54`，但 `1,117` 筆 `> 48 根` 滿倉單倒虧 `-44.99`（其中單筆虧 `<-5%` 的 359 筆平均滿倉扛了 `66.3 小時`、均虧 `-14.00%`）。
2. **持倉狀態下存在「越跌越抱、一漲就賣」梯度迴路**：
   - 在 `p = 1.0` 時對 `53800` 計算 $\partial \mu / \partial x$：`candle_body`（`-0.550`）與 `ma_dev_30/240/360`（`-0.585 ~ -0.704`）均呈強烈負梯度、`vol_expansion` 呈正梯度（300 根總和 `+1.756`），導致行情一反彈就壓低 `mu` 過早獲利了結、行情暴跌卻不斷推高 `mu` 鎖死於滿倉。
3. **觀測盲區與純單側懲罰之雙重失衡**：
   - 現行 [`State_time_step.encode()`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L261-L276) 僅提供 1 維 `position`，模型無法分辨「主升段創高（該續抱奔馳）」、「自高點大幅回吐（該移動停利）」與「進場即套牢（該截斷虧損）」。
   - 5,000 條路徑蒙地卡羅校準實證顯示：若只疊加過重的線性回撤懲罰（`W3 = 0.50`）而不給正向奔馳誘因，連真實多頭（`+3.2% / 32h`, SR≈1.6）都會被正常震盪倒扣成 `-4.69` 負獎勵；改為**平方深度增量回撤懲罰 (`W3 = 0.15, f_dd²`) + 對稱浮盈創高奔馳獎 (`W4 = 0.15`)** 後，可同時達成：
     * **零賭博漏洞**：跨 `T ∈ {4, 16, 64, 256}` 根與 `σ ∈ {0.5%, 1%, 3%, 5%}` 共 16 組零 Alpha 隨機漫步期望獎勵**全數嚴格為負**（`-0.09 ~ -53.61`）；
     * **真正鼓勵讓獲利奔馳**：在溫和／強勢多頭（`+3.2%` / `+9.6%`）中，**續抱 64 根（`+1.84` / `+9.41`）嚴格勝過每 8 根分批止盈重買（`+1.59` / `+8.54`）**；
     * **強效鼓勵截斷虧損**：在 `-12.8%` 急殺行情中，**3% 停損（`-1.80`）大幅勝過滿倉死扛（`-17.83`，差距 `+16.03`）**。

本規格採取**路徑 B（完整 3 維雙向 MDP 閉環方案）**：
1. 將帳戶狀態由 1 維擴充為 **3 維因果有界特徵** `[position, unrealized_pnl_z, trailing_dd_z]`（`PORTFOLIO_DIM: 3`，觀測形狀 `(300, 16)`，市場流仍維持純 13 維進入 Mamba2）；
2. 建構**三組與帳戶狀態 100% 馬可夫閉環的風險／奔馳塑形項**，皆複用無狀態 [`ScalarAnnealer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L4-L71) **延後餘弦退火（`Iter 8000 → 20000`）**：
   - **`W2`（單步二次下行懲罰）**：`0.0 → 0.008`，對應 `position` 的 $p^2$ 連續倉位縮放；
   - **`W3`（平方深度增量回撤懲罰）**：`0.0 → 0.15`，對應 `trailing_dd_z`，淺回檔低干擾、深套加速止損；
   - **`W4`（浮盈創高奔馳獎）**：`0.0 → 0.15`，對應 `unrealized_pnl_z`，僅於真實浮盈且突破收盤新高時加成，鼓勵抱住贏單不早賣。
3. 維持 `GAMMA: 0.99`、`GAE_LAMBDA: 0.95`、`LR / Comm / Slip` 排程與其餘超參數不變，維持實驗變因可控。

---

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)

| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **帳戶狀態向量 (`PORTFOLIO_DIM`)** | `PORTFOLIO_DIM: 1`，僅 `[position]`；觀測形狀 `(300, 14)`；環境不追蹤持倉均價與高點水位。 | **`PORTFOLIO_DIM: 3`**，固定順序 **`[position, unrealized_pnl_z, trailing_dd_z]`**；觀測形狀 **`(300, 16)`**；環境維護 `avg_entry_price`（對齊幣安加權均價）與 `peak_close_price`（持倉收盤最高水位），平倉歸零時嚴格重置。 |
| **特徵尺度與 OOD 防護** | 無盈虧／回撤特徵（歷史舊版 `log(1 + pos * ret)` 無界且未做波動率歸一化）。 | 嚴格使用因果 `Close_{t-1}` 與因果波動率 $\sigma_{t-1}$ 歸一化再經 `tanh` 壓縮（$K_{\text{pnl}} = K_{\text{dd}} = 4.0$）：<br>• `unrealized_pnl_z` $\in (-1, 1)$<br>• `trailing_dd_z` $\in [0, 1)$<br>跨 BTC／高波動山寨幣完全尺度不變、空手嚴格為 `[0, 0, 0]`、極端行情永不 OOD 爆炸，滿足 [`model.py:L383`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L383) $O(1)$ 有界前提。 |
| **獎勵函數與 3 維 MDP 閉環** | `W2_DOWNSIDE_RATIO: 0.0`（純線性單步對數報酬），無單步下行凸性、無深套回撤懲罰、無浮盈奔馳加成。 | 完整雙向馬可夫閉環獎勵：<br>$$R_t = \text{scale}\cdot\left(w_1 r_{p,t}^{\text{net}} - w_2 \cdot \text{downside\_pen}_t - w_3 \cdot \text{dd\_pen}_t + w_4 \cdot \text{run\_bonus}_t\right)$$<br>• **平方深度增量回撤懲罰 (`W3`)**：<br>$$\text{dd\_pen}_t = \begin{cases} p_t \cdot f_{\text{dd}, t}^2 \cdot \max(0,\ \text{dd}_t - \text{dd}_{t-1}) & p_t > 0 \\ 0.0 & p_t = 0 \end{cases}$$<br>• **浮盈創高奔馳獎 (`W4`)**：<br>$$\text{run\_bonus}_t = \begin{cases} p_t \cdot \max(0, f_{\text{pnl}, t}) \cdot \max\!\left(0,\ \ln\dfrac{C_t}{\max(P_{\text{entry}, t}, P_{\text{peak}, t-1})}\right) & p_t > 0 \\ 0.0 & p_t = 0 \end{cases}$$<br>淺回檔低懲罰（$f_{\text{dd}}^2$ 抑制洗盤雜訊）、深套重罰、平倉零連坐、僅真實浮盈創收盤新高時給予最高 `+15%` 奔馳加成，且零 Alpha 隨機漫步期望獎勵恆為嚴格負值。 |
| **退火排程（6 組獨立退火器）** | `LR` / `Comm` / `Slip`：`2000 → 14000`；`W2` 停用（`0.0`）；無 `W3` / `W4`。 | `LR` / `Comm` / `Slip` 維持 `2000 → 14000` 不變；啟用三組**延後餘弦退火（`8000 → 20000`）**：<br>• `W2`: `0.0 → 0.008`（$p^2$ 連續倉位定價）<br>• `W3`: `0.0 → 0.15`（深套止損與移動停利）<br>• `W4`: `0.0 → 0.15`（浮盈創高奔馳加成） |
| **Evaluator 批次推論回退索引** | [`Evaluator.py:L191`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L191) 寫死 `states_all[:, -1, -1]`，在 `PORTFOLIO_DIM=3` 下會誤讀 `trailing_dd_z` 當作 `prev_pos`！ | 改依 `self.agent.model.portfolio_dim` 取 `states_all[:, -1, -portfolio_dim]`（對應 `position` 欄），徹底杜絕多維帳戶狀態下的隱蔽索引 Bug。 |
| **訓練／實盤 Bit-for-Bit 對齊** | `PortfolioState` 僅含 `position`。 | 抽取共用因果波動率與帳戶特徵編碼函式；[`PortfolioState`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py#L10) 擴充 `(position, avg_entry_price, peak_close_price)`，確保 `State_time_step.encode()` 與 `PPO2DataAdapter.extract_latest_obs()` 同視窗暖機嚴格 Bit-for-Bit 對齊。 |

#### 六組退火器精確里程碑對照表（[`ScalarAnnealer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L43-L60)）

| Iteration | 全域 `LR` | 單邊 `Comm+Slip` | `W2` (二次下行) | `W3` (平方回撤) | `W4` (浮盈奔馳) | 訓練階段定位 |
| ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`0 ~ 2000`** | `5.00e-05` | `0.00 bps` | `0.0000` | `0.0000` | `0.0000` | 零摩擦純 Alpha 與 Mamba2 表徵建立期 |
| **`2000 ~ 8000`** | `5e-5 → 3e-5` | `0 → 5.0 bps` | `0.0000` | `0.0000` | `0.0000` | 導入前段摩擦剪枝，穩固方向性 Alpha |
| **`8000`** | `3.00e-05` | `5.00 bps` | **`0.0000`** | **`0.0000`** | **`0.0000`** | 摩擦 50% 中點；**`W2`/`W3`/`W4` 退火起點** |
| **`11000`** | `1.63e-05` | `8.54 bps` | `0.0012` | `0.0220` | `0.0220` | 溫和導入雙向風險與奔馳塑形（進度 14.6%） |
| **`14000`** | **`1.00e-05`** | **`10.00 bps`** | **`0.0040`** | **`0.0750`** | **`0.0750`** | 摩擦與 LR 達終點；`W2`/`W3`/`W4` 精確 50% 中點 |
| **`17000`** | `1.00e-05` | `10.00 bps` | `0.0068` | `0.1280` | `0.1280` | 低學習率精修截斷虧損與獲利續抱邊界 |
| **`20000+`** | `1.00e-05` | `10.00 bps` | **`0.0080`** | **`0.1500`** | **`0.1500`** | 滿實盤摩擦＋完整 3 維雙向閉環穩定微調期 |

---

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
1. **環境狀態與獎勵計算位置**：
   - [`Brain/PPO2/lib/environment.py:L12-L97`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L12-L97)：`State_time_step.__init__()`、`set_downside_ratio()`、`getStateShape()`（目前為 `len(self.info_list) + 1`）。
   - [`Brain/PPO2/lib/environment.py:L99-L176`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L99-L176)：`_init_causal_ewma_var()`、`_current_sigma_prev()`、`reset()`、`calculate_step_downside_penalty()`。
   - [`Brain/PPO2/lib/environment.py:L177-L276`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L177-L276)：`step()`（單步結算、獎勵組裝、狀態推進）與 `encode()`（觀測編碼）。
   - [`Brain/PPO2/lib/environment.py:L315-L355,L375-L389,L479-L488,L619-L625`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L315-L355)：`BaseTradingEnv`、`TrainingEnv`、`_subproc_worker` 與 `SubprocVecEnv` 參數與動態退火廣播通道。
2. **推論／評估資料轉接與隱藏索引風險**：
   - [`Brain/PPO2/lib/data_adapter.py:L9-L48,L171-L207`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py#L9-L48)：`PortfolioState` 與 `extract_latest_obs()` 目前僅寫入 1 維 `position`。
   - [`Brain/PPO2/lib/Evaluator.py:L90-L141,L186-L194`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L90-L141)：`_make_state()` 須對齊新參數，且 `L191` 的 `states_all[:, -1, -1]` 在 `portfolio_dim = 3` 時會錯讀 `trailing_dd_z`。
   - [`Brain/PPO2/lib/engine.py:L82-L100,L202-L224,L324-L337,L514-L530,L743-L789,L812-L883`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py#L82-L100)：`PPO2Engine` 須嚴格綁定新 YAML 參數並傳遞完整 `PortfolioState`。
3. **模型預設值、訓練主迴圈與離線診斷工具**：
   - [`Brain/PPO2/lib/model.py:L291-L392`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L291-L392) 與 [`Brain/PPO2/lib/Agent.py:L11-L26`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py#L11-L26)：`portfolio_encoder` 已原生支援任意 `portfolio_dim >= 1`，僅需將預設值由 `1` 對齊至 `3` 並更新 docstring。
   - [`PPO2_rl_train.py:L120-L176,L268-L304,L575-L855`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L176)：需對稱加入第 5、6 組退火器 `self.dd_annealer` 與 `self.profit_run_annealer`、啟動 `portfolio_encoder` 維度斷言，以及唯讀遙測 `W3`、`W4`、`DDPen(100)`、`RunBon(100)`。
   - [`tests/diagnose_ppo2_feature_attribution.py:L94-L103,L258-L270,L328-L338`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py#L94-L103)：需對齊 3 維語意名稱、新環境必填參數，以及探針採樣時的因果持倉盈虧／高點合成邏輯。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)

| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`Brain/PPO2/lib/environment.py:L12-L390,L470-L635`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L12-L390) | **In-Scope** | ① 抽出模組級純函式 `compute_causal_ewma_var()`、`compute_causal_sigma()` 與 `encode_portfolio_features()`（供環境與 `data_adapter` 共用單一真相來源）；<br>② `State_time_step.__init__()` 新增嚴格必填參數 `w3_dd_ratio`、`w4_profit_run_ratio`、`portfolio_pnl_sigma_scale`、`portfolio_dd_sigma_scale`（附正有限值／非負斷言）與 `set_dd_ratio()`、`set_profit_run_ratio()`；<br>③ 維護 `avg_entry_price`、`peak_close_price`、`trailing_dd`、`last_dd_penalty`、`last_profit_run_bonus`；<br>④ `getStateShape()` 改為 `(self.bars_count, len(self.info_list) + 3)`；<br>⑤ `step()` 實作加權均價、收盤高點更新、平方深度增量回撤懲罰 `calculate_step_dd_penalty()`、浮盈創高奔馳獎 `calculate_step_profit_run_bonus()` 與 4 項組合獎勵；<br>⑥ `encode()` 寫入 3 維 `[position, unrealized_pnl_z, trailing_dd_z]`；<br>⑦ `BaseTradingEnv`、`TrainingEnv`、`_subproc_worker`、`SubprocVecEnv` 對稱接入 `set_dd_ratio()`、`set_profit_run_ratio()` 與 `dd_penalty` / `profit_run_bonus` / `trailing_dd` info 遙測。 |
| **項目 2** | [`Brain/PPO2/lib/data_adapter.py:L9-L48,L171-L207`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py#L9-L48) | **In-Scope** | ① `PortfolioState` 擴充 `avg_entry_price: float = 0.0`、`peak_close_price: float = 0.0`；<br>② `resolve_portfolio_state()` 支援 `dict`（含幣安別名 `entryPrice`/`avg_entry_price`、`peak_close_price`）、`tuple/list`（長度 1~3）與純量 `float`；<br>③ `extract_latest_obs()` 呼叫共用 `compute_causal_sigma()` 與 `encode_portfolio_features()` 產出 `(bars_count, 16)` 張量，與 `State_time_step.encode()` 100% 口徑一致。 |
| **項目 3** | [`Brain/PPO2/lib/Evaluator.py:L90-L201`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L90-L201) | **In-Scope** | ① `PPO2Evaluator.__init__()` 與 `_make_state()` 接通 `w3_dd_ratio`、`w4_profit_run_ratio`、`portfolio_pnl_sigma_scale`、`portfolio_dd_sigma_scale`；<br>② 修復 `evaluate_batch_step()` 第 191 行回退倉位索引為 `pos_col = -int(self.agent.model.portfolio_dim)`（當 `portfolio_dim > 0`），防堵誤讀 `trailing_dd_z`。 |
| **項目 4** | [`Brain/PPO2/lib/engine.py:L82-L100,L202-L230,L324-L337,L514-L530,L743-L898`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py#L82-L100) | **In-Scope** | ① 嚴格讀取並綁定 YAML 新參數 `W3_DD_RATIO`、`W4_PROFIT_RUN_RATIO`、`PORTFOLIO_PNL_SIGMA_SCALE`、`PORTFOLIO_DD_SIGMA_SCALE`；<br>② `_resolve_symbol_portfolio_state()` 回傳完整 `PortfolioState` 物件；<br>③ `_extract_latest_obs()` 與 `_collect_symbol_observations()` 傳遞完整 `PortfolioState` 並保留 `pos = p_state.position` 供 `prev_positions` 死區／調倉濾波；<br>④ 全部 3 處 `PPO2Evaluator(...)` 與 1 處 `State_time_step(...)` 對齊傳參。 |
| **項目 5** | [`Brain/PPO2/lib/model.py:L291-L325`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L291-L325)、[`Brain/PPO2/lib/Agent.py:L11-L26`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py#L11-L26) | **In-Scope** | 將預設參數 `portfolio_dim: int = 1` 更新為 `3` 並同步更新 docstring（其餘網路層結構零更動，總參數精確為 `4,964,643`）。 |
| **項目 6** | [`configs/training/ppo_v2.yaml:L29-L95`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L29-L95) | **In-Scope** | ① `PORTFOLIO_DIM: 3`，新增 `PORTFOLIO_PNL_SIGMA_SCALE: 4.0`、`PORTFOLIO_DD_SIGMA_SCALE: 4.0`；<br>② 啟用 `W2` 延後餘弦退火：`ENABLE_DOWNSIDE_ANNEALING: true`、`8000 → 20000`、`0.0 → 0.008`、`W2_DOWNSIDE_RATIO: 0.008`；<br>③ 新增 `W3` 延後餘弦退火：`ENABLE_DD_ANNEALING: true`、`8000 → 20000`、`0.0 → 0.15`、`W3_DD_RATIO: 0.15`、`DD_SCHEDULE: "cosine"`；<br>④ 新增 `W4` 延後餘弦退火：`ENABLE_PROFIT_RUN_ANNEALING: true`、`8000 → 20000`、`0.0 → 0.15`、`W4_PROFIT_RUN_RATIO: 0.15`、`PROFIT_RUN_SCHEDULE: "cosine"`。 |
| **項目 7** | [`PPO2_rl_train.py:L120-L176,L268-L304,L575-L855`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L176) | **In-Scope** | ① `_prepare_annealers()` 新增 `self.dd_annealer` 與 `self.profit_run_annealer`；<br>② `_prepare_agent()` 新增斷言確認 `portfolio_encoder[0].in_features == int(self.cfg_training.PORTFOLIO_DIM)`；<br>③ `train()` 維護 `current_w3`/`last_w3` 與 `current_w4`/`last_w4` 並透過 `self.vec_env.set_dd_ratio()` / `set_profit_run_ratio()` 同步廣播；<br>④ 啟動橫幅、`[Ep #...]` 與 `[Iter #...]` 補上唯讀遙測 `Initial W3`/`W4`、`W3`/`W4`、`DDPen(100)`、`RunBon(100)`。 |
| **項目 8** | [`tests/diagnose_ppo2_feature_attribution.py:L94-L103,L258-L270,L328-L338`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py#L94-L103) | **In-Scope** | ① `get_state_feature_names(3)` 回傳 `market_names + ["position", "unrealized_pnl_z", "trailing_dd_z"]`；<br>② `State_time_step(...)` 補傳新參數；<br>③ 採樣時對 `position > 0` 之探針視窗以嚴格因果歷史窗口合成 `avg_entry_price` 與 `peak_close_price`，使離線歸因能真實量測 3 維帳戶通道重要性。 |
| **項目 9** | [`tests/test_ppo2_portfolio_pnl_dd.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_portfolio_pnl_dd.py)（新增） | **In-Scope** | 建立獨立驗證測試套件，完整覆蓋 3 維編碼數學不變性、因果零前視、Bit-for-Bit Parity、`W3`/`W4` 雙向獎懲與抗作弊性質、Evaluator 索引修復、6 組退火器里程碑與端到端管線。 |
| **項目 10** | [`Brain/Common/DataFeature.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py)、[`Brain/Common/env_components.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/env_components.py)、[`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py)、[`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/leaderboard.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/leaderboard.py)、[`Brain/PPO2/lib/statistics.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/statistics.py)、[`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py)、[`TradingSysteam.py`](file:///home/b0457812963/Mamba3RL/SynapseX/TradingSysteam.py)、`test_ppo2_env.py`（舊檔）、`Brain/DQN/*` | **Out-of-Scope** | **明確保留 100% 不更動**：不更動共用 13 維市場特徵、`Prices` 結構、`ScalarAnnealer` 實作、`RolloutBuffer`、排行榜公式、實盤主程式與舊版演算法。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **嚴格雙流解耦不變**：前 13 維市場量價序列獨占 `market_embedding -> Mamba2 -> temporal_pool`（對 3 維帳戶狀態梯度恆為嚴格 `0.0`）；後 3 維 `[position, unrealized_pnl_z, trailing_dd_z]` 僅於最後時間步經 `portfolio_encoder: Linear(3, 32) -> Tanh()` 晚融合至 800 維 `trunk_norm`。
  - **單一真相來源 (Single Source of Truth)**：因果 EWMA 方差與 3 維帳戶特徵壓縮邏輯集中於共用純函式，避免 `State_time_step` 與 `PPO2DataAdapter` 公式飄移。
  - **零回歸退化保證**：當 `w2 == 0.0`、`w3 == 0.0`、`w4 == 0.0`（含訓練前 `8000` 輪）時，單步獎勵嚴格退化為純 `weight_scale * w1 * current_p_return`。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不更動** `GAMMA: 0.99`、`GAE_LAMBDA: 0.95`、`DEADZONE_THRESHOLD: 0.03`、`REBALANCE_THRESHOLD: 0.05`、`ADV_NORM_STD_FLOOR: 0.50`、`ENT_COEF: 0.0002`、`LR` / `Comm` / `Slip` 退火排程（`2000 → 14000`）或任何 Mamba2 `SSM_CFG` 超參數。
  - **不恢復** 歷史 `trade_bar`（持倉 K 棒計數器），避免連續調倉無界漂移。
  - **不修改** `TradingSysteam.py` 實盤執行接線（實盤 `peak_close_price` 本地持久化保留至模型通過回測硬閘門後另案規格實作）。
  - **不回溯相容** 舊版 `PORTFOLIO_DIM = 1` checkpoint（如 `checkpoint_iter_53800.pt`）：本規格為新狀態空間架構，將從零開始訓練。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 實作共用因果波動率、3 維帳戶狀態與 `W3`/`W4` 雙向獎懲 ([`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py))**
  - [x] 新增模組級純函式 `compute_causal_ewma_var()`、`compute_causal_sigma()` 與 `encode_portfolio_features()`。
  - [x] 更新 `State_time_step.__init__()` 新增嚴格必填參數 `w3_dd_ratio`、`w4_profit_run_ratio`、`portfolio_pnl_sigma_scale`、`portfolio_dd_sigma_scale` 並加正有限值／非負斷言；新增 `set_dd_ratio()` 與 `set_profit_run_ratio()`。
  - [x] 更新 `State_time_step.getStateShape()` 回傳 `(self.bars_count, len(self.info_list) + 3)`；於 `__init__()` 與 `reset()` 初始化／歸零 `avg_entry_price`、`peak_close_price`、`trailing_dd`、`last_dd_penalty`、`last_profit_run_bonus`。
  - [x] 新增 `State_time_step.calculate_step_dd_penalty()`（$p_t \cdot f_{\text{dd}, t}^2 \cdot \max(0, \text{dd}_t - \text{dd}_{t-1})$）與 `State_time_step.calculate_step_profit_run_bonus()`（$p_t \cdot \max(0, f_{\text{pnl}, t}) \cdot \max(0, \ln(C_t / \max(P_{\text{entry}, t}, P_{\text{peak}, t-1})))$）。
  - [x] 更新 `State_time_step.step()`：維護 `avg_entry_price` 與 `peak_close_price`；以先驗 `sigma_prev` 計算 `downside_penalty`、`dd_penalty` 與 `profit_run_bonus` 後再推進 `_ewma_var`；組裝 4 項獎勵。
  - [x] 更新 `State_time_step.encode()` 將 3 維 `[pos, pnl_z, dd_z]` 寫入最後三欄。
  - [x] 更新 `BaseTradingEnv`（`info` 補上 `"dd_penalty"`、`"profit_run_bonus"`、`"trailing_dd"` 及 `set_dd_ratio()` / `set_profit_run_ratio()`）、`TrainingEnv`、`_subproc_worker` 與 `SubprocVecEnv`。
- [x] **步驟 2: 對齊資料轉接器、評估器與引擎 ([`Brain/PPO2/lib/data_adapter.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py))**
  - [x] 擴充 `PortfolioState(position=0.0, avg_entry_price=0.0, peak_close_price=0.0)` 與 `PPO2DataAdapter.resolve_portfolio_state()`。
  - [x] 更新 `PPO2DataAdapter.extract_latest_obs()` 使用共用 `compute_causal_sigma()` 與 `encode_portfolio_features()` 產出 `(bars_count, len(info_list) + 3)`。
  - [x] 更新 `PPO2Evaluator.__init__()`、`_make_state()` 傳遞 `w3_dd_ratio`、`w4_profit_run_ratio`、`portfolio_pnl_sigma_scale`、`portfolio_dd_sigma_scale`，並修復 `evaluate_batch_step()` 第 191 行回退倉位索引為 `-portfolio_dim`。
  - [x] 更新 `PPO2Engine` 嚴格綁定 YAML 新參數、改傳完整 `PortfolioState` 至 `_extract_latest_obs()`，並同步所有 `State_time_step` / `PPO2Evaluator` 呼叫端。
- [x] **步驟 3: 更新模型預設值、訓練設定與訓練主迴圈 ([`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)、[`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 將 `MambaContinuousActorCritic` 與 `PPO2Agent` 的預設 `portfolio_dim` 更新為 `3` 並更新 docstring。
  - [x] 更新 `configs/training/ppo_v2.yaml`：`PORTFOLIO_DIM: 3`、縮放常數 `4.0`、`W2`（`0 → 0.008`）、`W3`（`0 → 0.15`）與 `W4`（`0 → 0.15`）皆於 `8000 → 20000` 餘弦退火；維持 `GAMMA: 0.99` 不變。
  - [x] 更新 `PPO2._prepare_annealers()` 新增 `self.dd_annealer` 與 `self.profit_run_annealer`、`_prepare_agent()` 新增 `portfolio_encoder` 維度斷言、`train()` 動態廣播 `current_w3` / `current_w4` 並輸出 `W3`、`W4`、`DDPen(100)`、`RunBon(100)` 唯讀遙測。
- [x] **步驟 4: 對齊離線歸因工具與撰寫驗證測試 ([`tests/diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py)、[`tests/test_ppo2_portfolio_pnl_dd.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_portfolio_pnl_dd.py))**
  - [x] 更新 `get_state_feature_names()`、`State_time_step(...)` 建構與持倉探針視窗因果合成邏輯。
  - [x] 新增 `tests/test_ppo2_portfolio_pnl_dd.py` 並以 `/home/b0457812963/Mamba3RL/bin/python` 執行完整驗證。
- [x] **步驟 5: 代碼防禦與潔淨檢查 (Clean up & Defensiveness)**
  - [x] 檢查 `git diff` 確認無 Out-of-Scope 改動、無死碼或未驗證數值輸入，所有斷言與型別註解完整。

---

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)
```python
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
    pos = float(np.clip(position, 0.0, 1.0))
    if pos <= 0.0:
        return 0.0, 0.0, 0.0

    safe_close = max(float(prev_close), 1e-8)
    safe_sigma = max(float(sigma_prev), float(VOL_FLOOR))

    if avg_entry_price > 0.0:
        unrl_log_ret = float(np.log(safe_close / max(float(avg_entry_price), 1e-8)))
        pnl_z = float(np.tanh(unrl_log_ret / (float(pnl_sigma_scale) * safe_sigma)))
    else:
        pnl_z = 0.0

    if peak_close_price > 0.0:
        dd_log = max(0.0, float(np.log(max(float(peak_close_price), 1e-8) / safe_close)))
        dd_z = float(np.tanh(dd_log / (float(dd_sigma_scale) * safe_sigma)))
    else:
        dd_z = 0.0

    return pos, pnl_z, dd_z
```

在 `State_time_step` 內：
```python
    def getStateShape(self):
        return self.bars_count, len(self.info_list) + PORTFOLIO_FEATURE_DIM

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
        dd_depth = float(
            np.tanh(max(0.0, float(new_dd)) / (self.portfolio_dd_sigma_scale * safe_sigma))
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
        pnl_depth = float(
            np.tanh(max(0.0, unrl_log_ret) / (self.portfolio_pnl_sigma_scale * safe_sigma))
        )
        return float(target_pos * pnl_depth * delta_hwm)
```

在 `State_time_step.step()` 內（於取得先驗 `sigma_prev = self._current_sigma_prev()` 後、更新 `self._ewma_var` 之前）：
```python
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

        # ... advance self._ewma_var & self._prev_close ...

        reward = float(
            self.weights["weight_scale"] * self.weights["w1_step_return"] * current_p_return
            - self.weights["weight_scale"] * self.weights["w2_downside_ratio"] * downside_penalty
            - self.weights["weight_scale"] * self.weights["w3_dd_ratio"] * dd_penalty
            + self.weights["weight_scale"] * self.weights["w4_profit_run_ratio"] * profit_run_bonus
        )
```

#### 3.2.2 [`Brain/PPO2/lib/Evaluator.py:L186-L194`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L186-L194)
```python
        if prev_positions is not None:
            prev_pos = np.clip(
                np.asarray(prev_positions, dtype=np.float64).reshape(-1), 0.0, 1.0
            )
        elif getattr(self.agent.model, "portfolio_dim", 0) > 0:
            pos_col = -int(self.agent.model.portfolio_dim)
            prev_pos = np.clip(states_all[:, -1, pos_col].astype(np.float64), 0.0, 1.0)
        else:
            prev_pos = np.zeros(n_items, dtype=np.float64)
```

#### 3.2.3 [`configs/training/ppo_v2.yaml:L29-L95`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L29-L95)
```yaml
# Downside Risk Penalty Annealing / Curriculum Learning Configuration (Delayed)
ENABLE_DOWNSIDE_ANNEALING: true
DOWNSIDE_ANNEAL_START_ITER: 8000
DOWNSIDE_ANNEAL_END_ITER: 20000
W2_DOWNSIDE_START: 0.0
W2_DOWNSIDE_TARGET: 0.008
DOWNSIDE_SCHEDULE: "cosine"

# Quadratic-Depth Trailing Drawdown Penalty Annealing Configuration (Delayed)
ENABLE_DD_ANNEALING: true
DD_ANNEAL_START_ITER: 8000
DD_ANNEAL_END_ITER: 20000
W3_DD_START: 0.0
W3_DD_TARGET: 0.15
DD_SCHEDULE: "cosine"

# Profit-Run New-High Bonus Annealing Configuration (Delayed)
ENABLE_PROFIT_RUN_ANNEALING: true
PROFIT_RUN_ANNEAL_START_ITER: 8000
PROFIT_RUN_ANNEAL_END_ITER: 20000
W4_PROFIT_RUN_START: 0.0
W4_PROFIT_RUN_TARGET: 0.15
PROFIT_RUN_SCHEDULE: "cosine"
...
# Model Architecture (Mamba2 Continuous Actor-Critic)
HIDDEN_SIZE: 256
NLAYERS: 4
PORTFOLIO_DIM: 3
PORTFOLIO_PNL_SIGMA_SCALE: 4.0
PORTFOLIO_DD_SIGMA_SCALE: 4.0
...
# Environment Rebalance & Reward Parameters
DEADZONE_THRESHOLD: 0.03
REBALANCE_THRESHOLD: 0.05
W1_STEP_RETURN: 1.0
W2_DOWNSIDE_RATIO: 0.008
W3_DD_RATIO: 0.15
W4_PROFIT_RUN_RATIO: 0.15
DOWNSIDE_CLIP_SIGMA: 5.0
WEIGHT_SCALE: 100.0
```

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 執行新增的專責單元與整合測試套件（覆蓋 3 維狀態、W3/W4 雙向獎懲、抗賭博驗證、因果零前視、Bit-for-Bit Parity、Evaluator 索引、6 組退火器與網路解耦）:
/home/b0457812963/Mamba3RL/bin/python -m unittest -v tests/test_ppo2_portfolio_pnl_dd.py

# 2. 端到端驗證 PPO2Engine 建構、3 維模型參數量 (4,964,643)、6 組退火器精確里程碑與離線歸因載入相容性:
/home/b0457812963/Mamba3RL/bin/python - <<'EOF'
import os, tempfile, torch
from omegaconf import OmegaConf
from Brain.PPO2.lib.engine import PPO2Engine
from PPO2_rl_train import PPO2
from tests.diagnose_ppo2_feature_attribution import load_model_from_checkpoint, get_state_feature_names

cfg = OmegaConf.load("configs/training/ppo_v2.yaml")
assert int(cfg.PORTFOLIO_DIM) == 3
assert float(cfg.GAMMA) == 0.99
assert get_state_feature_names(3)[-3:] == ["position", "unrealized_pnl_z", "trailing_dd_z"]

engine = PPO2Engine(formal=False, config="configs/training/ppo_v2.yaml")
agent = engine.build_agent()
n_params = sum(p.numel() for p in agent.model.parameters() if p.requires_grad)
assert n_params == 4964643, f"Expected 4964643 params, got {n_params}"
assert agent.model.market_dim == 13 and agent.model.portfolio_dim == 3
assert agent.model.portfolio_encoder[0].in_features == 3

# Verify W2 / W3 / W4 annealers exact milestones
ppo = object.__new__(PPO2)
ppo.cfg_training = cfg
ppo._prepare_annealers()
for it, exp_w2, exp_w3, exp_w4 in [
    (0, 0.0, 0.0, 0.0),
    (8000, 0.0, 0.0, 0.0),
    (14000, 0.004, 0.075, 0.075),
    (20000, 0.008, 0.15, 0.15),
    (30000, 0.008, 0.15, 0.15),
]:
    assert abs(ppo.downside_annealer.compute(it) - exp_w2) < 1e-12
    assert abs(ppo.dd_annealer.compute(it) - exp_w3) < 1e-12
    assert abs(ppo.profit_run_annealer.compute(it) - exp_w4) < 1e-12

with tempfile.TemporaryDirectory() as tmpdir:
    ckpt = os.path.join(tmpdir, "ckpt_3d.pt")
    torch.save({"iteration": 0, "total_steps": 0, "model_state_dict": agent.model.state_dict()}, ckpt)
    loaded, meta = load_model_from_checkpoint(ckpt, cfg, engine.device)
    assert meta["portfolio_dim"] == 3 and meta["d_model"] == 16 and meta["n_parameters"] == 4964643
print("E2E INTEGRATION CHECK OK:", {"n_params": n_params, "d_model": meta["d_model"]})
EOF
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. 功能與數學正確性 (Functional & Mathematical Correctness)**:
  - [x] `State_time_step.getStateShape() == (300, 16)`；空手時最後 3 欄嚴格為 `[0.0, 0.0, 0.0]`。
  - [x] 進場與加倉正確計算加權平均成本 `avg_entry_price`；減倉維持 `avg_entry_price` 不變；清倉歸零嚴格重置 `avg_entry_price = 0.0`、`peak_close_price = 0.0`、`trailing_dd = 0.0`。
  - [x] 獲利創收盤新高時 `unrealized_pnl_z > 0`、`trailing_dd_z == 0.0`、`dd_penalty == 0.0`、`profit_run_bonus > 0.0`。
  - [x] 虧損反彈未過成本價或震盪未過前高時 `profit_run_bonus == 0.0`（杜絕刷分）；深套續跌時 `dd_penalty > 0` 且採平方深度 $f_{\text{dd}}^2$ 單調加重；清倉停損當步 `dd_penalty == 0.0` 且 `profit_run_bonus == 0.0`。
  - [x] 跨幣種尺度不變性：價格／波動同比例縮放（例如 BTC `0.35%` vs 山寨幣 `1.4%`）產生完全一致的 `unrealized_pnl_z` 與 `trailing_dd_z`。
  - [x] 抗作弊蒙地卡羅檢定：在 `W2=0.008, W3=0.15, W4=0.15` 下，零 Alpha 隨機漫步（`σ=1%, 3%`）期望總獎勵嚴格為負，真實多頭續抱獎勵嚴格高於反覆止盈重買。
- [x] **2. 因果性、邊界條件與索引安全 (Causality, Edge Cases & Indexing)**:
  - [x] 篡改第 `offset` 根未來收盤價，對第 `offset` 步前的 `encode()` 輸出影響嚴格為 `0.0`（零前視偏差）。
  - [x] 極端漲跌（`-90%` / `+500%`）下 `unrealized_pnl_z` 嚴格落於 `(-1.0, 1.0)`、`trailing_dd_z` 嚴格落於 `[0.0, 1.0)` 且全數有限無 `NaN/Inf`。
  - [x] `State_time_step.encode()` 與 `PPO2DataAdapter.extract_latest_obs()` 在同視窗暖機下輸出誤差嚴格為 `0.0`（Bit-for-Bit Parity）。
  - [x] `PPO2Evaluator.evaluate_batch_step(prev_positions=None)` 精確從索引 `-3` 讀取 `position`，不受 `trailing_dd_z`（索引 `-1`）干擾。
- [x] **3. 網路解耦與端到端驗證 (Decoupling & Runtime Verification)**:
  - [x] 驗證 `states[:, :-1, 13:16]` 梯度嚴格為 `0.0`（3 維帳戶狀態零洩漏入 Mamba2），且 `states[:, -1, 13:16]` 對 `mu` 與 `V(s)` 均具非零有效梯度；總參數量精確為 `4,964,643`。
  - [x] `SubprocVecEnv` 成功廣播 `set_downside_ratio`、`set_dd_ratio` 與 `set_profit_run_ratio`；`PPO2` 6 組退火器里程碑精確吻合；`GAMMA == 0.99` 零改動；`diagnose_ppo2_feature_attribution.py` 無錯誤載入並正確命名 16 維特徵。
