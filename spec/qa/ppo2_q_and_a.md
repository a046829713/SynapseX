# Q&A 技術問答紀錄 (Specification Q&A): PPO2 訓練診斷、分析工具與量化強化學習術語

- **類別 (Category)**: `qa`（技術問答與知識庫規格）
- **文件路徑 (Path)**: [`spec/qa/ppo2_q_and_a.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/qa/ppo2_q_and_a.md)
- **狀態 (Status)**: `Active (持續累積)`
- **最後更新 (Last Updated)**: `2026-12-13`

---

## 📋 問題目錄 (Index)

1. [Q1：為什麼取得訓練軌跡與鎖死診斷時，不需要花費大量時間把所有商品都算完？](#q1為什麼取得訓練軌跡與鎖死診斷時不需要花費大量時間把所有商品都算完)
2. [Q2：這些分析使用了哪些函數，以及動用了專案內的哪些既有程式碼？](#q2這些分析使用了哪些函數以及動用了專案內的哪些既有程式碼)
3. [Q3：`IS`、`OOS` 以及報告中常見的量化／RL 術語分別是什麼意思？](#q3isoos-以及報告中常見的量化rl-術語分別是什麼意思)
4. [Q4：Mini-batch Advantage Normalization 如何在死區引發 277× 梯度失衡並把 `log_std` 打死？（完整數學推導與反事實實證）](#q4mini-batch-advantage-normalization-如何在死區引發-277-梯度失衡並把-log_std-打死完整數學推導與反事實實證)
5. [Q5：`compute_gae` 為什麼用 `delta` 反向遞迴來算優勢函數，而不是直接減去 `reward.mean()`？](#q5compute_gae-為什麼用-delta-反向遞迴來算優勢函數而不是直接減去-rewardmean)

---

## Q1：為什麼取得訓練軌跡與鎖死診斷時，不需要花費大量時間把所有商品都算完？

### 簡短結論
完整正式回測（[`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py)）追求的是**「全市場、全時段的精確統計檢定」**（197 檔 × 約 4,500 根 K 棒 × 45 顆 checkpoint ≈ 4,000 萬次單幣步進），因此耗時很長；而我做的是**「問題根因快速診斷（快篩探針）」**，透過 **4 層計算降維** 把計算量壓縮了 **400 倍以上**，讓整個定位分析在幾十秒內完成。

### 具體採用的 4 種加速策略

| 策略 | 診斷目的 | 實際作法 | 耗時與加速倍率 |
| :--- | :--- | :--- | :--- |
| **1. 單步橫截面靜態探針（Static Probe）** | 找出哪個 iteration 開始鎖死（`mu`、`log_std`、開倉率、`V(s)`、`portfolio_encoder` 幾何） | 從 4 檔商品隨機抽取 96 個 `(300, 14)` 市場視窗固定成同一批張量，將最後一欄 `position` 手動設為 `0.0 / 0.5 / 1.0`，每個 checkpoint **只需做 1 次 GPU 前向推論**（不需跑 4,500 步逐根回測）。 | **~15 秒** 掃完 24 顆 checkpoint（省下數千倍步數） |
| **2. 跳點採樣 + 子樣本 + 單回合視窗回測** | 觀察策略在不同訓練階段的真實毛利、摩擦成本、淨利、換手與 MDD 演變 | ① Checkpoint 跳點挑選 7 顆關鍵點（`1000, 2000, 3000, 4200, 5400, 6000, 6600`，少 **6.4×**）；<br>② 隨機抽取 `11 檔 IS + 12 檔 OOS` 共 23 檔塞進單一 GPU batch（`eval_batch_size=24`，少 **8.5×**）；<br>③ 每檔僅測 `512 根 30m K 棒`（對齊訓練時的 `EPISODE_STEPS: 512`，少 **~9×**）。 | 每顆 checkpoint **~11 秒**，7 顆總計 **~85 秒**（總計算量縮小 **>400×**） |
| **3. 凍結骨幹、僅對葉節點微分的梯度解刨** | 實測 `mbAdvStd` 塌縮如何將 `dL_pi/dlogStd` 放大 585×、壓過熵保護達 277×～285× | 先以 `torch.no_grad()` 跑完 8 workers × 512 步 rollout 並快取所有 `mu`；算 PPO loss 對 `mu` 與 `log_std` 的梯度時**不需反向傳播穿透 4 層 Mamba2 骨幹**，就能精確得到與正式訓練 100% 相同的梯度數值，同時避免 RTX 2060 6GB OOM。 | **~25 秒** 測完 5 顆關鍵 checkpoint |
| **4. 輕量 CSV 統計與純 NumPy 蒙地卡羅模擬** | 驗證訓練／測試集多空漂移偏態、探索噪聲摩擦稅、退火曲線 | 讀 CSV 時只載入 `usecols=["Datetime", "Close"]`（完全不跑特徵工程與神經網路）；探索噪聲稅直接用 NumPy 向量化模擬 2,000 條 512 步軌跡。 | **2～6 秒**（純 CPU） |

### 重要邊界提醒（快篩 vs. 正式驗收）
> [!IMPORTANT]
> 快速抽樣探針的定位是**「除錯與根因定位」**（用來快速確認模型是否鎖死、為何鎖死、方向對不對），**不能取代正式全量回測**。
> - 抽樣 12 檔 × 512 根 K 棒的淨報酬會受該 10.7 天行情影響而有較大抽樣變異；
> - 真正要挑選上線模型、計算 197 檔跨多空週期的 `IQM IR 2x`、`Median MDD`、`DSR` 與 `CSCV PBO` 時，仍須執行完整版的 [`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py)。

---

## Q2：這些分析使用了哪些函數，以及動用了專案內的哪些既有程式碼？

所有診斷皆透過虛擬環境直譯器 `/home/b0457812963/Mamba3RL/bin/python` 以**純唯讀（Read-Only）**方式執行臨時指令（不修改專案任何 `.py` / `.yaml` 檔案、不改動硬碟上的 checkpoint），並**盡可能直接呼叫專案既有類別與函式**，確保數學口徑與正式訓練／回測 100% 一致。

### 1. 直接呼叫的專案既有程式碼清單

| 模組／類別／函式 | 專案檔案位置 | 在本次診斷中的用途 |
| :--- | :--- | :--- |
| **`configs/training/ppo_v2.yaml`** | [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) | 透過 `OmegaConf.load()` 讀取現行訓練超參數、退火參數、摩擦費率與 IS/OOS 日期切點。 |
| **`OriginalDataFeature`** (`get_train_net_work_data_by_path`, `cleanData`, `add_market_features`, `add_time_feature`, `load_relative`) | [`Brain/Common/DataFeature.py:L35-L257`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py#L35-L257) | 載入 `train_data` 與 `test_data` 並計算完全一致的 13 維因果波動率歸一化市場特徵與 `Prices` 結構。 |
| **`MambaContinuousActorCritic`** | [`Brain/PPO2/lib/model.py:L291-L452`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L291-L452) | 載入各 checkpoint 的 `model_state_dict`，前向計算 `mu, std, value`，並直接量測 `portfolio_encoder` 倉位嵌入距離、`fc_actor.6` / `fc_val.6` 權重與 `log_std` 的 Adam `optimizer_state_dict` 狀態。 |
| **`PPO2Agent`** (`get_action`, `_squash_action`, `_squashed_log_prob`, `_squashed_entropy`) | [`Brain/PPO2/lib/Agent.py:L11-L191`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py#L11-L191) | 執行確定性 (`stochastic=False`) 與隨機性 (`stochastic=True`) 動作採樣，並精確計算 Sigmoid Squashed-Gaussian 的對數機率與 16 點 Gauss-Hermite 有界熵梯度。 |
| **`State_time_step`** (`reset`, `encode`, `step`) | [`Brain/PPO2/lib/environment.py:L12-L276`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L12-L276) | 逐根執行與正式訓練 bit-for-bit 相同的死區 (`0.03`)、調倉門檻 (`0.05`)、手續費／滑價扣款、毛／淨對數報酬與獎勵計算，用於 `DET` vs `STO` 配對實測與 rollout 模擬。 |
| **`PPO2Evaluator`** (`evaluate_symbols`, `compute_symbol_metrics`) | [`Brain/PPO2/lib/Evaluator.py:L69-L494`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L69-L494) | 在 GPU 上一次平行推論 23 檔 IS/OOS 商品，並直接套用專案正式績效計算公式產出 `mean_exposure`、`cum_return_pct`、`bh_return_pct`、`max_drawdown_pct`、`sharpe`、`ir_1x`、`trade_count`、`daily_turnover`。 |
| **`RolloutBuffer`** (`store`, `compute_gae`) | [`Brain/PPO2/lib/experience.py:L12-L226`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py#L12-L226) | 以與 [`PPO2.train()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L589-L671) 相同的 `GAMMA=0.99`、`GAE_LAMBDA=0.95` 計算 GAE 優勢函數 `advantages`，用以量測真實的 `mbAdvStd`。 |
| **`ScalarAnnealer.compute()`** | [`Brain/PPO2/lib/annealing.py:L43-L60`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L43-L60) | 精確對照 `END_ITER=3000` 與 `END_ITER=14000` 在各迭代點的單邊／來回摩擦費率（bps）。 |
| **`SymbolQueue.compute_bar_weights()`** | [`PPO2_rl_train.py:L70-L90`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L70-L90) | 還原訓練時多商品加權輪詢佇列的實際抽樣機率，計算加權後的 512 步買進持有期望報酬（`-1.39%`）。 |

### 2. 臨時編寫的唯讀診斷邏輯（未寫入專案檔案）
除了呼叫上述專案類別外，我也以一次性 inline Python 腳本撰寫了四段小型探針邏輯：
1. **跨 Checkpoint 軌跡掃描迴圈**：批次載入 `Brain/PPO2/Meta/checkpoint_iter_*.pt`，對固定狀態在 `p=0` 與 `p=1` 下統計 `mu` 中位數／P90、`act>0.03` 開倉率、價值估值 `V(s)` 與遲滯差 `dMu(1-0)`。
2. **確定性 vs. 隨機性配對實驗 (`DET` vs `STO`)**：在完全相同的商品與起始時間點上，分別以 `stochastic=False` 和 `stochastic=True` 跑 512 步，直接量測探索噪聲額外造成的交易次數與手續費損耗。
3. **探索噪聲摩擦稅蒙地卡羅模擬**：直接複刻 [`State_time_step.step()`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L182-L204) 的死區與調倉規則，在恆定 `mu`（零交易意圖）下量化純高斯噪聲在 `2 / 5 / 10 bps` 的 512 步摩擦稅。
4. **PPO 梯度解刨腳本**：直接複刻 [`PPO2.update_ppo()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L371-L396) 的 mini-batch advantage normalization、clipped surrogate loss 與 entropy loss，透過 `torch.autograd.grad()` 分別拆解策略梯度 `dL_pi/dlogStd` 與熵保護梯度 `dL_ent/dlogStd`。

> [!TIP]
> 你的專案本身其實也已經內建兩支非常完整的離線唯讀診斷腳本，平時就能直接拿來檢查任意 checkpoint：
> - 特徵歸因與行為審計：[`tests/diagnose_ppo2_feature_attribution.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_feature_attribution.py)
> - 梯度與 Adam 二階動量審計：[`tests/diagnose_ppo2_gradients.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/diagnose_ppo2_gradients.py)

---

## Q3：`IS`、`OOS` 以及報告中常見的量化／RL 術語分別是什麼意思？

### 1. 最核心的時間切分術語：`IS` vs. `OOS`

| 術語 | 英文全名 | 中文意思 | 在本專案中的精確對應 | 白話解讀與判讀方式 |
| :--- | :--- | :--- | :--- | :--- |
| **`IS`** | **In-Sample** | **樣本內** | [`Brain/simulation/train_data/`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/simulation/train_data) 中時間 `<= TRAIN_END_DATE`（`2025-12-31 23:59:59`，[`ppo_v2.yaml:L7`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L7)）的 83 檔歷史資料 | **模型「寫過的考古題」**。訓練時 PPO 直接在這些資料上更新權重。IS 賺錢只代表模型有能力學進去；如果只看 IS，很容易把「死背歷史（過擬合）」誤判為好策略。 |
| **`OOS`** | **Out-of-Sample** | **樣本外** | [`Brain/simulation/test_data/`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/simulation/test_data) 中時間 `>= TEST_START_DATE`（`2026-01-01 00:00:00`，[`ppo_v2.yaml:L8`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L8)）的 197 檔資料（含訓練集沒見過的新幣種） | **模型「沒看過的正式大考」**。用來檢驗策略在真實未知行情下能不能賺錢。**IS 好 + OOS 差 = 過擬合**；**IS 好 + OOS 好 = 學到具泛化力的真實規律**。 |

---

### 2. 報告與專案日誌中常見的量化回測術語速查

| 術語 | 全名／定義 | 白話說明與意義 |
| :--- | :--- | :--- |
| **`bps`** | Basis Points（基點） | $1\text{ bps} = 0.01\% = 0.0001$。例如 `0.0005` 手續費 = `5 bps`；單邊手續費 `5 bps` + 滑價 `5 bps` = **單邊 `10 bps`（`0.10%`）**，一買一賣來回（Round-Trip, RT）共 **`20 bps`（`0.20%`）**。 |
| **`BH` (`BH%`)** | Buy & Hold（買進並持有） | 從頭到尾 100% 滿倉死抱不動的基準報酬率。用來對照策略到底是真的有選時能力，還是只是搭到大盤上漲的順風車。 |
| **`Exp`** | Mean Exposure（平均曝險／平均倉位） | 整段期間平均持倉比例（`0.00` = 全程空手，`1.00` = 全程滿倉，`0.35` = 平均持有 35% 資金部位）。 |
| **`MidPos` (`Mid%`)** | Mid-Position Ratio（中間倉位比例） | 倉位落在 `0.10 < pos < 0.90` 的 K 棒佔比。若接近 `0%` 代表策略只做全買／全賣（二元開關，Bang-Bang Control）；高於 `0%` 代表具備分批加減倉能力。 |
| **`Trd` / `Turn`** | Trades / Turnover（交易次數／換手率） | `Trd` 為實際觸發調倉（$|\Delta p_t| > 0$）的 K 棒數；`Turn` 為累積部位變動量 $\sum |\Delta p_t|$（例如從空手買到滿倉再賣光，`Turn = 2.0`）。 |
| **`Gross` / `Cost` / `Net`** | 毛報酬 / 摩擦成本 / 淨報酬 | `Gross` 為扣手續費前的純方向性損益；`Cost` 為手續費＋滑價總損耗；`Net` 為實際入袋的複利淨報酬（大約滿足 $\text{Net} \approx \text{Gross} - \text{Cost}$）。 |
| **`MDD`** | Maximum Drawdown（最大回撤） | 資金曲線從歷史最高峰跌落到隨後最低谷的最大百分比跌幅，衡量最慘會虧多少（[`ppo_v2.yaml:L89`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L89) 硬閘門 `MAX_MDD_GATE_PCT: 35.0%`）。 |
| **`Sharpe` / `Sortino`** | 夏普比率 / 索提諾比率 | 單位風險換得的年化報酬；`Sharpe` 分母用總波動率，`Sortino` 分母只算下行虧損波動率，越高代表風險調整後收益越佳。 |
| **`IR 1x` / `IR 2x`** | Information Ratio（1 倍／2 倍摩擦資訊比率） | 衡量相對於「同曝險買進持有（`mean_exposure * mkt_ret`）」的超額主動收益穩定度；`IR 2x` 是把摩擦費率強制乘以 2 倍做壓力測試，用來篩掉只能靠低摩擦偷渡的高頻策略（見 [`Evaluator.py:L400-L457`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py#L400-L457)）。 |
| **`IQM`** | Interquartile Mean（四分位均值） | 跨多檔商品排序後去掉最差 25% 與最好 25%、只取中間 50% 平均（見 [`statistics.py:L79-L96`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/statistics.py#L79-L96)），避免被單一妖幣暴漲拉高平均數。 |
| **`DSR` / `PBO`** | Deflated Sharpe Ratio / Probability of Backtest Overfitting | 防止「挑 45 顆 checkpoint 裡運氣最好那一顆」的統計檢定指標（見 [`statistics.py:L99-L216`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/statistics.py#L99-L216)）。`DSR` 越高越好，`PBO` 越低越好。 |

---

### 3. 本專案強化學習（PPO2）診斷術語速查

| 術語 | 意義與專案對應 |
| :--- | :--- |
| **`DET` vs. `STO`** | **Deterministic（確定性推論，`stochastic=False`）** vs. **Stochastic（隨機探索，`stochastic=True`）**。訓練收資料時用 `STO`（會在 `mu` 上加高斯噪聲以探索新動作）；回測與實盤推論時用 `DET`（直接取均值 `sigmoid(mu)`，不含隨機抖動）。 |
| **`mu`、`log_std`、`std`** | [`PPO2Agent`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py#L136-L144) 先在實數空間定義高斯分佈 $u \sim \mathcal{N}(\mu, \sigma^2)$（其中 $\sigma = \exp(\text{log\_std})$），再經 `sigmoid(u)` 壓縮成倉位 $a \in (0, 1)$。`mu` 越負越偏向空手，`mu` 越正越偏向滿倉；`std` 決定探索抖動幅度。 |
| **`Deadzone`（死區）** | [`DEADZONE_THRESHOLD: 0.03`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L78)，對應 $u_{\text{dz}} = \ln(0.03 / 0.97) \approx -3.476$。只要動作 $\le 0.03$ 就強制歸零空手，避免極微小碎單；但若 `mu` 掉到 `-5.6` 且 `std` 縮到 `0.22`，逃出死區變成 $+9.75\sigma$ 事件，就會鎖死。 |
| **`GAE` / `mbAdvStd`** | **Generalized Advantage Estimation（廣義優勢估計）** 衡量「這個動作比平常好多少」；`mbAdvStd` 是每個 mini-batch（256 筆樣本）內 `advantages` 的標準差。正常交易時約 `1.0`，鎖死邊緣驟降至 `0.0016`，導致除以 `std + 1e-8` 時將微小雜訊放大數百倍。 |
| **`ENT_COEF`** | **Entropy Coefficient（熵獎勵係數）**，在 PPO 目標函數中鼓勵策略維持一定隨機探索度、避免過早僵化。目前設 `0.0002`，在鎖死邊緣提供的回拉力僅 `-0.00020`，遠不敵被放大的懲罰梯度。 |
| **`Checkpoint`** | 訓練過程中每隔 `CHECKPOINT_EVERY_ITER: 200` 次迭代存下來的模型與優化器快照（`.pt` 檔，存於 `saves/` 或 `Brain/PPO2/Meta/`）。 |

---

## Q4：Mini-batch Advantage Normalization 如何在死區引發 277× 梯度失衡並把 `log_std` 打死？（完整數學推導與反事實實證）

### 1. 先釐清前文兩個容易混淆的倍數（精確定義）
在深入推導前，先將前一次報告中提到的兩個數字嚴格區分開來，避免誤解：
1. **Advantage Normalization 的「縮放放大倍數」（約 585× ～ 765×）**：
   - 在健康交易期（`Iter 4800`），一個 mini-batch 的優勢標準差 `adv.std()` 約為 **`1.2164`**；
   - 在進入死區邊緣後（`Iter 6600`），因 99.7% 步數都在空手、`reward = 0`，`adv.std()` 萎縮至 **`0.00159`**（比健康期縮小 **765 倍**）；
   - [`PPO2_rl_train.py:L371-L373`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L371-L373) 直接除以 `adv.std() + 1e-8`，導致原本僅 `+0.000097` 的微小原始梯度被**硬生生放大 585 倍**，變成 **`+0.05677`**。
2. **「277 倍（不同洗牌為 284.6 倍）」的真實定義**：
   - 這是「**被標準化放大後的策略懲罰梯度**（`dL_pi/dlogStd ≈ +0.05544 ~ +0.05677`，把 `log_std` 往下砸）」與「**熵獎勵保護梯度**（`dL_ent/dlogStd = -0.00020`，把 `log_std` 往上拉）」的**力量對比倍數**（$0.05544 / 0.00020 = 277.2\times$；不同 mini-batch 洗牌下實測為 $0.05677 / 0.00020 = 284.6\times$）。
   - 換句話說：**如果不做無下限的除法縮放，原始策略梯度（`+0.000097`）其實只有熵保護力（`-0.00020`）的 `0.5×`，原本根本打不死 `log_std`！** 是 Advantage Normalization 的分母塌縮，把原本安全無害的 `0.5×` 吹脹成致命的 **`284.6×`**。

---

### 2. 一步一步的數學推導（為什麼偶發逃逸一定會猛砍 `log_std`？）

#### 步驟 A：問題程式碼位置
在 [`PPO2.update_ppo()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L370-L396) 中：
```python
# Mini-batch Advantage Normalization (OpenAI Baselines / CleanRL Detail #7)
mb_advantages = (advantages_b - advantages_b.mean()) / (
    advantages_b.std() + 1e-8
)
...
policy_loss = -torch.min(surr1, surr2).mean()
entropy_loss = -entropy.mean()
total_loss = policy_loss + vf_coef * value_loss + ent_coef * entropy_loss
```
原本加 Advantage Normalization 是為了讓不同回合尺度的梯度維持穩定（讓標準差固定為 `1.0`）。在一般 RL 任務中（例如機器人走路），每個時間步都有非零獎勵，所以 `advantages_b.std()` 永遠維持在 $O(1)$；**但在帶死區的金融交易環境中，「完全空手」會讓整個 batch 的獎勵幾乎全為 0，破壞了這個前提。**

#### 步驟 B：單次死區逃逸為什麼會同時滿足「$A_i < 0$」與「$z_i^2 - 1 \gg 0$」？
在 [`PPO2Agent`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py#L100-L114) 中，動作由潛在高斯分佈 $u_i \sim \mathcal{N}(\mu_i, \sigma^2)$（其中 $\sigma = e^{\text{log\_std}}$）經 Sigmoid 壓縮而來，其精確對數機率密度為：
$$\log \pi(a_i \mid s_i) = \log \mathcal{N}(u_i; \mu_i, \sigma^2) + \text{softplus}(u_i) + \text{softplus}(-u_i) - \log(\text{scale})$$
注意後方 Jacobian 項 $\text{softplus}(u_i) + \text{softplus}(-u_i)$ **只與已抽出的 $u_i$ 有關，不含 $\sigma$**。因此對 `log_std` 偏微分時 Jacobian 項導數恆為 0，精確得到高斯 Score Function：
$$\frac{\partial \log \pi(a_i \mid s_i)}{\partial \log \sigma} = \frac{(u_i - \mu_i)^2}{\sigma^2} - 1 = z_i^2 - 1, \quad \text{其中 } z_i \equiv \frac{u_i - \mu_i}{\sigma}$$
進而得到 PPO 策略損失（在初始 `ratio = 1` 時）對 `log_std` 的精確解析梯度：
$$\frac{\partial \mathcal{L}_{\pi}}{\partial \log \sigma} = -\frac{1}{B} \sum_{i=1}^{B} \hat{A}_i \cdot (z_i^2 - 1)$$

現在看死區（`DEADZONE_THRESHOLD = 0.03` $\Leftrightarrow u_{\text{dz}} = \ln(0.03/0.97) = -3.476$）裡會發生什麼事：
1. **逃逸只能發生在極端上尾端（$z_i \gg 1$）**：
   當模型已經偏向空手（$\mu \approx -5.0 \sim -5.5$、$\sigma \approx 0.62 \sim 0.74$），平時抽到的 $u$ 都小於 $-3.476$（`pos = 0`、`reward = 0`）。偶爾某一步運氣好抽到 $z_i \approx +2.4 \sim +2.8$ 才勉強越過 $-3.476$，開出極小倉位 `pos ≈ 0.031`。此時它的權重 $z_i^2 - 1$ 是一個**很大的正數（`+4.6 ~ +7.0`）**。
2. **逃逸幾乎必虧（$A_i < 0$）**：
   逃出死區當下先付單邊 `10 bps` 摩擦，而下一根 K 棒的 $\mu$ 依然在 `-5.0` 附近，幾乎必回到死區強制平倉再付 `10 bps` 摩擦，因此這次試探幾乎必然得到負優勢 $A_i < 0$。
3. **負負得正 $\Rightarrow$ 強烈正梯度把 `log_std` 往下砸**：
   將 $\hat{A}_i < 0$ 與 $(z_i^2 - 1) > 0$ 代入梯度公式：
   $$-\hat{A}_i \cdot (z_i^2 - 1) = -(\text{負數}) \times (\text{大正數}) = \mathbf{+\text{大正數}}$$
   因為梯度下降是 $\log \sigma \leftarrow \log \sigma - \text{lr} \cdot \frac{\partial \mathcal{L}}{\partial \log \sigma}$，**正梯度就是把 `log_std` 往下砍**！直覺解釋就是 PPO 看到「只要動作離均值太遠（$z^2 \gg 1$）就虧錢」，於是懲罰探索方差 $\sigma$。

#### 步驟 C：為什麼「除以 `adv.std() + 1e-8`」會把微小虧損放大成無限毒藥？
假設一個大小為 $B = 256$ 的 mini-batch 中，有 $255$ 筆待在死區內（$A = 0$），只有 $k = 1$ 筆逃出死區虧了極微小的 $-\varepsilon$（無論 $\varepsilon$ 是 `1.0` 還是 `0.0001`！）：
- 樣本均值：$\bar{A} = -\frac{\varepsilon}{B}$
- 樣本標準差：$\text{std}(A) = \frac{\varepsilon}{B}\sqrt{B - 1}$
- **標準化後的逃逸樣本優勢**（**$\varepsilon$ 在分子與分母完全約掉！**）：
  $$\hat{A}_{\text{escape}} = \frac{-\varepsilon - (-\varepsilon / B)}{\frac{\varepsilon}{B}\sqrt{B - 1}} = -\sqrt{B - 1} = -\sqrt{255} \approx \mathbf{-15.97}$$

> [!WARNING]
> **關鍵直覺**：因為分子分母的 $\varepsilon$ 完全消掉了，無論逃逸試探虧的是 `-10%` 還是微不足道的 **`-0.01%`**，無下限的 Advantage Normalization 都會把它**強制放大成同樣致命的 `-16σ` 處決訊號**！越接近全空手，逃逸筆數 $k$ 越少、`adv.std()` 越小，單一逃逸樣本被放大的倍數反而越恐怖！

---

### 3. 在你的真實 Checkpoint 上抓出的逐筆證據（`Iter 6200` & `Iter 6600`）

以下為直接載入 [`Brain/PPO2/Meta/checkpoint_iter_6200.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_6200.pt) 與 [`Brain/PPO2/Meta/checkpoint_iter_6600.pt`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/Meta/checkpoint_iter_6600.pt) 執行 1,536 步真實訓練環境模擬後，**真實發生的逃逸樣本明細**：

- **`Iter 6200`（`std = 0.741`，1,536 步僅 2 筆交易：1 進 1 出）**：
  - 進場（`idx=749`）：`mu = -5.511`，抽到 **`u = -3.411`** $\Rightarrow$ `pos = 0.0319`（剛好比死區 `0.03` 多 `0.0019`），**`z = +2.83`**、**`z² - 1 = +7.02`**，`reward = -0.06463`（僅 `-0.065%` 虧損），`raw_adv = -0.06253`。
  - 下一根強制平倉（`idx=752`）：`mu = -5.424`，抽到 `u = -5.008` $\Rightarrow$ `pos = 0.0000`，再付平倉摩擦 `reward = -0.00319`。
  - 全體原始梯度貢獻：`raw sum(-A*(z^2-1))/N = +0.000186`（其中光這 2 筆逃逸樣本就貢獻 `+0.000286`，完全主導方向）。
- **`Iter 6600`（`std = 0.622`，1,536 步僅 4 筆交易：2 進 2 出）**：
  - 第 1 次進場（`idx=6`）：`mu = -4.966`，抽到 **`u = -3.384`** $\Rightarrow$ `pos = 0.0328`，**`z = +2.54`**、**`z² - 1 = +5.47`**，`reward = -0.01369`（僅 `-0.014%` 虧損），`raw_adv = -0.01437`；下一根平倉再扣 `-0.00268`。
  - 第 2 次進場（`idx=612`）：`mu = -4.929`，抽到 **`u = -3.457`** $\Rightarrow$ `pos = 0.0306`，**`z = +2.37`**、**`z² - 1 = +4.61`**，`raw_adv = -0.00128`；下一根平倉扣 `-0.00389`。
  - 全體原始梯度貢獻僅 **`+0.000075`**（其中逃逸樣本佔 `+0.000054`，即 **72%**）。

---

### 4. 反事實實證（Counterfactual Proof）：只要加上 `std_floor` 會發生什麼事？

在同一批 rollout 與同一組 256-sample mini-batch 洗牌下，把 [`PPO2_rl_train.py:L371-L373`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L371-L373) 的分母從 `adv.std() + 1e-8` 改為 `max(adv.std(), floor)`，對比健康期（`Iter 4800`）與鎖死期（`Iter 6200` / `6600`）的真實梯度變化：

#### (a) 健康交易期：`Iter 4800`（`Pos>0 = 54.4%`, `Traded = 359`, `raw_adv.std = 1.2165`）
| 標準化模式 | `mean(denom)` | `dL_pi/dlogStd` | `dL_pi/dmu` | 策略 / 熵 (`ENT=2e-4`) | 結論 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **現行 (`eps=1e-8`)** | `1.21643` | `-0.003074` | `+0.00735` | `15.9×` | 正常學習 |
| **`floor = 0.25`** | `1.21643` | `-0.003074` | `+0.00735` | `15.9×` | **100% 零干擾** |
| **`floor = 0.50`** | `1.21643` | `-0.003074` | `+0.00735` | `15.9×` | **100% 零干擾** |

#### (b) 死區鎖死期：`Iter 6600`（`Pos>0 = 0.13%`, `Traded = 4`, `raw_adv.std = 0.00159`）
| 標準化模式 | `mean(denom)` | `dL_pi/dlogStd` | `dL_pi/dmu` | `\|pi\| / \|ent@2e-4\|` | `\|pi\| / \|ent@2e-3\|` | 結果判定 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **現行 (`eps=1e-8`)** | **`0.00159`** | **`+0.056769`** | **`+0.04991`** | **`284.6×`** | **`28.5×`** | **必鎖死（就算熵加大 10× 仍輸 28.5×！）** |
| `floor = 0.10` | `0.10000` | `+0.000974` | `+0.00081` | `4.9×` | `0.5×` | 懲罰暴降 58×；配 `ENT=2e-3` 熵勝出 |
| **`floor = 0.25`** | `0.25000` | **`+0.000390`** | **`+0.00032`** | `2.0×` | **`0.2×`** | **懲罰暴降 145×；配 `ENT=2e-3` 熵反超 5×** |
| **`floor = 0.50`** | `0.50000` | **`+0.000195`** | **`+0.00016`** | **`1.0×`** | **`0.1×`** | **懲罰暴降 291×；連舊 `ENT=2e-4` 都打平** |
| 不做標準化 (`raw A`) | `1.00000` | `+0.000097` | `+0.00008` | `0.5×` | `0.05×` | 原始微弱梯度（被現行機制放大了 **585×**） |

### 5. 這個論證帶出的 2 個關鍵工程結論
1. **光調高 `ENT_COEF` 無法根治鎖死**：見上表第一列——在沒有 `std_floor` 的情況下，就算把 `ENT_COEF` 拉高 10 倍到 `0.0020`，`Iter 6600` 的策略懲罰梯度仍壓過熵保護 **`28.5×`**（因為只要 `adv.std()` 繼續趨近 0，分母就會把懲罰無限放大）。
2. **`std_floor`（例如 `0.25 ~ 0.50`）是「零副作用」的精準止血開關**：在正常活躍交易期（`adv.std ≈ 1.0 ~ 1.2`），`max(adv.std(), floor)` 完全等於原本的 `adv.std()`（對健康梯度 **0% 干擾**）；唯有在模型滑入空手死區、`adv.std()` 異常萎縮時才會自動啟動，把 585× 的異常放大截斷，讓 `ENT_COEF` 得以把 `mu` 與 `log_std` 拉回活躍交易區間。

---

## Q5：`compute_gae` 為什麼用 `delta` 反向遞迴來算優勢函數，而不是直接減去 `reward.mean()`？

對應程式碼：[`Brain/PPO2/lib/experience.py:L74-L127`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py#L74-L127)

### 1. 先釐清：「減去 `reward.mean()`」跟「真正的優勢函數 $A(s, a)$」差在哪？

你在印象中記到的「減去均值」，其實來自兩種常見但不同的場景：
1. **最原始的 Policy Gradient（REINFORCE + 常數基準線）**：直接把整批軌跡的累積回報減掉平均 $G_t - \text{mean}(G)$（或單步 $r_t - \text{mean}(r)$），當作最簡陋的「有沒有比平均好」指標（沒有 Critic 網路時會這樣做，例如近年 LLM 的 GRPO 也是類似群組去均值思維）。
2. **PPO 訓練迴圈後段的 Advantage Normalization**：在 [`PPO2_rl_train.py:L371-L373`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L371-L373) 中確實有 `(advantages_b - advantages_b.mean()) / (advantages_b.std() + 1e-8)`，但那是**已經算完 GAE 優勢之後**再做的數值標準化，減的是 `advantages` 的均值，**不是**拿來取代 `compute_gae` 裡的 $V(s_t)$！

#### 為什麼在金融交易中「直接減 `reward.mean()`」行不通？
舉一個交易直覺例子就能看懂（假設全場平均單步報酬 `reward.mean() = 0%`）：
- **情境 A（主升段大噴發 $s_A$）**：市場大漲 `+5%`，只要正常持倉就能賺 `+5%`；結果智能體提早賣飛只賺 `+2%`（其實操作**很差**，少賺 3%）。
  - 用 `reward - reward.mean()`：$+2\% - 0\% = \mathbf{+2\% > 0}$（**誤判為好動作並給予獎勵！**）
- **情境 B（黑天鵝崩盤 $s_B$）**：市場急殺 `-8%`，滿倉會重傷；結果智能體果斷砍倉只虧 `-0.5%`（其實操作**神準**）。
  - 用 `reward - reward.mean()`：$-0.5\% - 0\% = \mathbf{-0.5\% < 0}$（**誤判為壞動作並給予懲罰！**）

因為 `reward.mean()` 是**與盤面狀態無關的常數**，無法區分「行情好壞」與「操作好壞」。因此 Actor-Critic 演算法（如 PPO）採用**條件於當前狀態 $s_t$ 的基準線 $V(s_t)$**，這才是優勢函數的嚴格數學定義：
$$A^\pi(s_t, a_t) \equiv Q^\pi(s_t, a_t) - V^\pi(s_t)$$
- $Q^\pi(s_t, a_t)$：在盤面 $s_t$ 下，**執行動作 $a_t$ 後**的期望累積折現報酬；
- $V^\pi(s_t)$：在盤面 $s_t$ 下，**按平常策略平均能拿到的**期望累積折現報酬（由 Critic 頭 [`fc_val`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L400-L408) 預測）。
- 套回上面例子：
  - 情境 A（$V(s_A) = +5\%$）：$A = +2\% - 5\% = \mathbf{-3\%}$（正確懲罰賣飛）；
  - 情境 B（$V(s_B) = -4\%$）：$A = -0.5\% - (-4\%) = \mathbf{+3.5\%}$（正確獎勵逃命）。

---

### 2. 逐行拆解 `compute_gae` 的公式從何而來？

在 [`Brain/PPO2/lib/experience.py:L107-L118`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py#L107-L118) 中，核心只有三步：
```python
for step in reversed(range(T)):
    next_val = last_val if step == T - 1 else values[step + 1]
    next_non_terminal = 1.0 - dones[step]
    delta = (
        rewards[step]
        + self.gamma * next_val * next_non_terminal
        - values[step]
    )
    last_gae = delta + self.gamma * self.lam * next_non_terminal * last_gae
    advantages[step] = last_gae

returns = advantages + values
```

#### 第 1 步：`delta` 是什麼？——「單步 TD 驚喜值（1-step Advantage）」
$$\delta_t = \underbrace{r_t + \gamma V(s_{t+1})(1 - d_t)}_{\text{用 1 步真實獎勵 + 下一步估值來估計 } Q(s_t, a_t)} - V(s_t)$$
- 意義：執行動作 $a_t$ 拿到實際單步獎勵 $r_t$、走到新盤面 $s_{t+1}$ 後，**「實際結果 + 未來預期」比「動作前原本預期 $V(s_t)$」多出來的驚喜值**。
- `next_non_terminal = 1.0 - dones[step]`：當這一步回合結束（`done = True`）時，下一步會換新幣種／新起點，必須把折扣乘上 `0` 切斷鏈條，避免跨回合污染。
  > 註：如果是 512 步滿額截斷（`truncated=True`、`terminated=False`），[`PPO2_rl_train.py:L570-L586`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L570-L586) 已先將 $\gamma V(s_{\text{trunc}})$ 補加進 `stored_rewards`，讓第 512 步不會被誤當作市場歸零終點。

#### 第 2 步：為什麼不能只用 $\delta_t$，也不能直接把全部未來加起來？（Bias–Variance 權衡）
只看 1 步還是看滿 512 步，各有極端缺陷：

| 估計方式 | 對應公式 | 優點 | 在金融交易中的缺點 |
| :--- | :--- | :--- | :--- |
| **只看 1 步（TD(0), $\lambda=0$）** | $\hat{A}_t^{(1)} = \delta_t$ | **方差極低**（只受單根 K 棒雜訊影響） | **偏差高、短視**：剛進場扣完 10 bps 手續費時 $r_t < 0$，若 Critic 還不夠準，會看不到 10 根後的波段漲幅而誤罰進場。 |
| **看完整回合（Monte Carlo, $\lambda=1$）** | $\hat{A}_t^{(\infty)} = \sum_{l=0}^{\infty} \gamma^l \delta_{t+l} = G_t - V(s_t)$ | **零偏差**（完全看真實總損益） | **方差爆炸**：把 300 根 K 棒後的隨機大跌也算在當下這筆動作頭上，噪聲太大導致收斂極慢。 |

> **小證明（為什麼 $\lambda=1$ 時 $\sum \gamma^l \delta_{t+l}$ 會變成 $G_t - V(s_t)$？）**：
> 把前三項展開就會發現相鄰的 $V$ 發生**裂項相消（Telescoping Sum）**：
> $$\begin{aligned}
> \delta_t + \gamma \delta_{t+1} + \gamma^2 \delta_{t+2} + \cdots
> &= \big(r_t + \cancel{\gamma V(s_{t+1})} - V(s_t)\big) + \big(\gamma r_{t+1} + \cancel{\gamma^2 V(s_{t+2})} - \cancel{\gamma V(s_{t+1})}\big) + \cdots \\
> &= \underbrace{(r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots)}_{G_t\text{（真實折現累積報酬）}} - V(s_t)
> \end{aligned}$$

#### 第 3 步：GAE 的核心公式——把 1 步、2 步、…、$\infty$ 步做指數平滑平均
GAE（Generalized Advantage Estimation, Schulman et al., 2015）引進平滑參數 $\lambda \in [0, 1]$，把所有步長（1 步、2 步、3 步…）的優勢估計按 $(1-\lambda)\lambda^{k-1}$ 加權平均，化簡後得到極其簡潔的指數加權和：
$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l} = \delta_t + (\gamma\lambda)\delta_{t+1} + (\gamma\lambda)^2 \delta_{t+2} + \cdots$$
為了用 $O(T)$ 一次掃描算完，把這條級數改寫成**由後往前（`reversed(range(T))`）的遞迴式**，就正是程式碼第 115 行：
$$\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$$

- **代入你專案的實際超參數**（[`configs/training/ppo_v2.yaml:L55-L56`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L55-L56)：`GAMMA = 0.99`、`GAE_LAMBDA = 0.95`）：
  - 每往後看 1 根 K 棒的權重衰減率為 $\gamma\lambda = 0.99 \times 0.95 = 0.9405$；
  - 有效信用分配視窗（Effective Horizon）約為 $\frac{1}{1 - 0.9405} \approx \mathbf{16.8\text{ 根 30m K 棒（約 8.4 小時）}}$，半衰期約 11 根 K 棒（5.5 小時）。
  - 效果：既能讓模型「忍過進場當下的手續費，看到後面幾小時的真實波段獲利」，又會自動衰減掉數天後與當下決策無關的隨機噪音。

#### 第 4 步：最後一行 `returns = advantages + values`（第 118 行）做什麼用？
既然 $\hat{A}_t^{\text{GAE}}$ 是「高於預期的超額表現」，把原本的預期 $V(s_t)$ 加回去：
$$\hat{R}_t = \hat{A}_t^{\text{GAE}} + V(s_t)$$
就得到 **TD($\lambda$) Return**，專門送進 [`PPO2.update_ppo()`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L386-L388) 當作 Critic 網路 `fc_val` 學習的回歸目標 `returns_b`（讓 Critic 越來越準，進而讓下一輪的 $V(s_t)$ 與 $\delta_t$ 越來越精確）。

---

> [!NOTE]
> 後續若有任何關於 PPO2 數學推導、架構設計、超參數或實驗現象的疑問，皆可直接在此文件往下接續新增 `Q6`、`Q7`... 作為本專案的技術知識庫。
