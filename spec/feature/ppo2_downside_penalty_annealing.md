# 規格文件 (Specification): PPO2 二次下行風險懲罰嚴格單變因退火機制 (Downside Risk Penalty Curriculum Annealing)

- **類別 (Category)**: `feature`
- **規格路徑 (Spec Path)**: [`spec/feature/ppo2_downside_penalty_annealing.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_downside_penalty_annealing.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
在完成 Step 4 因果波動率歸一化二次下行風險懲罰（[`spec/feature/ppo2_vol_normalized_quadratic_downside_risk.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_vol_normalized_quadratic_downside_risk.md)）後，實盤訓練至 2,460 萬步（`TotalSteps: 24604672`）時全部 8 個 Worker 皆收斂為完全不交易之退化策略（`Trades: 000`、`Avg|Pos|: 0.00`、`MidPos: 0.0%`、`Return: +0.0000`）。

經逐行審計環境、策略分佈與 PPO 更新流程，確認演算法程式碼實作無誤；真正的根本原因在於**靜態固定且過高的初始懲罰權重（`W2_DOWNSIDE_RATIO: 0.10` 自 Iteration 1 起全額生效）**：
1. 實測訓練資料集全部 84 檔有效標的（`<= 2025-12-31`、`>= 814` 根 30m K 棒）：71/84 檔（84.5%）無條件漂移為負（跨幣種均值 $\tilde{\mu} = -0.00712$，年化 Sharpe $-0.94$）、平均單根波動率 $\sigma_{t-1} = 0.00934$、肥尾標準化下行二階矩 $\mathbb{E}[h_5(\max(0, -z))] = 0.5603$。
2. 在 `w2 = 0.10` 下（即使零手續費），滿倉 $p^* = 1.0$ 需條件年化 Sharpe 達 `14.8`、半倉需 `7.4`；連全資料集最強單邊多頭 PAXGUSDT（年化 Sharpe `+3.17`）持有 512 步都被罰成負報酬（`R(p=1.0) = -2.52`、`R(p=0.5) = -0.32`）；跨 84 檔平均滿倉 512 步光下行懲罰即達 `26.80` 分。
3. 訓練初期神經網路尚未學得市場 Alpha，初始隨機策略（$\mathbb{E}[p] = 0.5$）在 Iter 1 單回合即承受 `-7.88` 的下行懲罰（為初始退火摩擦 `-2.46` 的 `3.2×`），導致策略在極早期便被推入死區（`DEADZONE_THRESHOLD: 0.03`）而鎖死。

為維持**嚴格單變因消融實驗原則**，本次迭代**僅比照既有交易摩擦退火機制（[`PPO2.compute_friction_rates`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L150) / [`SubprocVecEnv.set_friction`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L558-L570)）**，將二次下行風險權重 `w2_downside_ratio` 重校準至符合 30m 真實報酬尺度的目標值 `0.015`，並導入**延遲啟動之餘弦退火排程（`0.0 -> 0.015`）**；其餘所有 PPO 超參數（含 `ENT_COEF`、`LOG_STD_MIN`、`DEADZONE_THRESHOLD`）、網路架構、觀測特徵、摩擦退火與下行懲罰數學公式**100% 維持不變**。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **懲罰權重量級與排程** | [`configs/training/ppo_v2.yaml:L66`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L66) 固定 `W2_DOWNSIDE_RATIO: 0.10`，自 Iteration 0/1 即全額施壓，初始隨機探索單回合即受 `-7.88` 懲罰而塌縮至空手。 | 新增獨立退火排程：`ENABLE_DOWNSIDE_ANNEALING: true`，於 `iter <= 2000` 保持 `W2_DOWNSIDE_START: 0.0`（純 Alpha 探索暖機），再於 `iter 2000 -> 14000` 以 `cosine` 平滑退火至校準後目標 `W2_DOWNSIDE_TARGET: 0.015`（靜態基準鍵 `W2_DOWNSIDE_RATIO` 同步對齊為 `0.015`）。 |
| **多進程環境動態更新介面** | [`State_time_step`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L71)、[`BaseTradingEnv`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L322-L330)、[`_subproc_worker`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L454-L457) 與 [`SubprocVecEnv`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L558-L570) 僅提供 `set_friction`，無法動態調整各 worker 的 `w2_downside_ratio`。 | 對稱實作 `set_downside_ratio(w2_downside_ratio: float)` 跨層廣播介面（附非負與有限值斷言），僅在 `current_w2` 變動時透過 Pipe 廣播至全部 worker。 |
| **訓練遙測口徑一致性** | [`PPO2_rl_train.py:L492-L494`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L492-L494) 在迴圈外一次性快取靜態 `downside_reward_scale = WEIGHT_SCALE * W2_DOWNSIDE_RATIO`，若 `w2` 動態退火會導致 `DownPen` / `DownPen(100)` 與實際獎勵扣分失真；且 `[Iter #...]` 未印出當前生效之 `w2`。 | 每輪依實際退火值動態更新 `downside_reward_scale = WEIGHT_SCALE * current_w2`，確保 `DownPen` 與環境扣分精確一致（誤差 `< 1e-12`）；並於啟動橫幅與 `[Iter #...]` 輸出顯示 `W2: {current_w2:.4f}`。 |
| **工作區暫存除錯殘留** | [`Brain/PPO2/lib/environment.py:L230-L232`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L230-L232) 殘留 3 行除錯 `print` 且 [`configs/training/ppo_v2.yaml:L22`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L22) 暫改為 `NUM_WORKERS: 1`。 | 移除暫存除錯 `print` 並恢復 `NUM_WORKERS: 8`。 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
- **靜態過高權重設定**：[`configs/training/ppo_v2.yaml:L66`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L66)（`W2_DOWNSIDE_RATIO: 0.10`）；在真實 30m 參數（$\sigma \approx 0.009$、$\mathbb{E}[h_5] \approx 0.56$）下，`w2 = 0.015` 對應淨條件年化 Sharpe `0.5 / 1.5 / 2.0 / 3.0 / 4.0` 之理論最優倉位分別為 `0.14 / 0.42 / 0.55 / 0.84 / 1.00`，512 步滿倉累積 `DownPen` 由 `26.80` 降至 `4.02`。
- **對照範本（既有摩擦退火實作鏈）**：
  - 排程計算：[`PPO2_rl_train.py:L118-L150`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L150)（`compute_friction_rates`）與 [`L497-L515`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L497-L515)（初始化與迴圈內變動觸發廣播）。
  - 環境廣播鏈：[`Brain/PPO2/lib/environment.py:L66-L71`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L71)、[`L322-L330`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L322-L330)、[`L454-L457`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L454-L457)、[`L558-L570`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L558-L570)。
- **靜態遙測縮放缺陷位置**：[`PPO2_rl_train.py:L492-L494`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L492-L494) 與 [`L566-L568`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L566-L568)。
- **單元測試對齊位置**：[`tests/test_ppo2_quadratic_downside_risk.py:L447-L452`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_quadratic_downside_risk.py#L447-L452) 目前硬編碼斷言 `ppo_v2.yaml` 的 `W2_DOWNSIDE_RATIO == 0.10`。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`Brain/PPO2/lib/environment.py:L66-L72,L224-L234,L322-L332,L454-L460,L558-L572`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L72) | **In-Scope** | ① 於 `State_time_step` 新增 `set_downside_ratio(w2_downside_ratio: float)`（附有限值與非負斷言）；<br>② 於 `BaseTradingEnv` 新增 `set_downside_ratio` 轉發方法；<br>③ 於 `_subproc_worker` 新增 `"set_downside_ratio"` 指令分支，並於 `SubprocVecEnv` 新增 `set_downside_ratio` 廣播方法；<br>④ 清除 `State_time_step.step()` 內 3 行暫存除錯 `print`（`L230-L232`）與 `BaseTradingEnv.step()` 多餘空行。 |
| **項目 2** | [`PPO2_rl_train.py:L118-L152,L492-L517,L566-L569,L681-L702`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L152) | **In-Scope** | ① 新增 `PPO2.compute_downside_ratio(self, iteration: int) -> float`（嚴格對稱 `compute_friction_rates`，支援 `linear` / `cosine` 與 fail-fast 參數檢查）；<br>② 於 `PPO2.train()` 初始化與主迴圈內同步廣播 `self.vec_env.set_downside_ratio(current_w2)`（僅在值變化時廣播）；<br>③ 動態更新 `downside_reward_scale = float(self.cfg_training.WEIGHT_SCALE) * current_w2` 以確保 `DownPen` 遙測與實際獎勵扣分完全一致；<br>④ 於啟動橫幅與 `[Iter #...]` 監控輸出附加當前 `W2: {current_w2:.4f}`。 |
| **項目 3** | [`configs/training/ppo_v2.yaml:L13-L25,L62-L68`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L25) | **In-Scope** | ① 恢復 `NUM_WORKERS: 8`；<br>② 新增 Downside Penalty Annealing 設定區段（`ENABLE_DOWNSIDE_ANNEALING: true`、`DOWNSIDE_ANNEAL_START_ITER: 2000`、`DOWNSIDE_ANNEAL_END_ITER: 14000`、`W2_DOWNSIDE_START: 0.0`、`W2_DOWNSIDE_TARGET: 0.015`、`DOWNSIDE_SCHEDULE: "cosine"`）；<br>③ 將 `W2_DOWNSIDE_RATIO` 對齊為目標終值 `0.015`。其餘所有超參數 100% 維持不變。 |
| **項目 4** | [`tests/test_ppo2_quadratic_downside_risk.py:L444-L518`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_quadratic_downside_risk.py#L444-L518) | **In-Scope** | ① 更新 `ppo_v2.yaml` 預設目標值斷言由 `0.10` 對齊為 `0.015`；<br>② 新增完整退火單元與整合測試（涵蓋 `State_time_step.set_downside_ratio`、`SubprocVecEnv.set_downside_ratio` 跨進程廣播、`PPO2.compute_downside_ratio` 停用回退／延遲暖機平台／`cosine`／`linear`／邊界與非法值斷言，以及動態 `downside_reward_scale` 遙測一致性）。 |
| **項目 5** | [`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`Brain/Common/DataFeature.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py)、[`Brain/PPO2/lib/data_adapter.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/data_adapter.py)、`Brain/DQN/*` | **Out-of-Scope** | **明確保留 100% 不更動**：`PPO2Engine` 與 `PPO2Evaluator` 已透過 `cfg.W2_DOWNSIDE_RATIO` 自動讀取目標終值 `0.015`；其餘模型架構、策略分佈、PPO 更新公式、共用特徵與回測管線全數零改動，嚴格守住單變因邊界。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **嚴格單變因隔離**：唯一改變的訓練行為為 `w2_downside_ratio` 之目標量級（`0.10 -> 0.015`）與課程退火排程（`0.0 -> 0.015`）。
  - **對稱設計原則**：`compute_downside_ratio` 與 `set_downside_ratio` 介面、呼叫時機與防錯契約完全比照現有 `compute_friction_rates` 與 `set_friction`。
  - **關聯遙測零偏差**：當 `ENABLE_DOWNSIDE_ANNEALING: true` 時，每個 episode 累計的 `DownPen` 嚴格等於實際從獎勵中扣除的 $\sum_t \text{weight\_scale} \cdot w_{2,\text{iter}} \cdot \text{downside\_penalty}_t$。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不更動** `calculate_step_downside_penalty` 數學公式（不加入尾端門檻 $\tau$，維持純 $C^1$ Huber 二次形式與 `DOWNSIDE_CLIP_SIGMA: 5.0`）。
  - **不更動** `ENT_COEF`（維持 `0.0002`）、`LOG_STD_MIN`（維持 `-5.0`）、`DEADZONE_THRESHOLD`（維持 `0.03`）、`REBALANCE_THRESHOLD`（維持 `0.05`）、`LEARNING_RATE`、`CLIP_EPS`、`TARGET_KL` 或 `FRICTION_ANNEAL_*` 任何設定。
  - **不更動** [`PPO2.update_ppo`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L288-L444) 內的 mini-batch advantage normalization 或 value loss 邏輯。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 在 PPO2 環境與多進程封裝補齊 `set_downside_ratio` 並清除除錯殘留 ([`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py))**
  - [x] 在 `State_time_step` 新增 `set_downside_ratio(self, w2_downside_ratio: float)`，加上有限值與非負斷言後更新 `self.weights["w2_downside_ratio"]`。
  - [x] 移除 `State_time_step.step()` 第 `L230-L232` 的暫存除錯 `print` 與 `BaseTradingEnv.step()` 的多餘空行。
  - [x] 在 `BaseTradingEnv` 新增 `set_downside_ratio(self, w2_downside_ratio: float)` 轉發至 `self._state`。
  - [x] 在 `_subproc_worker` 新增 `elif cmd == "set_downside_ratio":` 指令分支，並在 `SubprocVecEnv` 新增 `set_downside_ratio(self, w2_downside_ratio: float)` 廣播與錯誤檢查。
- [x] **步驟 2: 在訓練主迴圈實作退火排程與動態遙測對齊 ([`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 在 `PPO2` 新增 `compute_downside_ratio(self, iteration: int) -> float`，完整支援停用回退、`linear`、`cosine` 排程與參數防禦斷言。
  - [x] 在 `PPO2.train()` 啟動前初始化 `current_w2`、廣播 `self.vec_env.set_downside_ratio(current_w2)`、設定 `last_w2` 與 `downside_reward_scale`，並於啟動橫幅印出 `Initial W2`。
  - [x] 在 `PPO2.train()` 主迴圈開頭依 `iteration` 重算 `current_w2`；僅於 `current_w2 != last_w2` 時廣播並更新 `last_w2` 與 `downside_reward_scale`。
  - [x] 在 `[Iter #...]` 輸出中緊接 `{friction_str}` 印出 `W2: {current_w2:.4f}`。
- [x] **步驟 3: 更新訓練設定檔 ([`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml))**
  - [x] 恢復 `NUM_WORKERS: 8`。
  - [x] 新增 `ENABLE_DOWNSIDE_ANNEALING`、`DOWNSIDE_ANNEAL_START_ITER`、`DOWNSIDE_ANNEAL_END_ITER`、`W2_DOWNSIDE_START`、`W2_DOWNSIDE_TARGET`、`DOWNSIDE_SCHEDULE`。
  - [x] 將 `W2_DOWNSIDE_RATIO` 由 `0.10` 更新為 `0.015`。
- [x] **步驟 4: 補齊自動化測試與防禦驗證 ([`tests/test_ppo2_quadratic_downside_risk.py`](file:///home/b0457812963/Mamba3RL/SynapseX/tests/test_ppo2_quadratic_downside_risk.py))**
  - [x] 更新既有 config 斷言（`0.10 -> 0.015`）。
  - [x] 新增 `test_downside_ratio_dynamic_update_and_vec_env_broadcast` 與 `test_ppo2_compute_downside_ratio_annealing_schedules`。
  - [x] 透過 `git diff` 確認無任何 Out-of-Scope 檔案被更動，且所有暫存 `print` 已清除。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)
```python
    # In State_time_step (adjacent to set_friction)
    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Dynamically updates downside risk penalty ratio w2 for curriculum annealing.
        """
        val = float(w2_downside_ratio)
        assert np.isfinite(val) and val >= 0.0, (
            f"w2_downside_ratio must be finite and >= 0.0, got {w2_downside_ratio}"
        )
        self.weights["w2_downside_ratio"] = val

    # In BaseTradingEnv (adjacent to set_friction)
    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Forwards dynamic downside risk ratio update to underlying state.
        """
        self._state.set_downside_ratio(w2_downside_ratio)

    # In _subproc_worker
    elif cmd == "set_downside_ratio":
        env.set_downside_ratio(float(data))
        remote.send(True)

    # In SubprocVecEnv (adjacent to set_friction)
    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Broadcasts dynamic downside risk penalty ratio w2 to all worker processes.
        """
        val = float(w2_downside_ratio)
        assert np.isfinite(val) and val >= 0.0, (
            f"w2_downside_ratio must be finite and >= 0.0, got {w2_downside_ratio}"
        )
        for remote in self.remotes:
            remote.send(("set_downside_ratio", val))
        results = [remote.recv() for remote in self.remotes]
        for res in results:
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(
                    f"Error setting downside ratio in env worker: {res[1]}"
                )
        return results
```

#### 3.2.2 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py)
```python
    def compute_downside_ratio(self, iteration: int) -> float:
        """
        Computes dynamic quadratic downside risk penalty weight w2 for curriculum annealing.
        Mirrors compute_friction_rates() with optional delayed warm-up start_iter.
        """
        if not getattr(self.cfg_training, "ENABLE_DOWNSIDE_ANNEALING", False):
            return float(self.cfg_training.W2_DOWNSIDE_RATIO)

        start_iter = int(self.cfg_training.DOWNSIDE_ANNEAL_START_ITER)
        end_iter = int(self.cfg_training.DOWNSIDE_ANNEAL_END_ITER)
        w2_start = float(self.cfg_training.W2_DOWNSIDE_START)
        w2_target = float(self.cfg_training.W2_DOWNSIDE_TARGET)
        sched = str(self.cfg_training.DOWNSIDE_SCHEDULE).lower()

        assert end_iter >= start_iter, (
            f"DOWNSIDE_ANNEAL_END_ITER ({end_iter}) must be >= DOWNSIDE_ANNEAL_START_ITER ({start_iter})"
        )
        assert np.isfinite(w2_start) and w2_start >= 0.0, (
            f"W2_DOWNSIDE_START must be finite and >= 0.0, got {w2_start}"
        )
        assert np.isfinite(w2_target) and w2_target >= 0.0, (
            f"W2_DOWNSIDE_TARGET must be finite and >= 0.0, got {w2_target}"
        )
        assert sched in ("linear", "cosine"), (
            f"Unsupported DOWNSIDE_SCHEDULE '{sched}'; expected 'linear' or 'cosine'"
        )

        if iteration <= start_iter:
            prog = 0.0
        elif iteration >= end_iter:
            prog = 1.0
        else:
            span = max(1, end_iter - start_iter)
            if sched == "linear":
                prog = (iteration - start_iter) / span
            else:  # cosine
                prog = 0.5 * (1.0 - np.cos(np.pi * (iteration - start_iter) / span))

        return float(w2_start + (w2_target - w2_start) * prog)
```
並在 `PPO2.train()` 初始化與 `while True:` 迴圈內：
```python
        current_comm, current_slip = self.compute_friction_rates(iteration)
        self.vec_env.set_friction(current_comm, current_slip)
        last_friction = (current_comm, current_slip)

        current_w2 = self.compute_downside_ratio(iteration)
        self.vec_env.set_downside_ratio(current_w2)
        last_w2 = current_w2
        downside_reward_scale = float(self.cfg_training.WEIGHT_SCALE) * current_w2
        ...
        while True:
            current_comm, current_slip = self.compute_friction_rates(iteration)
            if (current_comm, current_slip) != last_friction:
                self.vec_env.set_friction(current_comm, current_slip)
                last_friction = (current_comm, current_slip)

            current_w2 = self.compute_downside_ratio(iteration)
            if current_w2 != last_w2:
                self.vec_env.set_downside_ratio(current_w2)
                last_w2 = current_w2
                downside_reward_scale = float(self.cfg_training.WEIGHT_SCALE) * current_w2
```

#### 3.2.3 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)
```yaml
# Friction Annealing / Curriculum Learning Configuration
ENABLE_FRICTION_ANNEALING: true
FRICTION_ANNEAL_START_ITER: 1
FRICTION_ANNEAL_END_ITER: 14000
COMMISSION_START: 0.0001
COMMISSION_TARGET: 0.0005
SLIPPAGE_START: 0.0001
SLIPPAGE_TARGET: 0.0005
FRICTION_SCHEDULE: "cosine"

# Downside Risk Penalty Annealing / Curriculum Learning Configuration
ENABLE_DOWNSIDE_ANNEALING: true
DOWNSIDE_ANNEAL_START_ITER: 2000
DOWNSIDE_ANNEAL_END_ITER: 14000
W2_DOWNSIDE_START: 0.0
W2_DOWNSIDE_TARGET: 0.015
DOWNSIDE_SCHEDULE: "cosine"

NUM_WORKERS: 8
...
# Environment Rebalance & Reward Parameters
DEADZONE_THRESHOLD: 0.03
REBALANCE_THRESHOLD: 0.05
W1_STEP_RETURN: 1.0
W2_DOWNSIDE_RATIO: 0.015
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
# 1. 執行二次下行風險與退火機制完整單元／整合測試套件:
/home/b0457812963/Mamba3RL/bin/python -m unittest tests/test_ppo2_quadratic_downside_risk.py -v

# 2. 驗證 PPO2Engine 與設定檔載入對齊:
/home/b0457812963/Mamba3RL/bin/python -c "from Brain.PPO2.lib.engine import PPO2Engine; e = PPO2Engine(formal=False, config='configs/training/ppo_v2.yaml'); print('Engine OK:', e.w2_downside_ratio, e.downside_clip_sigma)"
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. 退火排程數學正確性 (`PPO2.compute_downside_ratio`)**:
  - [x] `ENABLE_DOWNSIDE_ANNEALING: false` 時嚴格回傳靜態 `W2_DOWNSIDE_RATIO`。
  - [x] `cosine` 排程於 `iter <= start_iter` 嚴格等於 `W2_DOWNSIDE_START (0.0)`，於中點 `(start + end) / 2` 嚴格等於 `0.5 * (start + target) = 0.0075`，於 `iter >= end_iter` 嚴格等於 `W2_DOWNSIDE_TARGET (0.015)`，全區間單調遞增。
  - [x] `linear` 排程於任意進度點精確符合線性插值。
  - [x] `end_iter == start_iter` 不發生除以零錯誤。
- [x] **2. 動態廣播與遙測一致性 (`State_time_step` / `SubprocVecEnv`)**:
  - [x] `set_downside_ratio(0.0)` 後，負報酬步之 `downside_penalty == 0.0` 且 `reward == weight_scale * w1 * current_p_return`。
  - [x] `SubprocVecEnv.set_downside_ratio(0.015)` 廣播至全部 forked worker 後，各 worker 在相同虧損步即時反應更新後的 `w2`，且 `WEIGHT_SCALE * current_w2 * info["downside_penalty"]` 與 `w2=0` 獎勵差完全一致（誤差 `< 1e-12`）。
- [x] **3. 防禦性邊界與單變因整潔性**:
  - [x] 傳入負值、`NaN`、`Inf` 或非法 `DOWNSIDE_SCHEDULE` 皆觸發 `AssertionError`（Fail-Fast）。
  - [x] 透過 `git diff` 確認 `ENT_COEF`、`LOG_STD_MIN`、`DEADZONE_THRESHOLD`、`FRICTION_ANNEAL_*`、`model.py`、`Agent.py`、`DataFeature.py`、`Evaluator.py`、`engine.py` 全部零修改，且暫存除錯 `print` 已完全移除、`NUM_WORKERS` 恢復為 `8`。
