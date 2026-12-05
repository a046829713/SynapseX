# 規格文件 (Specification): PPO2 物件導向模組化退火機制重構 (Modular Stateless Scalar Annealing Architecture)

- **類別 (Category)**: `feature`
- **規格路徑 (Spec Path)**: [`spec/feature/ppo2_modular_annealing.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/feature/ppo2_modular_annealing.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
目前 PPO2 的課程學習退火排程（Curriculum Annealing）直接耦合在訓練入口腳本 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py) 中，造成以下架構債與擴充瓶頸：
1. **職責耦合與邏輯重複**：[`PPO2.compute_friction_rates`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L150) 與 [`PPO2.compute_downside_ratio`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L152-L191) 內部的進度插值公式（`linear` / `cosine`、`start_iter` / `end_iter` 區間判斷、停用靜態回退）幾乎完全重複，且直接依賴 `self.cfg_training` 的內部鍵名。
2. **手續費與滑價強綁定**：手續費（`commission`）與滑價（`slippage`）從設定檔 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L21)、排程計算（`compute_friction_rates`）一路到環境端（[`State_time_step.set_friction`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L71) / [`SubprocVecEnv.set_friction`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L571-L583)）皆被合併為「摩擦（friction）」單一介面，無法針對手續費與滑價獨立配置開關、起訖迭代數、退火曲線與獨立廣播。
3. **防禦檢查不一致與檢查時機過晚**：[`PPO2.compute_friction_rates`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L150) 缺少如 `end_iter >= start_iter`、有限非負值與 `schedule` 合法性斷言；而 [`PPO2.compute_downside_ratio`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L152-L191) 則於每次呼叫（每個 iteration）重複執行 `getattr`、型別轉型與 `assert`。

為符合專案模組分層設計（將演算法與排程元件集中於 `Brain/PPO2/lib/`），本次重構將退火機制集中至 [`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py)，以**單一純無狀態（Stateless）且顯式參數建構之物件導向類別 `ScalarAnnealer`** 取代重複函式，並從設定檔、排程計算、多進程環境廣播一路將 **Commission（手續費）**、**Slippage（滑價）**、**Downside Ratio（下行懲罰權重 `w2`）** 三者完全拆分獨立運作。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **退火邏輯架構** | [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L191) 內以兩個函式分別計算 `(comm, slip)` 與 `w2`，邏輯重複且強耦合 `cfg_training`。 | 集中至 [`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py) 的通用無狀態類別 `ScalarAnnealer`；建構子僅顯式接收獨立純數值參數（不承接 `config` 物件），啟動時一次性完成 Fail-Fast 防禦驗證；`PPO2` 透過 `_prepare_annealers()` 建立三個完全獨立實例（`commission_annealer`、`slippage_annealer`、`downside_annealer`）。 |
| **設定檔結構** | [`configs/training/ppo_v2.yaml:L13-L29`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L29) 將手續費與滑價綁在共用 `ENABLE_FRICTION_ANNEALING` / `FRICTION_ANNEAL_*` / `FRICTION_SCHEDULE` 下。 | 徹底拆分為三組對稱獨立設定區塊：`COMMISSION`、`SLIPPAGE`、`DOWNSIDE`，各自擁有獨立的 `ENABLE_*_ANNEALING`、`*_ANNEAL_START_ITER`、`*_ANNEAL_END_ITER`、`*_START`、`*_TARGET`、`*_SCHEDULE`；預設數值維持現行校準值不變以確保數學行為等價。 |
| **環境更新介面** | [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L81) 僅有合併的 `set_friction(comm, slip)`（且無非負/有限斷言）與獨立的 `set_downside_ratio(w2)`。 | 跨 `State_time_step`、`BaseTradingEnv`、`_subproc_worker`、`SubprocVecEnv` 四層全面拆分為三個完全獨立的 setter：`set_commission(commission_perc)`、`set_slippage(default_slippage)`、`set_downside_ratio(w2_downside_ratio)`，三者統一具備有限非負斷言，並移除舊的合併介面 `set_friction`。 |
| **狀態與廣播行為** | 退火呼叫無狀態，但主迴圈以 `(comm, slip)` tuple 合併判斷變動並一次廣播。 | `ScalarAnnealer.compute(iteration)` 維持純無狀態（Stateless）；[`PPO2.train`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L534-L565) 各自獨立追蹤 `last_comm`、`last_slip`、`last_w2`，僅於對應指標數值實際變動時獨立廣播至 worker。 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
- **現有重複退火實作**：[`PPO2_rl_train.py:L118-L191`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L118-L191)（`compute_friction_rates`、`compute_downside_ratio`）。
- **訓練主迴圈合併同步與日誌位置**：[`PPO2_rl_train.py:L534-L565`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L534-L565)、[`PPO2_rl_train.py:L544-L550`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L544-L550)、[`PPO2_rl_train.py:L732-L740`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L732-L740)。
- **草稿模組檔案**：[`Brain/PPO2/lib/annealing.py:L1-L12`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L1-L12)（待完整重寫為 `ScalarAnnealer`）。
- **環境層合併摩擦廣播鏈**：
  - [`State_time_step.set_friction`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L71)
  - [`BaseTradingEnv.set_friction`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L326-L334)
  - [`_subproc_worker`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L464-L470)
  - [`SubprocVecEnv.set_friction`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L571-L583)
- **設定檔合併摩擦區塊**：[`configs/training/ppo_v2.yaml:L13-L29`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L29)。
- **全庫相依性確認**：已全域檢索整個倉庫，除上述三個檔案外，無其他模組呼叫 `set_friction` 或讀取 `ENABLE_FRICTION_ANNEALING` / `FRICTION_ANNEAL_*` / `FRICTION_SCHEDULE`；靜態基準鍵 `MODEL_DEFAULT_COMMISSION_PERC_TRAING`、`DEFAULT_SLIPPAGE`、`W2_DOWNSIDE_RATIO` 則供 [`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py#L85-L86)、[`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L362-L364) 與診斷腳本使用，本次予以原封不動保留。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`Brain/PPO2/lib/annealing.py:L1-L12`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py#L1-L12) | **In-Scope** | 實作純無狀態、顯式參數建構（不依賴 config）之通用標量退火器 `ScalarAnnealer`，涵蓋 `__init__` Fail-Fast 防禦驗證、`compute(iteration: int) -> float`、`__call__(iteration: int) -> float` 與 `__repr__`。 |
| **項目 2** | [`Brain/PPO2/lib/environment.py:L66-L82,L326-L341,L464-L471,L571-L602`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py#L66-L82) | **In-Scope** | 將 `set_friction` 拆分為完全獨立的 `set_commission(commission_perc: float)` 與 `set_slippage(default_slippage: float)`，並與既有 `set_downside_ratio(w2_downside_ratio: float)` 維持完全對稱之四層跨進程介面與有限非負驗證；在 `SubprocVecEnv` 抽取內部共用 `_broadcast_scalar` 消除重複 Pipe 樣板碼。 |
| **項目 3** | [`PPO2_rl_train.py:L5,L20-L23,L103-L192,L533-L566,L732-L740`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L103-L192) | **In-Scope** | ① 匯入 `ScalarAnnealer` 並移除未再使用之 `Tuple` 匯入；<br>② 移除 `compute_friction_rates` 與 `compute_downside_ratio`；<br>③ 新增 `_prepare_annealers()` 於 `__init__` 中以顯式變數獨立建立 `self.commission_annealer`、`self.slippage_annealer`、`self.downside_annealer`；<br>④ 於 `train()` 初始化與主迴圈內分別獨立計算、比對與廣播三個指標；<br>⑤ 更新啟動橫幅與 `[Iter #...]` 遙測字串，將三項獨立顯示為 `Comm` / `Slip` / `W2`。 |
| **項目 4** | [`configs/training/ppo_v2.yaml:L13-L29`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L13-L29) | **In-Scope** | 移除舊合併鍵 `ENABLE_FRICTION_ANNEALING`、`FRICTION_ANNEAL_START_ITER`、`FRICTION_ANNEAL_END_ITER`、`FRICTION_SCHEDULE`，拆分為獨立的 Commission Annealing 區塊與 Slippage Annealing 區塊（保留與現行完全相同之起訖數值與排程參數），與 Downside Annealing 區塊三足對稱。 |
| **項目 5** | `tests/test_ppo2_annealing.py`（新增） | **In-Scope** | 新增完整單元與多進程整合測試，驗證 `ScalarAnnealer` 數學精確性、純無狀態冪等性、Fail-Fast 防禦驗證、三組環境獨立廣播隔離性以及與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) / `PPO2._prepare_annealers()` 的整合對齊。 |
| **項目 6** | [`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py)、[`Brain/PPO2/lib/Agent.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Agent.py)、[`Brain/PPO2/lib/experience.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/experience.py)、[`Brain/PPO2/lib/engine.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/engine.py)、[`Brain/PPO2/lib/Evaluator.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/Evaluator.py)、[`Brain/Common/*`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common)、`Brain/DQN/*` | **Out-of-Scope** | 明確保留 100% 不更動；靜態基準鍵 `MODEL_DEFAULT_COMMISSION_PERC_TRAING`、`DEFAULT_SLIPPAGE`、`W2_DOWNSIDE_RATIO` 維持原名與原值，確保回測與評估管線零回歸。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - **零 Config 耦合原則**：[`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py) 不得匯入 `omegaconf` 或 `hydra`，亦不提供接收 `cfg` 物件之工廠方法；所有參數皆由呼叫端顯式傳入獨立變數。
  - **純無狀態設計 (Stateless)**：`ScalarAnnealer` 實例建構後內部參數唯讀，不維護 `last_value` 或 `current_iter` 等可變狀態；任意順序或重複呼叫 `compute(iteration)` 均回傳嚴格一致結果。
  - **端到端三路完全解耦**：Commission、Slippage、Downside Ratio 在 YAML 設定、排程物件、訓練主迴圈與多進程環境廣播皆完全獨立。
  - **數值行為等價**：在現行 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 預設數值下，重構前後於任意 `iteration` 所產出之 `commission`、`slippage`、`w2` 數值完全一致（誤差 `0.0`）。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - **不更動** PPO 更新公式、獎勵數學公式、觀測空間、動作空間、神經網路結構與所有非退火超參數。
  - **不新增** 額外退火曲線類型（如 `exponential`、`warmup-decay`）或其他參數（如 `lr`、`ent_coef`）之退火排程，保留簡潔擴充性供後續迭代使用。
  - **不保留** 已廢棄之合併介面 `set_friction` 與舊合併 YAML 鍵 `ENABLE_FRICTION_ANNEALING` / `FRICTION_ANNEAL_*` / `FRICTION_SCHEDULE`，避免雙軌死碼殘留。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 實作通用無狀態標量退火器 ([`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py))**
  - [x] 取代草稿 `Annealing_mechanism`，實作 `ScalarAnnealer` 類別（不含 `enabled` / `static_value` 開關參數，建立即啟用）。
  - [x] 顯式接收獨立參數：`start_value`、`target_value`、`start_iter`、`end_iter`、`schedule`、`name`。
  - [x] 於 `__init__` 實作 Fail-Fast 斷言（驗證 `end_iter >= start_iter`、`start_value` / `target_value` 有限非負與 `schedule in ("linear", "cosine")`）。
  - [x] 實作純無狀態 `compute(self, iteration: int) -> float`、`__call__(self, iteration: int) -> float` 與 `__repr__`。
- [x] **步驟 2: 將環境廣播鏈拆分為三個完全獨立介面 ([`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py))**
  - [x] 在 `State_time_step` 以 `set_commission(commission_perc: float)` 與 `set_slippage(default_slippage: float)` 取代 `set_friction`，均加上有限非負斷言（與 `set_downside_ratio` 對稱）。
  - [x] 在 `BaseTradingEnv` 以 `set_commission` 與 `set_slippage` 取代 `set_friction`，轉發至 `self._state`。
  - [x] 在 `_subproc_worker` 以 `"set_commission"` 與 `"set_slippage"` 分支取代 `"set_friction"`。
  - [x] 在 `SubprocVecEnv` 新增共用內部方法 `_broadcast_scalar(cmd, value, param_name)`，並以 `set_commission`、`set_slippage`、`set_downside_ratio` 三個獨立公開方法對外提供廣播能力。
- [x] **步驟 3: 拆分設定檔為三組獨立退火區塊 ([`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml))**
  - [x] 移除 `ENABLE_FRICTION_ANNEALING`、`FRICTION_ANNEAL_START_ITER`、`FRICTION_ANNEAL_END_ITER`、`FRICTION_SCHEDULE`。
  - [x] 建立獨立的 Commission Annealing 區塊與 Slippage Annealing 區塊（數值對齊現行設定：`true`、`1`、`14000`、`0.0001`、`0.0005`、`"cosine"`）。
  - [x] 確認 Downside Risk Penalty Annealing 區塊與靜態基準鍵 `MODEL_DEFAULT_COMMISSION_PERC_TRAING`、`DEFAULT_SLIPPAGE`、`W2_DOWNSIDE_RATIO` 維持原值不變。
- [x] **步驟 4: 重構訓練主腳本接入三個獨立退火器 ([`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py))**
  - [x] 匯入 `ScalarAnnealer`，清理未使用的 `Tuple` 匯入。
  - [x] 移除 `PPO2.compute_friction_rates` 與 `PPO2.compute_downside_ratio`。
  - [x] 新增 `PPO2._prepare_annealers()` 並在 `PPO2.__init__` 中呼叫，以顯式獨立變數建立 `self.commission_annealer`、`self.slippage_annealer`、`self.downside_annealer`。
  - [x] 在 `PPO2.train()` 初始化與 `while True:` 主迴圈內分別呼叫三個退火器、各自維護 `last_comm` / `last_slip` / `last_w2` 並於實際變動時獨立呼叫 `set_commission` / `set_slippage` / `set_downside_ratio`（同步更新 `downside_reward_scale`）。
  - [x] 更新啟動橫幅與 `[Iter #...]` 輸出，獨立顯示 `Comm`、`Slip`、`W2`。
- [x] **步驟 5: 建立單元與整合測試並進行潔淨度檢查 (`tests/test_ppo2_annealing.py`)**
  - [x] 撰寫完整測試涵蓋數學公式、無狀態冪等、邊界條件、防禦斷言、多進程獨立廣播與設定檔載入整合。
  - [x] 檢視 `git diff` 確認無殘留死碼（`set_friction`、`FRICTION_ANNEAL`、`compute_friction_rates`、`compute_downside_ratio`）且無任何 Out-of-Scope 改動。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`Brain/PPO2/lib/annealing.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/annealing.py)
```python
import numpy as np


class ScalarAnnealer:
    """
    Stateless curriculum annealing scheduler for a single non-negative scalar parameter.
    Supports linear and cosine interpolation with optional delayed warm-up.
    """

    VALID_SCHEDULES = ("linear", "cosine")

    def __init__(
        self,
        start_value: float,
        target_value: float,
        start_iter: int,
        end_iter: int,
        schedule: str = "cosine",
        name: str = "scalar",
    ):
        self.name = str(name)
        self.start_value = float(start_value)
        self.target_value = float(target_value)
        self.start_iter = int(start_iter)
        self.end_iter = int(end_iter)
        self.schedule = str(schedule).lower()

        assert self.end_iter >= self.start_iter, (
            f"[{self.name}] end_iter ({self.end_iter}) must be >= "
            f"start_iter ({self.start_iter})"
        )
        assert np.isfinite(self.start_value) and self.start_value >= 0.0, (
            f"[{self.name}] start_value must be finite and >= 0.0, got {start_value}"
        )
        assert np.isfinite(self.target_value) and self.target_value >= 0.0, (
            f"[{self.name}] target_value must be finite and >= 0.0, got {target_value}"
        )
        assert self.schedule in self.VALID_SCHEDULES, (
            f"[{self.name}] Unsupported schedule '{self.schedule}'; "
            f"expected one of {self.VALID_SCHEDULES}"
        )

    def compute(self, iteration: int) -> float:
        """
        Pure stateless computation of the annealed scalar value at the given iteration.
        """
        if iteration <= self.start_iter:
            prog = 0.0
        elif iteration >= self.end_iter:
            prog = 1.0
        else:
            span = max(1, self.end_iter - self.start_iter)
            if self.schedule == "linear":
                prog = (iteration - self.start_iter) / span
            else:  # cosine
                prog = 0.5 * (
                    1.0 - np.cos(np.pi * (iteration - self.start_iter) / span)
                )

        return float(self.start_value + (self.target_value - self.start_value) * prog)

    def __call__(self, iteration: int) -> float:
        return self.compute(iteration)

    def __repr__(self) -> str:
        return (
            f"ScalarAnnealer(name={self.name!r}, "
            f"start_value={self.start_value}, target_value={self.target_value}, "
            f"start_iter={self.start_iter}, end_iter={self.end_iter}, "
            f"schedule={self.schedule!r})"
        )
```

#### 3.2.2 [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)
```python
    # In State_time_step (replacing set_friction)
    def set_commission(self, commission_perc: float):
        """
        Dynamically updates commission rate for curriculum annealing.
        """
        val = float(commission_perc)
        assert np.isfinite(val) and val >= 0.0, (
            f"commission_perc must be finite and >= 0.0, got {commission_perc}"
        )
        self.commission_perc = val

    def set_slippage(self, default_slippage: float):
        """
        Dynamically updates slippage rate for curriculum annealing.
        """
        val = float(default_slippage)
        assert np.isfinite(val) and val >= 0.0, (
            f"default_slippage must be finite and >= 0.0, got {default_slippage}"
        )
        self.default_slippage = val

    # In BaseTradingEnv (replacing set_friction)
    def set_commission(self, commission_perc: float):
        """
        Forwards dynamic commission rate update to underlying state.
        """
        self._state.set_commission(commission_perc)

    def set_slippage(self, default_slippage: float):
        """
        Forwards dynamic slippage rate update to underlying state.
        """
        self._state.set_slippage(default_slippage)

    # In _subproc_worker (replacing cmd == "set_friction")
    elif cmd == "set_commission":
        env.set_commission(float(data))
        remote.send(True)
    elif cmd == "set_slippage":
        env.set_slippage(float(data))
        remote.send(True)
    elif cmd == "set_downside_ratio":
        env.set_downside_ratio(float(data))
        remote.send(True)

    # In SubprocVecEnv (replacing set_friction and unifying broadcast helper)
    def _broadcast_scalar(self, cmd: str, value: float, param_name: str):
        val = float(value)
        assert np.isfinite(val) and val >= 0.0, (
            f"{param_name} must be finite and >= 0.0, got {value}"
        )
        for remote in self.remotes:
            remote.send((cmd, val))
        results = [remote.recv() for remote in self.remotes]
        for res in results:
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                raise RuntimeError(
                    f"Error setting {param_name} in env worker: {res[1]}"
                )
        return results

    def set_commission(self, commission_perc: float):
        """
        Broadcasts dynamic commission rate to all worker processes.
        """
        return self._broadcast_scalar("set_commission", commission_perc, "commission_perc")

    def set_slippage(self, default_slippage: float):
        """
        Broadcasts dynamic slippage rate to all worker processes.
        """
        return self._broadcast_scalar("set_slippage", default_slippage, "default_slippage")

    def set_downside_ratio(self, w2_downside_ratio: float):
        """
        Broadcasts dynamic downside risk penalty ratio w2 to all worker processes.
        """
        return self._broadcast_scalar(
            "set_downside_ratio", w2_downside_ratio, "w2_downside_ratio"
        )
```

#### 3.2.3 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)
```yaml
MODEL_DEFAULT_COMMISSION_PERC_TRAING: 0.0005
DEFAULT_SLIPPAGE: 0.0005

# Commission Annealing / Curriculum Learning Configuration
ENABLE_COMMISSION_ANNEALING: true
COMMISSION_ANNEAL_START_ITER: 1
COMMISSION_ANNEAL_END_ITER: 14000
COMMISSION_START: 0.0001
COMMISSION_TARGET: 0.0005
COMMISSION_SCHEDULE: "cosine"

# Slippage Annealing / Curriculum Learning Configuration
ENABLE_SLIPPAGE_ANNEALING: true
SLIPPAGE_ANNEAL_START_ITER: 1
SLIPPAGE_ANNEAL_END_ITER: 14000
SLIPPAGE_START: 0.0001
SLIPPAGE_TARGET: 0.0005
SLIPPAGE_SCHEDULE: "cosine"

# Downside Risk Penalty Annealing / Curriculum Learning Configuration
ENABLE_DOWNSIDE_ANNEALING: true
DOWNSIDE_ANNEAL_START_ITER: 2000
DOWNSIDE_ANNEAL_END_ITER: 14000
W2_DOWNSIDE_START: 0.0
W2_DOWNSIDE_TARGET: 0.015
DOWNSIDE_SCHEDULE: "cosine"
```

#### 3.2.4 [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py)
```python
from Brain.PPO2.lib.annealing import ScalarAnnealer

class PPO2:
    def __init__(self, cfg: DictConfig):
        self.config = cfg
        self.cfg_training = cfg.training
        self._prepare_annealers()
        self._prepare_device()
        self._prepare_symbols()
        self._prepare_env()
        self._prepare_agent()
        self._prepare_optimizer()
        ...

    def _prepare_annealers(self):
        self.commission_annealer: Optional[ScalarAnnealer] = (
            ScalarAnnealer(
                start_value=float(self.cfg_training.COMMISSION_START),
                target_value=float(self.cfg_training.COMMISSION_TARGET),
                start_iter=int(self.cfg_training.COMMISSION_ANNEAL_START_ITER),
                end_iter=int(self.cfg_training.COMMISSION_ANNEAL_END_ITER),
                schedule=str(self.cfg_training.COMMISSION_SCHEDULE),
                name="commission",
            )
            if getattr(self.cfg_training, "ENABLE_COMMISSION_ANNEALING", False)
            else None
        )
        self.slippage_annealer: Optional[ScalarAnnealer] = (
            ScalarAnnealer(
                start_value=float(self.cfg_training.SLIPPAGE_START),
                target_value=float(self.cfg_training.SLIPPAGE_TARGET),
                start_iter=int(self.cfg_training.SLIPPAGE_ANNEAL_START_ITER),
                end_iter=int(self.cfg_training.SLIPPAGE_ANNEAL_END_ITER),
                schedule=str(self.cfg_training.SLIPPAGE_SCHEDULE),
                name="slippage",
            )
            if getattr(self.cfg_training, "ENABLE_SLIPPAGE_ANNEALING", False)
            else None
        )
        self.downside_annealer: Optional[ScalarAnnealer] = (
            ScalarAnnealer(
                start_value=float(self.cfg_training.W2_DOWNSIDE_START),
                target_value=float(self.cfg_training.W2_DOWNSIDE_TARGET),
                start_iter=int(self.cfg_training.DOWNSIDE_ANNEAL_START_ITER),
                end_iter=int(self.cfg_training.DOWNSIDE_ANNEAL_END_ITER),
                schedule=str(self.cfg_training.DOWNSIDE_SCHEDULE),
                name="downside_ratio",
            )
            if getattr(self.cfg_training, "ENABLE_DOWNSIDE_ANNEALING", False)
            else None
        )
```
並在 `PPO2.train()` 初始化與主迴圈內：
```python
        current_comm = (
            self.commission_annealer.compute(iteration)
            if self.commission_annealer is not None
            else float(self.cfg_training.MODEL_DEFAULT_COMMISSION_PERC_TRAING)
        )
        self.vec_env.set_commission(current_comm)
        last_comm = current_comm

        current_slip = (
            self.slippage_annealer.compute(iteration)
            if self.slippage_annealer is not None
            else float(self.cfg_training.DEFAULT_SLIPPAGE)
        )
        self.vec_env.set_slippage(current_slip)
        last_slip = current_slip

        current_w2 = (
            self.downside_annealer.compute(iteration)
            if self.downside_annealer is not None
            else float(self.cfg_training.W2_DOWNSIDE_RATIO)
        )
        self.vec_env.set_downside_ratio(current_w2)
        last_w2 = current_w2
        downside_reward_scale = float(self.cfg_training.WEIGHT_SCALE) * current_w2
        ...
        # 啟動橫幅
        f"Initial Comm: {current_comm * 10000:.1f}bps | "
        f"Initial Slip: {current_slip * 10000:.1f}bps | "
        f"Initial W2: {current_w2:.4f}"
        ...
        while True:
            if self.commission_annealer is not None:
                current_comm = self.commission_annealer.compute(iteration)
                if current_comm != last_comm:
                    self.vec_env.set_commission(current_comm)
                    last_comm = current_comm

            if self.slippage_annealer is not None:
                current_slip = self.slippage_annealer.compute(iteration)
                if current_slip != last_slip:
                    self.vec_env.set_slippage(current_slip)
                    last_slip = current_slip

            if self.downside_annealer is not None:
                current_w2 = self.downside_annealer.compute(iteration)
                if current_w2 != last_w2:
                    self.vec_env.set_downside_ratio(current_w2)
                    last_w2 = current_w2
                    downside_reward_scale = (
                        float(self.cfg_training.WEIGHT_SCALE) * current_w2
                    )
        ...
        # [Iter #...] 監控字串
        comm_str = f"Comm: {current_comm * 10000:.1f}bps"
        slip_str = f"Slip: {current_slip * 10000:.1f}bps"
        w2_str = f"W2: {current_w2:.4f}"
```

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 執行退火模組與多進程獨立廣播完整單元／整合測試:
/home/b0457812963/Mamba3RL/bin/python -m unittest tests/test_ppo2_annealing.py -v

# 2. 驗證回測引擎 PPO2Engine 載入更新後 ppo_v2.yaml 無任何回歸:
/home/b0457812963/Mamba3RL/bin/python -c "from Brain.PPO2.lib.engine import PPO2Engine; e = PPO2Engine(formal=False, config='configs/training/ppo_v2.yaml'); print('Engine OK:', e.commission_perc, e.default_slippage, e.w2_downside_ratio)"

# 3. 驗證全庫無殘留已廢棄舊介面 / 舊設定鍵:
grep -rnE "set_friction|compute_friction_rates|compute_downside_ratio|ENABLE_FRICTION_ANNEALING|FRICTION_ANNEAL_|FRICTION_SCHEDULE" --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=outputs --exclude-dir=saves --exclude-dir=spec .
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. `ScalarAnnealer` 數學與無狀態正確性**:
  - [x] `ScalarAnnealer.__init__` 僅接受退火所需純數值參數（不含 `enabled` 與 `static_value`）；停用退火時由 [`PPO2._prepare_annealers`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L120-L154) 設為 `None` 並於訓練初始使用靜態基準值。
  - [x] `cosine` 與 `linear` 排程於 `iter <= start_iter`、中點 `(start_iter + end_iter) / 2`、`iter >= end_iter` 精確符合解析公式（誤差 `< 1e-15`），並同時支援遞增（`start < target`）與遞減（`start > target`）。
  - [x] 在現行 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 參數下，抽樣多個迭代點與重構前公式結果完全等價（誤差 `< 1e-15`）。
  - [x] 交錯呼叫 `compute(5000)` → `compute(14000)` → `compute(5000)` 回傳嚴格相等，驗證純無狀態冪等性。
- [x] **2. 邊界與 Fail-Fast 防禦處理**:
  - [x] `end_iter == start_iter` 不發生除以零錯誤。
  - [x] `end_iter < start_iter`、負數、`NaN`、`Inf` 或未知 `schedule` 於建構子即拋出 `AssertionError`。
- [x] **3. 三組環境介面獨立性與多進程廣播驗證**:
  - [x] `State_time_step.set_commission`、`set_slippage`、`set_downside_ratio` 彼此互不干擾，且分別精確影響單步交易成本與下行懲罰。
  - [x] `SubprocVecEnv`（`fork` 多進程 worker）獨立廣播三個參數皆正確生效於每個 worker，非法值即時觸發 `AssertionError`。
- [x] **4. 設定檔、訓練器整合與潔淨度**:
  - [x] 載入 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml) 呼叫 `PPO2._prepare_annealers()` 正確建立三個獨立 `ScalarAnnealer` 實例，且 `PPO2Engine` 正常載入。
  - [x] 確認全庫無殘留舊介面或舊設定鍵，且未修改任何 Out-of-Scope 檔案。
