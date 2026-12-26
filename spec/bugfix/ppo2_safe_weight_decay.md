# 規格文件 (Specification): PPO2 安全 AdamW Weight Decay 參數分組修正與保守正則化啟用

- **類別 (Category)**: `bugfix`
- **規格路徑 (Spec Path)**: [`spec/bugfix/ppo2_safe_weight_decay.md`](file:///home/b0457812963/Mamba3RL/SynapseX/spec/bugfix/ppo2_safe_weight_decay.md)
- **狀態 (Status)**: `Implemented & Verified`

## 📋 目錄 (Index / Contents)
1. [1. 背景與根本原因分析 (Background & Root Cause Analysis)](#1-背景與根本原因分析-background--root-cause-analysis)
2. [2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)](#2-改動範圍與架構邊界-target-scope--architecture-boundaries)
3. [3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)](#3-實作查核清單與詳細藍圖-implementation-checklist--detailed-blueprint)
4. [4. 驗證與測試計畫 (Validation & Verification Plan)](#4-驗證與測試計畫-validation--verification-plan)

---

## 1. 背景與根本原因分析 (Background & Root Cause Analysis)

### 1.1 問題陳述與情境脈絡 (Problem Statement & Context)
1. **時間維度嚴重過擬合（需啟用安全正則化，並保留 `4.96M` 模型容量）**：
   - 針對現行基準模型 `Brain/PPO2/Meta/checkpoint_iter_44600.pt`（`HIDDEN_SIZE=256`, `NLAYERS=4`, `4,964,643` 參數，`WEIGHT_DECAY=0`，`dropout=None`）之 2×2 實測結果顯示：
     - **已見時間（`2024Q4`）**：`train_data`（32 檔已見商品）`IQM_ret = +27.74%`, `IQM_ir2x = +1.800`；`test_data`（32 檔未見商品）`IQM_ret = +26.50%`, `IQM_ir2x = +1.597`。
     - **未見時間（`2026`）**：`train_data`（83 檔）`IQM_ret = -8.06%`, `IQM_ir2x = -1.375`；`test_data`（197 檔）`IQM_ret = -4.52%`, `IQM_ir2x = -1.529`。
   - 為在**不縮減模型容量（維持 `4.96M` 參數）**的前提下抑制權重無界膨脹與時間劇本記憶化，本輪進行單變因實驗：啟用保守的 decoupled AdamW `WEIGHT_DECAY`。

2. **優化器分組實作缺陷（直接開 `WEIGHT_DECAY > 0` 會誤傷 Mamba2 狀態參數與 LayerNorm）**：
   - 實測 [`build_optimizer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L7-L61) 對 [`MambaContinuousActorCritic`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L291-L454) 所有參數的實際分組時，發現有 **16 組核心 1D 參數被錯誤歸類為 `decay_params`**，若直接啟用 `WEIGHT_DECAY > 0` 會破壞 Mamba2 的多尺度記憶衰減機制與 Actor/Critic 正規化層。

### 1.2 當前行為 vs. 預期行為 (Current vs. Expected Behavior)
| 維度 | 當前行為 (Current Behavior) | 預期行為 (Expected Behavior) |
| :--- | :--- | :--- |
| **Mamba2 SSM 核心狀態參數** (`A_log`, `D`, `dt_bias`) | `mamba-ssm` 已在參數上標註 `_no_weight_decay = True`，但 [`optimization.py:L32`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L32) 未檢查該屬性，導致 4 層共 12 組參數全部被施加 `weight_decay`。 | 明確檢查 `getattr(param, "_no_weight_decay", False)` 與 `param.ndim < 2`，全部歸入 `no_decay_params`（`weight_decay = 0.0`）。 |
| **Sequential 內建 LayerNorm 權重** (`fc_val.{1,4}.weight`, `fc_actor.{1,4}.weight`) | 因其名稱由 `nn.Sequential` 數字索引命名（不含 `"norm"` 子字串），4 組 `nn.LayerNorm` 的 1D `gamma` 權重全被誤歸入 `decay_params`。 | 所有 `param.ndim < 2`（含所有 1D normalization scale、bias、SSM 向量與 `log_std`）一律歸入 `no_decay_params`。 |
| **2D/3D 矩陣與卷積權重正則化** | [`ppo_v2.yaml:L65`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L65) 設定 `WEIGHT_DECAY: 0`，全網路零權重衰減。 | 設定保守且在現行低學習率（`5e-5 -> 1e-5`）下具備實質效應的 `WEIGHT_DECAY: 0.005`，僅對 2D `Linear` 與 3D `conv1d.weight`（`4,951,648` 參數，佔 `99.74%`）施加 decoupled AdamW 衰減。 |
| **邊界條件與防禦檢查** | 未檢查 `lr` / `weight_decay` 是否為有限值與合法範圍。 | 加入防禦性斷言確保 `lr > 0`、`weight_decay >= 0`、`eps > 0` 且皆為有限數值（`math.isfinite`）。 |

### 1.3 技術根本原因與程式碼參照 (Technical Root Cause & References)
1. **參數排除條件不完整**：
   - 影響位置：[`Brain/Common/optimization.py:L29-L36`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L29-L36)
   - 現行判斷僅為 `if "norm" in name or name.endswith(".bias") or "log_std" in name:`，遺漏兩大類必須排除 `weight_decay` 的參數：
     - **12 組 Mamba2 SSM 狀態參數**（`mixer.layers.{0..3}.mixer.{dt_bias, A_log, D}`，`ndim=1` 且具 `_no_weight_decay=True`）：其中 `A_log` 控制狀態轉移指數衰減率 $A = -\exp(A_{\log})$，施加 `weight_decay` 會將所有頭的時間尺度強拉向 $A=-1$，破壞多尺度記憶；`D` 為殘差 skip 權重。
     - **4 組 `nn.Sequential` 內的 `nn.LayerNorm.weight`**（[`Brain/PPO2/lib/model.py:L401-L420`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py#L401-L420) 中的 `fc_val.1.weight`, `fc_val.4.weight`, `fc_actor.1.weight`, `fc_actor.4.weight`，皆為 `ndim=1`）。
2. **`WEIGHT_DECAY = 0.005` 數值選型數學依據**：
   - PyTorch `optim.AdamW` 每步 decoupled 衰減為 $w_{t+1} = w_t(1 - \eta_t \lambda) - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$。
   - 依 [`configs/training/ppo_v2.yaml:L52-L67`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L52-L67) 現行排程：`LR_START = 5e-5`（Iter 0~2,000）→ cosine 退火至 `LR_TARGET = 1e-5`（Iter 14,000+），每 iter 最多 `32` 個 minibatch steps（`4096 / 256 × 2`，受 `TARGET_KL=0.015` 提早中止時約 `20` 步）。
   - 前 `20,000` iters 之累積學習率總和約 $\sum \eta_t \approx 10 \sim 16.6$：
     - 若設 `1e-4`：20,000 iters 累積衰減僅 $\approx 0.1\% \sim 0.17\%$（幾乎等同 `0`，測不出效果）。
     - 若設 `1e-3`：20,000 iters 累積衰減僅 $\approx 1.0\% \sim 1.6\%$（過弱）。
     - **選用 `0.005` (`5e-3`)**：單步衰減僅 `2.5e-7`（退火後 `5e-8`），對 PPO 梯度與 KL 零衝擊；20,000 iters 累積純衰減約 **`5% ~ 8%`**（為 PyTorch AdamW 預設 `0.01` 的一半），屬於溫和、安全且數學上可觀測的起手值。

---

## 2. 改動範圍與架構邊界 (Target Scope & Architecture Boundaries)

### 2.1 檔案與模組改動矩陣 (File & Module Scope Matrix)
| 編號 | 目標檔案與行號 | 範圍 (Scope) | 規劃動作 (Planned Action) |
| :---: | :--- | :---: | :--- |
| **項目 1** | [`Brain/Common/optimization.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py) | **In-Scope** | 修正 [`build_optimizer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L7-L70) 之 `no_decay` 判定條件為 `param.ndim < 2 or bool(getattr(param, "_no_weight_decay", False))`，補上數值合法性斷言，並移除拼字誤別名 `opitmizar`、僅保留 `Optimizer`。 |
| **項目 2** | [`configs/training/ppo_v2.yaml:L65`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L65) | **In-Scope** | 僅將 `WEIGHT_DECAY: 0` 調整為 `WEIGHT_DECAY: 0.005`；模型架構（`HIDDEN_SIZE=256`, `NLAYERS=4`, `SSM_CFG`）與其餘所有超參完全凍結不動。 |
| **項目 3** | [`HopeModel_traingloop.py:L29,L362`](file:///home/b0457812963/Mamba3RL/SynapseX/HopeModel_traingloop.py#L29) | **In-Scope** | 同步將 `opitmizar` 引用改為大寫 `Optimizer`，避免 `ImportError`。 |
| **項目 3** | [`PPO2_rl_train.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py) | **Out-of-Scope** | 明確保留不更動（[`_prepare_optimizer`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L339-L353) 與 [`_set_optimizer_lr`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_train.py#L354-L363) 已正確讀取 `WEIGHT_DECAY` 並同步更新各 param group 的 `lr`）。 |
| **項目 4** | [`Brain/PPO2/lib/model.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/model.py) | **Out-of-Scope** | 明確保留不更動，維持 `4.96M` 容量、架構與權重介面完全不變。 |
| **項目 5** | [`Brain/PPO2/lib/environment.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/PPO2/lib/environment.py)、[`Brain/Common/DataFeature.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/DataFeature.py)、[`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py) | **Out-of-Scope** | 明確保留不更動，確保本輪為純粹的單變因正則化對照實驗。 |

### 2.2 架構邊界與非目標 (Architectural Boundaries & Non-Goals)
- **範圍內邊界 (In-Scope Boundaries)**:
  - 完整保留 [`build_optimizer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L7-L70) 函式簽名、DAIN (`dean`) 專屬參數組邏輯，以及統一命名後的封裝類別 [`Optimizer`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py#L73-L96)（同步更新 [`HopeModel_traingloop.py:L29,L362`](file:///home/b0457812963/Mamba3RL/SynapseX/HopeModel_traingloop.py#L29) 確保無回歸風險）。
  - 僅改變 `weight_decay` 的參數過濾條件與 `configs/training/ppo_v2.yaml` 的單一數值 `WEIGHT_DECAY: 0.005`。
- **非目標 (Out-of-Scope / Non-Goals)**:
  - 不縮減 `HIDDEN_SIZE` / `NLAYERS` / `SSM_CFG`。
  - 不新增 Dropout、不修改觀測空間／特徵／獎勵公式／退火排程／資料集分割。

---

## 3. 實作查核清單與詳細藍圖 (Implementation Checklist & Detailed Blueprint)

### 3.1 步驟清單 (Step-by-Step Task Checklist)
- [x] **步驟 1: 修正 [`Brain/Common/optimization.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py) 的參數分組邏輯**
  - [x] 引入 `math`，於 `build_optimizer` 入口新增防禦性斷言驗證 `lr > 0`、`weight_decay >= 0`、`eps > 0` 且皆為有限浮點數。
  - [x] 將 `no_decay_params` 排除條件精簡為標準兩條件：`param.ndim < 2 or bool(getattr(param, "_no_weight_decay", False))`（移除冗餘字串比對 `"norm" in name` / `.bias` / `log_std`，同時避免誤排名稱含 `norm` 之 2D 線性權重）。
  - [x] 同步更新 `build_optimizer` docstring，明確記錄 1D 參數與 `_no_weight_decay` 屬性（如 Mamba2 `A_log`/`D`/`dt_bias` 與 `Sequential` 內 `LayerNorm`）之排除規則。
- [x] **步驟 2: 更新 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)**
  - [x] 將第 65 行 `WEIGHT_DECAY: 0` 修改為 `WEIGHT_DECAY: 0.005`。
- [x] **步驟 3: 代碼防禦與清理 (Clean up & Defensiveness)**
  - [x] 移除未使用的 `Optional` import（若有檢查確認不影響相容性，保留檔案整潔）。
  - [x] 確認 `git diff` 嚴格僅涵蓋 [`Brain/Common/optimization.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py) 與 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml)（以及本規格檔）。

### 3.2 詳細程式碼修改藍圖 (Detailed Code Modifications Blueprint)

#### 3.2.1 [`Brain/Common/optimization.py`](file:///home/b0457812963/Mamba3RL/SynapseX/Brain/Common/optimization.py)
```python
import math
import torch
import torch.nn as nn
import torch.optim as optim


def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    base_lr: float = 1e-4,
    eps: float = 1e-5,
) -> optim.AdamW:
    """
    Builds a specialized AdamW optimizer for models containing Mamba2 / DAIN (dean) layers:
    1. Special layers in `dean` (mean_layer, scaling_layer, gating_layer) use dedicated
       learning rates (scaled by mean_lr, scale_lr, gate_lr) and 0.0 weight decay.
    2. All 0D/1D parameters (`param.ndim < 2`), parameters explicitly tagged with
       `_no_weight_decay=True` (e.g., Mamba2 `A_log`, `D`, `dt_bias`), LayerNorm/RMSNorm
       weights (including unnamed `nn.Sequential` LayerNorm modules), biases, and `log_std`
       are strictly excluded from weight decay.
    3. Remaining >=2D weight tensors (Linear matrices, Conv1d kernels) receive decoupled AdamW decay.
    4. Default eps=1e-5 aligns with OpenAI Baselines PPO2 for numerical gradient stability.
    """
    assert math.isfinite(lr) and lr > 0.0, f"lr must be finite and > 0.0, got {lr}"
    assert math.isfinite(weight_decay) and weight_decay >= 0.0, (
        f"weight_decay must be finite and >= 0.0, got {weight_decay}"
    )
    assert math.isfinite(eps) and eps > 0.0, f"eps must be finite and > 0.0, got {eps}"

    dean_params_ids = set()
    if hasattr(model, "dean"):
        dean_params_ids.update(id(p) for p in model.dean.parameters())

    decay_params = []
    no_decay_params = []

    for param in model.parameters():
        if not param.requires_grad or id(param) in dean_params_ids:
            continue
        if param.ndim < 2 or bool(getattr(param, "_no_weight_decay", False)):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
```

#### 3.2.2 [`configs/training/ppo_v2.yaml`](file:///home/b0457812963/Mamba3RL/SynapseX/configs/training/ppo_v2.yaml#L63-L66)
```yaml
# PPO Hyperparameters
LEARNING_RATE: 0.00005
WEIGHT_DECAY: 0.005
BATCH_SIZE: 256
```

---

## 4. 驗證與測試計畫 (Validation & Verification Plan)

### 4.1 驗證環境與執行指令 (Verification Environment & Commands)
> [!IMPORTANT]
> 依據專案規範，所有執行必須使用虛擬環境之 Python 直譯器：
> 絕對路徑: `/home/b0457812963/Mamba3RL/bin/python`
> 相對路徑: `../bin/python`

```bash
# 1. 語法編譯檢查
/home/b0457812963/Mamba3RL/bin/python -m py_compile Brain/Common/optimization.py

# 2. 單元與實機 Mamba2 參數分組、單步優化器更新與邊界斷言驗證
/home/b0457812963/Mamba3RL/bin/python -c "
import yaml, torch
from Brain.Common.optimization import build_optimizer, Optimizer
from Brain.PPO2.lib.model import MambaContinuousActorCritic

with open('configs/training/ppo_v2.yaml') as f:
    cfg = yaml.safe_load(f)
assert cfg['WEIGHT_DECAY'] == 0.005
assert cfg['HIDDEN_SIZE'] == 256 and cfg['NLAYERS'] == 4

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = MambaContinuousActorCritic(
    d_model=16, action_dim=1, seq_dim=300,
    hidden_size=cfg['HIDDEN_SIZE'], nlayers=cfg['NLAYERS'],
    portfolio_dim=cfg['PORTFOLIO_DIM'], ssm_cfg=cfg['SSM_CFG']
).to(device)

opt = build_optimizer(net, lr=cfg['LEARNING_RATE'], weight_decay=cfg['WEIGHT_DECAY'])
assert len(opt.param_groups) == 2
assert opt.param_groups[0]['weight_decay'] == 0.005
assert opt.param_groups[1]['weight_decay'] == 0.0

decay_ids = {id(p) for p in opt.param_groups[0]['params']}
no_decay_ids = {id(p) for p in opt.param_groups[1]['params']}
assert decay_ids.isdisjoint(no_decay_ids)

# 確認所有 Mamba2 A_log/D/dt_bias、LayerNorm 權重、bias、log_std 與 1D 參數皆在 no_decay 組
for name, p in net.named_parameters():
    if p.ndim < 2 or bool(getattr(p, '_no_weight_decay', False)):
        assert id(p) in no_decay_ids, f'Expected NO_DECAY for {name}'
    else:
        assert id(p) in decay_ids, f'Expected DECAY for {name}'

# 確認 GPU 單步更新後，no_decay 參數在零梯度下嚴格不變、decay 參數依 (1 - lr*wd) 衰減
a_log_before = net.mixer.layers[0].mixer.A_log.detach().clone()
ln_before = net.fc_actor[1].weight.detach().clone()
w_before = net.fc_actor[0].weight.detach().clone()

opt.zero_grad()
for p in net.parameters():
    p.grad = torch.zeros_like(p)
opt.step()

assert torch.equal(net.mixer.layers[0].mixer.A_log, a_log_before), 'A_log must not decay under zero grad!'
assert torch.equal(net.fc_actor[1].weight, ln_before), 'LayerNorm weight must not decay under zero grad!'
expected_w = w_before * (1.0 - cfg['LEARNING_RATE'] * cfg['WEIGHT_DECAY'])
assert torch.allclose(net.fc_actor[0].weight, expected_w, rtol=1e-6, atol=1e-8), '2D Linear weight did not apply exact AdamW decay!'
print('ALL OPTIMIZER ASSERTIONS PASSED!')
"
```

### 4.2 驗收測試查核清單 (Acceptance Verification Checklist)
- [x] **1. 參數分組正確性 (Parameter Grouping Correctness)**:
  - [x] 全部 12 組 Mamba2 `_no_weight_decay=True` 參數（`A_log`, `D`, `dt_bias`）皆歸入 `weight_decay = 0.0` 組。
  - [x] 全部 4 組 `nn.Sequential` `LayerNorm` 權重（`fc_val.{1,4}.weight`, `fc_actor.{1,4}.weight`）、所有 `bias` 與 `log_std` 皆歸入 `weight_decay = 0.0` 組（共 `12,995` 參數）。
  - [x] 所有 2D `Linear` 與 3D `conv1d.weight` 皆歸入 `weight_decay = 0.005` 組（共 `4,951,648` 參數），且與 `no_decay` 互斥、總和等於全模型可訓練參數總數 `4,964,643`。
- [x] **2. 零梯度衰減數值驗證 (Zero-Grad Decoupled Decay Verification)**:
  - [x] 在全零梯度執行 `opt.step()` 後，`A_log` 與 `fc_actor.1.weight` 逐元素完全不變；`fc_actor.0.weight` 精確按 `1 - lr * 0.005` 衰減。
- [x] **3. 邊界條件與向後相容性 (Boundary & Backward Compatibility)**:
  - [x] 傳入負值 `weight_decay=-0.01` 或 `lr=0.0` 時正確觸發 `AssertionError`。
  - [x] 帶 `dean` 屬性的模型與 `Optimizer` 介面行為完全相容，全倉已無 `opitmizar` 殘留。
  - [x] 實機 GPU 跑完一次 `MambaContinuousActorCritic` 前後向＋`opt.step()` 無例外、無 NaN。
- [ ] **4. 訓練後之實驗觀察建議 (Post-Implementation Training Observation)**:
  - [ ] 啟動 `PPO2_rl_train.py` 重新訓練後，建議在訓練中段（例如 `Iter 4,000 ~ 20,000` 區間，不必等到 `44,600`）即以 [`PPO2_rl_test.py`](file:///home/b0457812963/Mamba3RL/SynapseX/PPO2_rl_test.py) 同時比對 `EVAL_PRESET = "is"` 與 `"oos"`，觀察 IS/OOS 剪刀差與 OOS `IQM IR 2x` 曲線。
