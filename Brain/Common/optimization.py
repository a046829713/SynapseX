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

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in dean_params_ids:
            continue
        if param.ndim < 2 or bool(getattr(param, "_no_weight_decay", False)):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
            
    param_groups = [
        {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
    ]

    if hasattr(model, "dean"):
        param_groups.extend([
            {
                "params": list(model.dean.mean_layer.parameters()),
                "lr": base_lr * model.dean.mean_lr,
                "weight_decay": 0.0,
            },
            {
                "params": list(model.dean.scaling_layer.parameters()),
                "lr": base_lr * model.dean.scale_lr,
                "weight_decay": 0.0,
            },
            {
                "params": list(model.dean.gating_layer.parameters()),
                "lr": base_lr * model.dean.gate_lr,
                "weight_decay": 0.0,
            },
        ])

    return optim.AdamW(param_groups, eps=eps)


class Optimizer:
    """
    Wrapper for DAIN optimizer instantiation.
    """
    def __init__(
        self,
        net: nn.Module,
        learning_rate: float,
        lambda_l2: float,
        base_lr: float = 1e-4,
    ):
        self.net = net
        self.learning_rate = learning_rate
        self.lambda_l2 = lambda_l2
        self.base_lr = base_lr
        self.optimizer = build_optimizer(
            model=self.net,
            lr=self.learning_rate,
            weight_decay=self.lambda_l2,
            base_lr=self.base_lr,
        )

    def get_optimizer(self) -> optim.AdamW:
        return self.optimizer
