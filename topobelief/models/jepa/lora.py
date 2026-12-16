"""Lightweight dependency-free LoRA & partial-block unfreezing utilities for DINOv3 / V-JEPA 2.

面向 V-JEPA 2 / DINOv3 等预训练视觉骨干的低秩适配（LoRA）与分层解冻工具。
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around an existing nn.Linear layer.

            Initializes B=0 so the adapted layer is strictly identical to the pretrained
            linear projection at training step 0.

    中文说明：
    - 作用：`LoRALinear` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`、`merge_weights`。
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)

        # Freeze base weights
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `LoRALinear.forward` 神经网络前向推理。
        - 输入：`x` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
        """
        base_out = self.base(x)
        lora_out = (self.lora_drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + self.scaling * lora_out

    def merge_weights(self) -> nn.Linear:
        """Fold LoRA delta into a standard nn.Linear for zero-overhead inference.

        中文说明：
        - 作用：实现 `LoRALinear.merge_weights` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`nn.Linear` 类型结果。
        - 计算方法：注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
        """
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            merged.weight.copy_(self.base.weight + delta.to(self.base.weight.dtype))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def _find_transformer_blocks(module: nn.Module) -> Optional[nn.ModuleList]:
    """Locate the main ViT block list (works for timm, DINOv2/v3, V-JEPA 2, HF ViT, PyTorch).

    中文说明：
    - 作用：实现 `_find_transformer_blocks` 功能逻辑。
    - 输入：`module` (nn.Module)。
    - 输出：`Optional[nn.ModuleList]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    for attr in ("blocks", "layers"):
        candidate = getattr(module, attr, None)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            return candidate
    encoder = getattr(module, "encoder", None)
    if encoder is not None:
        for attr in ("layer", "layers", "blocks"):
            candidate = getattr(encoder, attr, None)
            if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
                return candidate
    return None


def unfreeze_last_k_blocks(module: nn.Module, k: int = 2) -> int:
    """Freeze all parameters in `module` except the last `k` transformer blocks + final norm.

    中文说明：
    - 作用：实现 `unfreeze_last_k_blocks` 功能逻辑。
    - 输入：`module` (nn.Module)、`k` (int)。
    - 输出：`int` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    for p in module.parameters():
        p.requires_grad = False

    blocks = _find_transformer_blocks(module)
    unfrozen = 0
    if blocks is not None and k > 0:
        for blk in list(blocks)[-k:]:
            for p in blk.parameters():
                p.requires_grad = True
                unfrozen += p.numel()
    for norm_name in ("norm", "layernorm", "fc_norm"):
        norm = getattr(module, norm_name, None)
        if isinstance(norm, nn.Module):
            for p in norm.parameters():
                p.requires_grad = True
                unfrozen += p.numel()
    return unfrozen


def inject_lora(
    module: nn.Module,
    target_keywords: Iterable[str] = (
        "qkv",
        "q_proj",
        "k_proj",
        "v_proj",
        "out_proj",
        "proj",
        "query",
        "key",
        "value",
    ),
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    last_k_blocks: Optional[int] = None,
) -> Tuple[int, int]:
    """Freeze `module` and replace matching nn.Linear attention projections with LoRALinear.

            Returns:
                (num_replaced_layers, num_trainable_lora_params)

    中文说明：
    - 作用：实现 `inject_lora` 功能逻辑。
    - 输入：`module` (nn.Module)、`target_keywords` (Iterable[str])、`r` (int)、`alpha` (float)、`dropout` (float)、`last_k_blocks` (Optional[int])。
    - 输出：`Tuple[int, int]` 类型结果。
    - 计算方法：注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
    """
    for p in module.parameters():
        p.requires_grad = False

    targets: List[nn.Module] = [module]
    if last_k_blocks is not None and last_k_blocks > 0:
        blocks = _find_transformer_blocks(module)
        if blocks is not None:
            targets = list(blocks)[-last_k_blocks:]

    kw_tuple = tuple(target_keywords)
    replaced = 0
    trainable_params = 0

    for root in targets:
        for parent_name, parent in list(root.named_modules()):
            if isinstance(parent, LoRALinear):
                continue
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and not isinstance(child, LoRALinear):
                    full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                    if any(kw in child_name or kw in full_name for kw in kw_tuple):
                        lora_mod = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                        setattr(parent, child_name, lora_mod)
                        replaced += 1
                        trainable_params += lora_mod.lora_A.numel() + lora_mod.lora_B.numel()

    return replaced, trainable_params
