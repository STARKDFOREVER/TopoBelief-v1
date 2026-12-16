"""Lightweight dependency-free LoRA, shared-base EMA cloning, weight merging & partial-block unfreezing utilities for DINOv2 / DINOv3 / V-JEPA 2.

面向 V-JEPA 2 / DINOv2 / DINOv3 等预训练视觉骨干的低秩适配（LoRA）、共享底座 EMA 克隆、推理期权重合并与分层解冻工具。
"""

from __future__ import annotations

import copy
import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around an existing nn.Linear layer.

            Initializes B=0 so the adapted layer is strictly identical to the pretrained
            linear projection at training step 0.

    中文说明：
    - 作用：`LoRALinear` 封装冻结的线性基座权重与可训练低秩适配器 `lora_A/lora_B`，零初始化保证步 0 恒等。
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
        - 作用：前向计算冻结线性基座输出与缩放低秩残差之和。
        - 输入：`x` (torch.Tensor)。
        - 输出：`torch.Tensor`。
        """
        base_out = self.base(x)
        lora_out = (self.lora_drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + self.scaling * lora_out

    def merge_weights(self) -> nn.Linear:
        """Fold LoRA delta into a standard nn.Linear for zero-overhead inference.

        中文说明：
        - 作用：将 LoRA 低秩增量合并进标准 `nn.Linear`，消除在线推理额外开销。
        - 输出：`nn.Linear`。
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
    """Locate the main ViT block list (works for timm, DINOv2/v3, V-JEPA 2, HF ViT, PyTorch)."""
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
    - 作用：冻结主干全部参数，仅解冻最后 `k` 层 Transformer Block 及最终 LayerNorm。
    - 输入：`module` (nn.Module)、`k` (int)。
    - 输出：解冻参数量 (`int`)。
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

    中文说明：
    - 作用：冻结 `module` 并将其注意力线性投影替换为 `LoRALinear`。
    - 输入：`module`、`target_keywords`、`r`、`alpha`、`dropout`、`last_k_blocks`。
    - 输出：`(替换层数, 可训练 LoRA 参数量)`。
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


def merge_lora_weights(module: nn.Module) -> int:
    """Recursively fold all LoRALinear layers in `module` into plain nn.Linear for zero-overhead inference.

    中文说明：
    - 作用：递归将模块内所有 `LoRALinear` 合并为标准 `nn.Linear`，加速 20–30 Hz 在线部署。
    - 输入：`module` (nn.Module)。
    - 输出：合并的层数 (`int`)。
    """
    merged_count = 0
    for parent in list(module.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge_weights())
                merged_count += 1
    return merged_count


def clone_lora_sharing_base(module: nn.Module) -> nn.Module:
    """Deep-copy `module` while sharing all frozen base weights (non-trainable tensors) in memory.

    Ideal for creating a JEPA EMA `target_encoder` around a LoRA-adapted ViT-L/Giant without
    duplicating gigabytes of frozen pretrained weights in VRAM.

    中文说明：
    - 作用：深拷贝模块并复用全部冻结基座参数张量，仅为可训练参数（如 LoRA A/B、适配器）分配独立副本，
      大幅节省 V-JEPA 2 / DINOv2/v3 的 EMA 目标编码器显存。
    - 输入：`module` (nn.Module)。
    - 输出：共享冻结基座的克隆模块 (`nn.Module`)。
    """
    memo: dict = {}
    for p in module.parameters():
        if not p.requires_grad:
            memo[id(p)] = p
    for b in module.buffers():
        memo[id(b)] = b
    return copy.deepcopy(module, memo)
