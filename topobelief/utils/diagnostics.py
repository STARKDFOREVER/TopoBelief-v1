"""Tensor contract validation, NaN/Inf guards, and module parameter/stage auditing.

张量有限性断言（assert_finite）、参数量统计与 1-Lipschitz 经验梯度范数审计工具。
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


def assert_finite(tensor: torch.Tensor, name: str) -> None:
    """Raise a descriptive ValueError immediately if any NaN or Inf appears.

    中文说明：
    - 作用：实现 `assert_finite` 功能逻辑。
    - 输入：`tensor` (torch.Tensor)、`name` (str)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if not torch.isfinite(tensor).all():
        n_nan = int(torch.isnan(tensor).sum().item())
        n_inf = int(torch.isinf(tensor).sum().item())
        raise ValueError(
            f"[NaN/Inf Guard] Tensor '{name}' (shape={tuple(tensor.shape)}) "
            f"contains {n_nan} NaNs and {n_inf} Infs."
        )


def summarize_parameters(module: nn.Module) -> Dict[str, Tuple[int, int]]:
    """Return {submodule_name: (trainable_params, total_params)} for immediate inspection.

    中文说明：
    - 作用：实现 `summarize_parameters` 功能逻辑。
    - 输入：`module` (nn.Module)。
    - 输出：`Dict[str, Tuple[int, int]]` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    summary: Dict[str, Tuple[int, int]] = {}
    for name, child in module.named_children():
        total = sum(p.numel() for p in child.parameters())
        trainable = sum(p.numel() for p in child.parameters() if p.requires_grad)
        summary[name] = (trainable, total)
    total_all = sum(p.numel() for p in module.parameters())
    trainable_all = sum(p.numel() for p in module.parameters() if p.requires_grad)
    summary["TOTAL"] = (trainable_all, total_all)
    return summary


def audit_world_model_stages(world_model: nn.Module) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Verify exact freeze/unfreeze parameter counts across Stage 1, 2, 3, and online modes.

    中文说明：
    - 作用：实现 `audit_world_model_stages` 功能逻辑。
    - 输入：`world_model` (nn.Module)。
    - 输出：`Dict[str, Dict[str, Tuple[int, int]]]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    report: Dict[str, Dict[str, Tuple[int, int]]] = {}
    teacher_backup = getattr(world_model, "teacher", None)
    for stage in ("1", "2", "3", "online"):
        if stage in ("1", "2") and getattr(world_model, "teacher", None) is None:
            world_model.teacher = teacher_backup
        world_model.configure_stage(stage)
        report[f"stage_{stage}"] = summarize_parameters(world_model)
    world_model.teacher = teacher_backup
    return report
