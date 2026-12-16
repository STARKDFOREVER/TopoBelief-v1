"""Unified checkpoint save/load helpers with metadata and config snapshots.

原子化 PyTorch 权重保存、加载与多阶段部分权重安全恢复工具。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str | Path,
    payload: Dict[str, Any],
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, float]] = None,
) -> Path:
    """Atomically save a checkpoint with optional epoch and validation metrics metadata.

    中文说明：
    - 作用：实现 `save_checkpoint` 功能逻辑。
    - 输入：`path` (str | Path)、`payload` (Dict[str, Any])、`epoch` (Optional[int])、`metrics` (Optional[Dict[str, float]])。
    - 输出：`Path` 类型结果。
    - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = dict(payload)
    if epoch is not None:
        bundle["epoch"] = int(epoch)
    if metrics is not None:
        bundle["metrics"] = {k: float(v) for k, v in metrics.items()}
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(bundle, tmp)
    tmp.replace(out)
    return out


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load a saved checkpoint dictionary cleanly.

    中文说明：
    - 作用：实现 `load_checkpoint` 功能逻辑。
    - 输入：`path` (str | Path)、`map_location` (str | torch.device)。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return torch.load(p, map_location=map_location, weights_only=False)
