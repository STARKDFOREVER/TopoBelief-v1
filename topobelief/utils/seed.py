"""Deterministic seeding utility across Python, NumPy, and PyTorch.

跨 Python / NumPy / PyTorch / CUDA 的确定性随机种子固定工具。
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments.

    中文说明：
    - 作用：实现 `seed_everything` 功能逻辑。
    - 输入：`seed` (int)、`deterministic` (bool)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
