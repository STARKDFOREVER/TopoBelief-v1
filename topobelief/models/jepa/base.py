"""Abstract base interfaces for Section 4.1 Dense RGB-D JEPA.

场景编码器、视角条件预测器与 JEPA 损失的抽象基类定义。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.types import LatentContext, ObservationHistory


class BaseSceneEncoder(nn.Module, ABC):
    """Encodes multi-frame RGB-D observation history h_t into static scene context Z_t.

    中文说明：
    - 作用：`BaseSceneEncoder` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`encode`。
    """

    @abstractmethod
    def encode(self, history: ObservationHistory) -> LatentContext:
        """Encode observation history into LatentContext (tokens + 3D spatial_coords).

        中文说明：
        - 作用：实现 `BaseSceneEncoder.encode` 功能逻辑。
        - 输入：`history` (ObservationHistory)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """


class BaseLatentPredictor(nn.Module, ABC):
    """Predicts future / novel-view scene latent tokens conditioned on SE(3) delta pose.

    中文说明：
    - 作用：`BaseLatentPredictor` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`predict`。
    """

    @abstractmethod
    def predict(
        self,
        z_t: LatentContext,
        delta_pose: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target tokens [B, N_tok, d] under relative camera motion delta_pose [B, 4, 4].

        中文说明：
        - 作用：实现 `BaseLatentPredictor.predict` 功能逻辑。
        - 输入：`z_t` (LatentContext)、`delta_pose` (torch.Tensor)、`delta_t` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """


class BaseJEPALoss(nn.Module, ABC):
    """Computes masked prediction loss and anti-collapse regularization.

    中文说明：
    - 作用：`BaseJEPALoss` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    @abstractmethod
    def forward(
        self,
        pred_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        context_tokens: torch.Tensor,
        static_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return total JEPA loss and metric dictionary.

        中文说明：
        - 作用：执行 `BaseJEPALoss.forward` 神经网络前向推理。
        - 输入：`pred_tokens` (torch.Tensor)、`target_tokens` (torch.Tensor)、`context_tokens` (torch.Tensor)、`static_mask` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
