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

    中文说明：`BaseSceneEncoder` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def encode(self, history: ObservationHistory) -> LatentContext:
        """Encode observation history into LatentContext (tokens + 3D spatial_coords).

        中文：实现 `BaseSceneEncoder.encode` 核心逻辑。
        """


class BaseLatentPredictor(nn.Module, ABC):
    """Predicts future / novel-view scene latent tokens conditioned on SE(3) delta pose.

    中文说明：`BaseLatentPredictor` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def predict(
        self,
        z_t: LatentContext,
        delta_pose: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target tokens [B, N_tok, d] under relative camera motion delta_pose [B, 4, 4].

        中文：实现 `BaseLatentPredictor.predict` 核心逻辑。
        """


class BaseJEPALoss(nn.Module, ABC):
    """Computes masked prediction loss and anti-collapse regularization.

    中文说明：`BaseJEPALoss` 核心类实现，封装对应模块的状态、前向推理与接口契约。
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

        中文：执行 `BaseJEPALoss.forward` 前向计算并返回对应特征或预测张量。
        """
