"""Abstract base interfaces for Section 4.3 Continuous Relative Topological Probe.

曲线间隙探针、锚点选择器与证据聚合器的抽象基类定义。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.types import (
    ClearanceOutput,
    CurveQuery,
    LatentContext,
    ObservationHistory,
)


class BaseAnchorSelector(nn.Module, ABC):
    """Selects N monotonic curve anchors s_i in (0, 1) and 3D points q_i = gamma(s_i).

    中文说明：`BaseAnchorSelector` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def select(
        self,
        z_t: Optional[LatentContext],
        scene_codes: torch.Tensor,
        query: CurveQuery,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (anchor_s [B, S, Q, N], anchor_pts [B, S, Q, N, 3]).

        中文：实现 `BaseAnchorSelector.select` 核心逻辑。
        """


class BaseClearanceProbe(nn.Module, ABC):
    """Evaluates continuous signed minimum clearance m_hat_psi along queried 3D curves.

    中文说明：`BaseClearanceProbe` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def forward(
        self,
        scene_codes: torch.Tensor,
        query: CurveQuery,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> ClearanceOutput:
        """Compute ClearanceOutput for scene_codes [B, S, N_g, d_g] and CurveQuery.

        中文：执行 `BaseClearanceProbe.forward` 前向计算并返回对应特征或预测张量。
        """
