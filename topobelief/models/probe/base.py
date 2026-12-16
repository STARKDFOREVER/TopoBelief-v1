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

    中文说明：
    - 作用：`BaseAnchorSelector` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`select`。
    """

    @abstractmethod
    def select(
        self,
        z_t: Optional[LatentContext],
        scene_codes: torch.Tensor,
        query: CurveQuery,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (anchor_s [B, S, Q, N], anchor_pts [B, S, Q, N, 3]).

        中文说明：
        - 作用：实现 `BaseAnchorSelector.select` 功能逻辑。
        - 输入：`z_t` (Optional[LatentContext])、`scene_codes` (torch.Tensor)、`query` (CurveQuery)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """


class BaseClearanceProbe(nn.Module, ABC):
    """Evaluates continuous signed minimum clearance m_hat_psi along queried 3D curves.

    中文说明：
    - 作用：`BaseClearanceProbe` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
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

        中文说明：
        - 作用：执行 `BaseClearanceProbe.forward` 神经网络前向推理。
        - 输入：`scene_codes` (torch.Tensor)、`query` (CurveQuery)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`ClearanceOutput` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
