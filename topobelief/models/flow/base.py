"""Abstract base interfaces for Section 4.2 STC-Flow (conditioned on Z_t and target_hist).

耦合流模型与特权场景教师的抽象接口定义。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.types import (
    CoupledScenarios,
    LatentContext,
    ObservationHistory,
    ObstaclePrimitives,
)


class BasePrivilegedTeacher(nn.Module, ABC):
    """Offline privileged scene teacher T_eta(G, I_priv) -> xi^G. Removed at online inference.

    中文说明：`BasePrivilegedTeacher` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def encode_gt(
        self,
        gt_obstacles: Optional[ObstaclePrimitives] = None,
        ref_origin: Optional[torch.Tensor] = None,
        history: Optional[ObservationHistory] = None,
        privileged_visual_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode privileged 3D geometry (primitives and/or RGB-D point cloud) into xi^G [B, N_g, d_g].

        中文：实现 `BasePrivilegedTeacher.encode_gt` 核心逻辑。
        """


class BaseCoupledVelocityField(nn.Module, ABC):
    """Conditional velocity field v_phi(u_s, s, Z_t, target_hist) over joint (xi^G, X^T) space.

    中文说明：`BaseCoupledVelocityField` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def forward(
        self,
        scene_s: torch.Tensor,
        traj_s: torch.Tensor,
        s: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict joint velocities (v_scene [B, N_g, d_g], v_traj [B, H, d_x]).

        中文：执行 `BaseCoupledVelocityField.forward` 前向计算并返回对应特征或预测张量。
        """


class BaseCoupledFlow(nn.Module, ABC):
    """Coupled flow matching engine supporting OT-CFM training and deterministic ODE sampling.

    中文说明：`BaseCoupledFlow` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    @abstractmethod
    def compute_loss(
        self,
        gt_scene_codes: torch.Tensor,
        gt_target_trajs: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute OT-CFM flow matching loss L_FM (Eq. 11).

        中文：计算或获取 `compute_loss` 对应的几何/张量/统计结果。
        """

    @abstractmethod
    def sample(
        self,
        z_t: LatentContext,
        num_scenarios: int = 16,
        ode_steps: int = 4,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> CoupledScenarios:
        """Parallel ODE integration returning S jointly coupled scenarios.

        中文：基于 `BaseCoupledFlow.` 执行多模态条件采样生成候选输出。
        """
