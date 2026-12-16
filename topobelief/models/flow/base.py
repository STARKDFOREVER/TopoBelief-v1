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

    中文说明：
    - 作用：`BasePrivilegedTeacher` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`encode_gt`。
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

        中文说明：
        - 作用：实现 `BasePrivilegedTeacher.encode_gt` 功能逻辑。
        - 输入：`gt_obstacles` (Optional[ObstaclePrimitives])、`ref_origin` (Optional[torch.Tensor])、`history` (Optional[ObservationHistory])、`privileged_visual_tokens` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """


class BaseCoupledVelocityField(nn.Module, ABC):
    """Conditional velocity field v_phi(u_s, s, Z_t, target_hist) over joint (xi^G, X^T) space.

    中文说明：
    - 作用：`BaseCoupledVelocityField` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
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

        中文说明：
        - 作用：执行 `BaseCoupledVelocityField.forward` 神经网络前向推理。
        - 输入：`scene_s` (torch.Tensor)、`traj_s` (torch.Tensor)、`s` (torch.Tensor)、`z_t` (LatentContext)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """


class BaseCoupledFlow(nn.Module, ABC):
    """Coupled flow matching engine supporting OT-CFM training and deterministic ODE sampling.

    中文说明：
    - 作用：`BaseCoupledFlow` 核心模块类（继承自 `nn.Module, ABC`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`compute_loss`、`sample`。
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

        中文说明：
        - 作用：实现 `BaseCoupledFlow.compute_loss` 功能逻辑。
        - 输入：`gt_scene_codes` (torch.Tensor)、`gt_target_trajs` (torch.Tensor)、`z_t` (LatentContext)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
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

        中文说明：
        - 作用：执行 `BaseCoupledFlow.sample` 条件多模态采样。
        - 输入：`z_t` (LatentContext)、`num_scenarios` (int)、`ode_steps` (int)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`CoupledScenarios` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
