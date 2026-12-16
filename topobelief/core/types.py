"""Global strongly-typed tensor contracts for TopoBelief.

Tensor dimension conventions:
    B: batch size
    T: history length (frames)
    S: number of coupled scenario samples
    K: number of candidate observer maneuvers
    H: future prediction horizon steps
    N: number of curve anchors
    Q: number of curve queries
    P: number of control points per curve (P=2 for LOS, P>=3 for corridors)

全局张量契约数据类定义（ObservationHistory、LatentContext、CoupledScenarios、CurveQuery、StrategicDecision 等）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch


@dataclass
class ObservationHistory:
    """Online observation history h_t.

    中文说明：
    - 作用：`ObservationHistory` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`to`。
    """

    rgb: torch.Tensor              # [B, T, 3, H_img, W_img]
    depth: torch.Tensor            # [B, T, 1, H_img, W_img] (meters)
    cam_poses: torch.Tensor        # [B, T, 4, 4] camera-to-world extrinsics T_WC
    cam_intrinsics: torch.Tensor   # [B, 3, 3] camera intrinsics K
    observer_state: torch.Tensor   # [B, 9] (p^O, v^O, euler)
    target_hist: torch.Tensor      # [B, T, 7] (p^T, v^T, yaw)
    target_valid: torch.Tensor     # [B, T] bool mask (y_t != empty)
    dynamic_mask: torch.Tensor     # [B, T, 1, H_img, W_img] dynamic target mask M

    def to(self, device: torch.device | str) -> "ObservationHistory":
        """Execute `to`.

        中文说明：
        - 作用：实现 `ObservationHistory.to` 功能逻辑。
        - 输入：`device` (torch.device | str)。
        - 输出：`'ObservationHistory'` 类型结果。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
        """
        return ObservationHistory(
            rgb=self.rgb.to(device),
            depth=self.depth.to(device),
            cam_poses=self.cam_poses.to(device),
            cam_intrinsics=self.cam_intrinsics.to(device),
            observer_state=self.observer_state.to(device),
            target_hist=self.target_hist.to(device),
            target_valid=self.target_valid.to(device),
            dynamic_mask=self.dynamic_mask.to(device),
        )


@dataclass
class LatentContext:
    """Section 4.1 observed static scene latent context Z_t.

    中文说明：
    - 作用：`LatentContext` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    tokens: torch.Tensor                        # [B, N_tok, d]
    spatial_coords: torch.Tensor                # [B, N_tok, 3] 3D ray reference coordinates
    feature_map: Optional[torch.Tensor] = None  # [B, T, d, Hp, Wp] dense 2D JEPA feature grid
    static_token_mask: Optional[torch.Tensor] = None  # [B, N_tok] float mask (1=static, 0=dynamic)


@dataclass
class CoupledScenarios:
    """Section 4.2 STC-Flow jointly sampled S physical scenarios omega^{(j)}.

    中文说明：
    - 作用：`CoupledScenarios` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    scene_codes: torch.Tensor      # [B, S, N_g, d_g] hidden scene codes xi^{G,(j)}
    target_trajs: torch.Tensor     # [B, S, H, d_x] multimodal future target trajectories X^{T,(j)}


@dataclass
class CurveQuery:
    """Section 4.3 unified curve query (line-of-sight L or recovery corridor gamma).

    中文说明：
    - 作用：`CurveQuery` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    ctrl_points: torch.Tensor      # [B, Q, P, 3] (LOS: P=2, corridor: P>=3)
    curve_type: str                # "los" or "corridor"


@dataclass
class ClearanceOutput:
    """Section 4.3 topological probe output.

    中文说明：
    - 作用：`ClearanceOutput` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    min_clearance: torch.Tensor    # [B, S, Q] minimum signed clearance m_hat_psi
    anchor_s: torch.Tensor         # [B, S, Q, N] anchor parameters s_i in (0, 1)
    anchor_pts: torch.Tensor       # [B, S, Q, N, 3] anchor 3D coordinates q_i
    cover_radius: torch.Tensor     # [B, S, Q] cover radius upper bound h_gamma
    anchor_clearances: Optional[torch.Tensor] = None  # [B, S, Q, N] per-anchor clearances
    confidence: Optional[torch.Tensor] = None         # [B, S, Q] corridor visibility/confidence


@dataclass
class ObstaclePrimitives:
    """Closed collision body primitives for analytical SDF & privileged teacher T_eta.

            Boxes are parameterized as [cx, cy, cz, hx, hy, hz, yaw].
            Cylinders are parameterized as [cx, cy, cz, radius, half_height].

    中文说明：
    - 作用：`ObstaclePrimitives` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`to`。
    """

    boxes: torch.Tensor            # [B, M_box, 7]
    box_valid: torch.Tensor        # [B, M_box] bool
    cylinders: torch.Tensor        # [B, M_cyl, 5]
    cyl_valid: torch.Tensor        # [B, M_cyl] bool

    def to(self, device: torch.device | str) -> "ObstaclePrimitives":
        """Execute `to`.

        中文说明：
        - 作用：实现 `ObstaclePrimitives.to` 功能逻辑。
        - 输入：`device` (torch.device | str)。
        - 输出：`'ObstaclePrimitives'` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        return ObstaclePrimitives(
            boxes=self.boxes.to(device),
            box_valid=self.box_valid.to(device),
            cylinders=self.cylinders.to(device),
            cyl_valid=self.cyl_valid.to(device),
        )


@dataclass
class CandidateManeuverSet:
    """Section 4.4 candidate observer maneuvers A_t^{cand} and multi-homotopy recovery corridors.

    中文说明：
    - 作用：`CandidateManeuverSet` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    trajectories: torch.Tensor                    # [B, K, H, 3] observer 3D positions
    velocities: torch.Tensor                      # [B, K, H, 3] observer 3D velocities
    yaws: torch.Tensor                            # [B, K, H] observer yaw angles
    effort_costs: torch.Tensor                    # [B, K] control/smoothness effort cost
    corridor_ctrl: Optional[torch.Tensor] = None  # [B, K, S, M_cor, P_cor, 3] recovery corridors
    transition_cost: Optional[torch.Tensor] = None  # [B, K, K] switching cost A -> A' at split_step


@dataclass
class StrategicDecision:
    """Output of the strategic branch evaluator for online execution.

    中文说明：
    - 作用：`StrategicDecision` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    best_idx: torch.Tensor         # [B] index of optimal maneuver A_t^{O*}
    scores: torch.Tensor           # [B, K] strategic value score per candidate
    best_trajectory: torch.Tensor  # [B, H, 3] selected maneuver trajectory
    best_yaw: torch.Tensor         # [B, H] selected maneuver yaw
    diagnostics: Dict[str, torch.Tensor] = field(default_factory=dict)
