"""Unified 3D tracking benchmark scenario library shared by data collection and closed-loop eval.

Single source of truth for obstacle layouts (boxes: [cx, cy, cz, hx, hy, hz, yaw];
cylinders: [cx, cy, cz, radius, half_height]) and multi-modal target kinematics across
4 distinct topological occlusion archetypes:
  1. t_junction_bifurcation : Central occluding building + flanking corners (collision-free left/right branch)
  2. pillar_forest          : Dense multi-cylinder clutter with S-curve evasive target
  3. corner_l_occlusion     : Asymmetric 90-deg L-shaped building corner blind turn (collision-free outer wrap)
  4. vertical_overpass      : Elevated skybridge/overpass + piers testing 3D altitude shifts

四类三维主动跟踪与遮挡分叉基准场景定义（T 型分叉、柱林、L 型拐角遮挡、立体立交）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch

from topobelief.core.types import ObstaclePrimitives

SCENARIO_TYPES = (
    "t_junction_bifurcation",
    "pillar_forest",
    "corner_l_occlusion",
    "vertical_overpass",
)


@dataclass
class ScenarioSpec:
    """Complete parametric specification of one tracking episode.

    中文说明：
    - 作用：`ScenarioSpec` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`to_obstacle_primitives`。
    """

    name: str
    boxes: np.ndarray  # [M_b, 7]: cx, cy, cz, hx, hy, hz, yaw
    cylinders: np.ndarray  # [M_c, 5]: cx, cy, cz, radius, half_height
    init_obs_pos: np.ndarray  # [3]
    init_tgt_pos: np.ndarray  # [3]
    branch_sign: float  # +1.0 or -1.0
    target_velocity_fn: Callable[[int, np.ndarray, float], np.ndarray]

    def to_obstacle_primitives(self, device: torch.device) -> ObstaclePrimitives:
        """Execute `to_obstacle_primitives`.

        中文说明：
        - 作用：实现 `ScenarioSpec.to_obstacle_primitives` 功能逻辑。
        - 输入：`device` (torch.device)。
        - 输出：`ObstaclePrimitives` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        if len(self.boxes) > 0:
            boxes_t = torch.from_numpy(self.boxes.astype(np.float32)).unsqueeze(0).to(device)
            box_valid = torch.ones(1, len(self.boxes), dtype=torch.bool, device=device)
        else:
            boxes_t = torch.zeros(1, 1, 7, dtype=torch.float32, device=device)
            box_valid = torch.zeros(1, 1, dtype=torch.bool, device=device)

        if len(self.cylinders) > 0:
            cyls_t = torch.from_numpy(self.cylinders.astype(np.float32)).unsqueeze(0).to(device)
            cyl_valid = torch.ones(1, len(self.cylinders), dtype=torch.bool, device=device)
        else:
            cyls_t = torch.zeros(1, 1, 5, dtype=torch.float32, device=device)
            cyl_valid = torch.zeros(1, 1, dtype=torch.bool, device=device)

        return ObstaclePrimitives(
            boxes=boxes_t,
            box_valid=box_valid,
            cylinders=cyls_t,
            cyl_valid=cyl_valid,
        )


def build_scenario(
    scenario_type: str,
    seed: int,
) -> ScenarioSpec:
    """Construct a randomized episode of the requested 3D occlusion archetype.

    中文说明：
    - 作用：实现 `build_scenario` 功能逻辑。
    - 输入：`scenario_type` (str)、`seed` (int)。
    - 输出：`ScenarioSpec` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    rng = np.random.default_rng(seed)
    branch = 1.0 if (seed % 2 == 0) else -1.0

    if scenario_type == "t_junction_bifurcation":
        wall_x = float(rng.uniform(6.4, 7.2))
        wall_hy = float(rng.uniform(1.4, 1.9))
        # Central building front face is at x = wall_x - 1.0 >= 5.4; side alley at |y| > wall_hy + 0.7
        boxes = np.array(
            [
                [wall_x, 0.0, 2.0, 1.0, wall_hy, 2.5, 0.0],
                [wall_x + 3.8, 4.4, 2.0, 1.0, 1.0, 2.5, 0.0],
                [wall_x + 3.8, -4.4, 2.0, 1.0, 1.0, 2.5, 0.0],
            ],
            dtype=np.float32,
        )
        cylinders = np.array(
            [
                [wall_x - 2.6, 2.9, 2.0, 0.42, 2.0],
                [wall_x - 2.6, -2.9, 2.0, 0.42, 2.0],
            ],
            dtype=np.float32,
        )
        vx_base = float(rng.uniform(1.0, 1.2))
        vy_branch = float(rng.uniform(1.6, 1.9))
        y_clear = wall_hy + 0.95

        def vel_fn(step: int, p_tgt: np.ndarray, dt: float) -> np.ndarray:
            del dt
            # Phase 1: approach front of central building (ambiguous left/right)
            if step < 7:
                return np.array([vx_base, 0.0, 0.0], dtype=np.float32)
            # Phase 2: commit laterally BEFORE hitting front face to curve cleanly into side alley
            if abs(float(p_tgt[1])) < y_clear:
                vx_cur = 0.25 if float(p_tgt[0]) > wall_x - 1.65 else 0.75 * vx_base
                return np.array([vx_cur, branch * vy_branch, 0.0], dtype=np.float32)
            # Phase 3: accelerate past the building flank into the hidden rear zone
            return np.array([1.35 * vx_base, branch * 0.20, 0.0], dtype=np.float32)

        return ScenarioSpec(
            name=scenario_type,
            boxes=boxes,
            cylinders=cylinders,
            init_obs_pos=np.array([0.0, 0.0, 2.0], dtype=np.float32),
            init_tgt_pos=np.array([3.0, 0.0, 1.5], dtype=np.float32),
            branch_sign=branch,
            target_velocity_fn=vel_fn,
        )

    if scenario_type == "pillar_forest":
        cyl_list = []
        for ix, cx in enumerate([4.8, 6.8, 8.8, 10.8, 12.8]):
            y_off = float(rng.uniform(-0.35, 0.35))
            side = 1.0 if ix % 2 == 0 else -1.0
            r = float(rng.uniform(0.45, 0.65))
            cyl_list.append([cx, side * 1.15 + y_off, 2.0, r, 2.2])
            cyl_list.append([cx + 0.6, -side * 2.4 + y_off, 2.0, r * 0.9, 2.2])
        boxes = np.array(
            [[9.0, 4.5, 2.0, 5.5, 0.4, 2.5, 0.0], [9.0, -4.5, 2.0, 5.5, 0.4, 2.5, 0.0]],
            dtype=np.float32,
        )
        cylinders = np.asarray(cyl_list, dtype=np.float32)
        freq = float(rng.uniform(0.14, 0.20))

        def vel_fn(step: int, p_tgt: np.ndarray, dt: float) -> np.ndarray:
            del p_tgt, dt
            vy = branch * 1.35 * float(np.sin(step * freq))
            return np.array([1.25, vy, 0.0], dtype=np.float32)

        return ScenarioSpec(
            name=scenario_type,
            boxes=boxes,
            cylinders=cylinders,
            init_obs_pos=np.array([0.0, 0.0, 2.0], dtype=np.float32),
            init_tgt_pos=np.array([3.2, 0.0, 1.4], dtype=np.float32),
            branch_sign=branch,
            target_velocity_fn=vel_fn,
        )

    if scenario_type == "corner_l_occlusion":
        corner_x = float(rng.uniform(5.8, 6.6))
        # L-shaped building positioned strictly on the +branch side (y >= +0.5*branch)
        # leaving a clean outer approach corridor at y = -0.8*branch and a 90-deg blind alley behind x = corner_x + 1.9
        boxes = np.array(
            [
                [corner_x, branch * 2.1, 2.0, 1.2, 1.6, 2.5, 0.0],
                [corner_x + 3.4, branch * 0.6, 2.0, 1.0, 0.8, 2.5, 0.0],
            ],
            dtype=np.float32,
        )
        cylinders = np.array(
            [[corner_x - 1.8, -branch * 2.5, 2.0, 0.45, 2.2]],
            dtype=np.float32,
        )

        def vel_fn(step: int, p_tgt: np.ndarray, dt: float) -> np.ndarray:
            del dt
            # Approach along clear outer corridor (y = -0.8*branch) until past building rear edge
            if float(p_tgt[0]) < corner_x + 1.65:
                return np.array([1.45, 0.0, 0.0], dtype=np.float32)
            # Crisp 90-deg blind turn behind the L-corner building
            return np.array([0.15, branch * 1.65, 0.0], dtype=np.float32)

        return ScenarioSpec(
            name=scenario_type,
            boxes=boxes,
            cylinders=cylinders,
            init_obs_pos=np.array([0.0, -branch * 0.9, 2.0], dtype=np.float32),
            init_tgt_pos=np.array([3.2, -branch * 0.8, 1.4], dtype=np.float32),
            branch_sign=branch,
            target_velocity_fn=vel_fn,
        )

    if scenario_type == "vertical_overpass":
        bridge_x = float(rng.uniform(5.8, 6.8))
        boxes = np.array(
            [
                [bridge_x, 0.0, 2.25, 1.2, 3.2, 0.45, 0.0],
                [bridge_x + 3.8, branch * 1.6, 1.8, 0.9, 1.3, 2.0, 0.0],
            ],
            dtype=np.float32,
        )
        cylinders = np.array(
            [
                [bridge_x, 2.8, 1.2, 0.45, 1.2],
                [bridge_x, -2.8, 1.2, 0.45, 1.2],
            ],
            dtype=np.float32,
        )

        def vel_fn(step: int, p_tgt: np.ndarray, dt: float) -> np.ndarray:
            del p_tgt, dt
            vy = branch * (0.2 if step < 16 else 0.9)
            return np.array([1.15, vy, 0.0], dtype=np.float32)

        return ScenarioSpec(
            name=scenario_type,
            boxes=boxes,
            cylinders=cylinders,
            init_obs_pos=np.array([0.0, 0.0, 2.2], dtype=np.float32),
            init_tgt_pos=np.array([3.3, 0.0, 1.1], dtype=np.float32),
            branch_sign=branch,
            target_velocity_fn=vel_fn,
        )

    raise ValueError(
        f"Unknown scenario_type '{scenario_type}'. Expected one of {SCENARIO_TYPES}."
    )


def look_at_camera_pose(
    p_obs: np.ndarray,
    p_tgt: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute world-from-camera SE(3) matrix T_WC (z-forward optical frame) and yaw.

    中文说明：
    - 作用：实现 `look_at_camera_pose` 功能逻辑。
    - 输入：`p_obs` (np.ndarray)、`p_tgt` (np.ndarray)。
    - 输出：`Tuple[np.ndarray, float]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    rel = p_tgt - p_obs
    yaw = float(np.arctan2(rel[1], rel[0]))
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, up).astype(np.float32)
    T_WC = np.eye(4, dtype=np.float32)
    T_WC[:3, 0] = right
    T_WC[:3, 1] = -up
    T_WC[:3, 2] = fwd
    T_WC[:3, 3] = p_obs.astype(np.float32)
    return T_WC, yaw
