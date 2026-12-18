"""Unified 3D tracking benchmark scenario library shared by data collection and closed-loop eval (Route A: Static 3D Topology + High-Maneuverability Target).

Single source of truth for static 3D obstacle layouts (boxes: [cx, cy, cz, hx, hy, hz, yaw];
cylinders: [cx, cy, cz, radius, half_height]) and multi-modal high-maneuverability target kinematics
across 6 distinct topological occlusion archetypes:
  1. t_junction_bifurcation : Central occluding building + flanking corners (collision-free left/right branch)
  2. pillar_forest          : Dense multi-cylinder clutter with S-curve evasive target
  3. corner_l_occlusion     : Asymmetric 90-deg L-shaped building corner blind turn (collision-free outer wrap)
  4. vertical_overpass      : Elevated skybridge/overpass + piers testing 3D altitude shifts
  5. chained_urban_canyon   : Long-horizon (200-500 step) chained T-block -> narrow double-side gap -> L-corner blind turn
  6. chained_forest_overpass: Long-horizon (200-500 step) chained pillar forest -> 3D skybridge -> rear chicane evasion

六类三维主动跟踪与静态拓扑遮挡分叉基准场景定义（含 4 类经典单结构场景与 2 类长时域多遮挡串联场景）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch

from topobelief.core.types import ObstaclePrimitives

CLASSIC_SCENARIO_TYPES = (
    "t_junction_bifurcation",
    "pillar_forest",
    "corner_l_occlusion",
    "vertical_overpass",
)

LONG_HORIZON_SCENARIO_TYPES = (
    "chained_urban_canyon",
    "chained_forest_overpass",
)

SCENARIO_TYPES = CLASSIC_SCENARIO_TYPES + LONG_HORIZON_SCENARIO_TYPES


@dataclass
class ScenarioSpec:
    """Complete parametric specification of one static-topology 3D tracking episode."""

    name: str
    boxes: np.ndarray  # [M_b, 7]: cx, cy, cz, hx, hy, hz, yaw
    cylinders: np.ndarray  # [M_c, 5]: cx, cy, cz, radius, half_height
    init_obs_pos: np.ndarray  # [3]
    init_tgt_pos: np.ndarray  # [3]
    branch_sign: float  # +1.0 or -1.0
    target_velocity_fn: Callable[[int, np.ndarray, float], np.ndarray]

    def to_obstacle_primitives(self, device: torch.device) -> ObstaclePrimitives:
        """Convert static boxes and cylinders into batched ObstaclePrimitives."""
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
    """Construct a randomized episode of the requested 3D static-topology occlusion archetype."""
    rng = np.random.default_rng(seed)
    branch = 1.0 if (seed % 2 == 0) else -1.0

    if scenario_type == "t_junction_bifurcation":
        wall_x = float(rng.uniform(6.4, 7.2))
        wall_hy = float(rng.uniform(1.4, 1.9))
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
            if step < 7:
                return np.array([vx_base, 0.0, 0.0], dtype=np.float32)
            if abs(float(p_tgt[1])) < y_clear:
                vx_cur = 0.25 if float(p_tgt[0]) > wall_x - 1.65 else 0.75 * vx_base
                return np.array([vx_cur, branch * vy_branch, 0.0], dtype=np.float32)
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
            del step, dt
            if float(p_tgt[0]) < corner_x + 1.65:
                return np.array([1.45, 0.0, 0.0], dtype=np.float32)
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

    if scenario_type == "chained_urban_canyon":
        # Long-horizon static multi-occlusion course (200-500 steps):
        #   Stage 1 (x ~ 7m)  : Central T-junction bifurcation block
        #   Stage 2 (x ~ 14.5m): Double-sided narrow gap / archway (OA-VAT double-side occlusion)
        #   Stage 3 (x ~ 22.5m): Asymmetric L-corner blind turn + rear occluding block
        t_x = float(rng.uniform(6.6, 7.4))
        t_hy = float(rng.uniform(1.4, 1.8))
        gap_x = t_x + float(rng.uniform(7.2, 8.2))
        gap_half = float(rng.uniform(1.15, 1.45))  # clear central gap ~2.3-2.9m wide
        l_x = gap_x + float(rng.uniform(7.6, 8.6))
        branch2 = -branch if (seed % 4 >= 2) else branch

        boxes = np.array(
            [
                [t_x, 0.0, 2.0, 1.0, t_hy, 2.5, 0.0],                          # 0: T-junction center block
                [gap_x, gap_half + 1.5, 2.0, 1.1, 1.5, 2.5, 0.0],              # 1: narrow gap north wall
                [gap_x, -(gap_half + 1.5), 2.0, 1.1, 1.5, 2.5, 0.0],           # 2: narrow gap south wall
                [l_x, branch2 * 1.9, 2.0, 1.2, 1.5, 2.5, 0.0],                 # 3: L-corner main wing
                [l_x + 3.6, branch2 * 0.4, 2.0, 1.0, 0.9, 2.5, 0.0],           # 4: L-corner blind return
                [l_x + 8.0, -branch2 * 1.4, 2.0, 1.1, 1.7, 2.5, 0.0],          # 5: rear chicane block
                [16.0, 5.6, 2.2, 16.0, 0.6, 2.6, 0.0],                         # 6: canyon north boundary
                [16.0, -5.6, 2.2, 16.0, 0.6, 2.6, 0.0],                        # 7: canyon south boundary
            ],
            dtype=np.float32,
        )
        cylinders = np.array(
            [
                [t_x + 3.6, branch * 2.5, 2.0, 0.45, 2.2],
                [gap_x + 3.6, -branch * 1.3, 2.0, 0.48, 2.2],
                [l_x - 2.2, -branch2 * 2.4, 2.0, 0.45, 2.2],
                [l_x + 5.8, branch2 * 2.6, 2.0, 0.48, 2.2],
            ],
            dtype=np.float32,
        )
        y_clear_1 = t_hy + 1.05
        vx_fast = float(rng.uniform(1.25, 1.50))

        def vel_fn(step: int, p_tgt: np.ndarray, dt: float) -> np.ndarray:
            del dt
            x, y = float(p_tgt[0]), float(p_tgt[1])
            # Phase 1: approach & branch cleanly around T-block
            if x < t_x + 1.4:
                if x < t_x - 2.0:
                    return np.array([vx_fast, 0.0, 0.0], dtype=np.float32)
                if abs(y) < y_clear_1:
                    vx_c = 0.35 if x > t_x - 1.5 else 0.85 * vx_fast
                    return np.array([vx_c, branch * 1.85, 0.0], dtype=np.float32)
                return np.array([1.25 * vx_fast, 0.0, 0.0], dtype=np.float32)
            # Phase 2: converge back toward narrow gap centerline and accelerate through
            if x < gap_x + 2.0:
                vy_pull = float(np.clip(-1.1 * y, -1.7, 1.7))
                return np.array([vx_fast, vy_pull, 0.0], dtype=np.float32)
            # Phase 3: outer wrap around L-corner then sharp blind turn into rear alley
            if x < l_x + 1.6:
                y_outer = -branch2 * 1.2
                vy_align = float(np.clip(1.2 * (y_outer - y), -1.6, 1.6))
                return np.array([1.15 * vx_fast, vy_align, 0.0], dtype=np.float32)
            if x < l_x + 6.5:
                y_blind = branch2 * 2.6
                vy_turn = float(np.clip(1.4 * (y_blind - y), -1.9, 1.9))
                return np.array([0.85 * vx_fast, vy_turn, 0.0], dtype=np.float32)
            # Phase 4: high-maneuverability rear figure-8 evasion for 250-500 step horizons
            vy_evade = branch2 * 1.55 * float(np.sin(0.08 * step))
            vx_evade = 0.75 * float(np.cos(0.045 * step)) + 0.45
            return np.array([vx_evade, vy_evade, 0.0], dtype=np.float32)

        return ScenarioSpec(
            name=scenario_type,
            boxes=boxes,
            cylinders=cylinders,
            init_obs_pos=np.array([0.0, 0.0, 2.0], dtype=np.float32),
            init_tgt_pos=np.array([3.0, 0.0, 1.4], dtype=np.float32),
            branch_sign=branch,
            target_velocity_fn=vel_fn,
        )

    if scenario_type == "chained_forest_overpass":
        # Long-horizon static multi-occlusion 3D course (200-500 steps):
        #   Stage 1 (x ~ 5-13m) : Dense staggered pillar forest (intermittent occlusion)
        #   Stage 2 (x ~ 18.5m) : Elevated 3D skybridge overpass + piers (altitude shift)
        #   Stage 3 (x ~ 25-32m): Staggered urban blocks + rear S-curve evasion
        cyl_list = []
        for ix, cx in enumerate([5.2, 7.6, 10.0, 12.4]):
            y_off = float(rng.uniform(-0.3, 0.3))
            side = 1.0 if ix % 2 == 0 else -1.0
            r = float(rng.uniform(0.45, 0.60))
            cyl_list.append([cx, side * 1.15 + y_off, 2.0, r, 2.2])
            cyl_list.append([cx + 0.8, -side * 2.5 + y_off, 2.0, r * 0.9, 2.2])

        bridge_x = float(rng.uniform(17.8, 19.2))
        cyl_list.append([bridge_x, 2.9, 1.2, 0.48, 1.25])
        cyl_list.append([bridge_x, -2.9, 1.2, 0.48, 1.25])
        cyl_list.append([bridge_x + 5.8, -branch * 1.8, 2.0, 0.50, 2.2])

        boxes = np.array(
            [
                [bridge_x, 0.0, 2.35, 1.3, 3.4, 0.45, 0.0],                   # 0: 3D overpass deck
                [bridge_x + 4.4, branch * 1.7, 1.9, 1.0, 1.4, 2.1, 0.0],      # 1: post-bridge occluder
                [bridge_x + 9.2, -branch * 1.5, 2.0, 1.1, 1.6, 2.4, 0.0],     # 2: rear chicane block
                [17.0, 5.2, 2.2, 16.0, 0.5, 2.6, 0.0],                        # 3: north wall
                [17.0, -5.2, 2.2, 16.0, 0.5, 2.6, 0.0],                       # 4: south wall
            ],
            dtype=np.float32,
        )
        cylinders = np.asarray(cyl_list, dtype=np.float32)
        freq = float(rng.uniform(0.11, 0.16))
        vx_base = float(rng.uniform(1.20, 1.45))

        def vel_fn(step: int, p_tgt: np.ndarray, dt: float) -> np.ndarray:
            del dt
            x, y, z = float(p_tgt[0]), float(p_tgt[1]), float(p_tgt[2])
            # Stage 1: sinusoidal weave through pillar forest
            if x < 14.5:
                vy = branch * 1.45 * float(np.sin(step * freq))
                return np.array([vx_base, vy, 0.0], dtype=np.float32)
            # Stage 2: dip altitude under overpass & surge laterally after clearing bridge
            if x < bridge_x + 2.2:
                vy_c = float(np.clip(-0.9 * y, -1.2, 1.2))
                vz_c = float(np.clip(1.0 * (1.1 - z), -0.6, 0.6))
                return np.array([1.15 * vx_base, vy_c, vz_c], dtype=np.float32)
            # Stage 3: climb & weave around rear chicane blocks
            if x < bridge_x + 12.0:
                vy_ch = -branch * 1.35 * float(np.cos(0.10 * step))
                vz_up = float(np.clip(0.8 * (1.8 - z), -0.5, 0.5))
                return np.array([vx_base, vy_ch, vz_up], dtype=np.float32)
            # Stage 4: sustained 3D evasive oscillation for 300-500 step evaluation
            vy_ev = branch * 1.5 * float(np.sin(0.08 * step))
            vx_ev = 0.65 * float(np.cos(0.04 * step)) + 0.35
            vz_ev = 0.35 * float(np.sin(0.06 * step))
            return np.array([vx_ev, vy_ev, vz_ev], dtype=np.float32)

        return ScenarioSpec(
            name=scenario_type,
            boxes=boxes,
            cylinders=cylinders,
            init_obs_pos=np.array([0.0, 0.0, 2.2], dtype=np.float32),
            init_tgt_pos=np.array([3.2, 0.0, 1.4], dtype=np.float32),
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
    """Compute world-from-camera SE(3) matrix T_WC (z-forward optical frame) and yaw."""
    rel = p_tgt - p_obs
    yaw = float(np.arctan2(rel[1], rel[0]))
    z_cam = rel / (np.linalg.norm(rel) + 1e-6)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    x_cam = np.cross(z_cam, up_world)
    if np.linalg.norm(x_cam) < 1e-5:
        x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_cam = x_cam / (np.linalg.norm(x_cam) + 1e-6)
    y_cam = np.cross(z_cam, x_cam)
    R = np.stack([x_cam, y_cam, z_cam], axis=1).astype(np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = p_obs.astype(np.float32)
    return T, yaw
