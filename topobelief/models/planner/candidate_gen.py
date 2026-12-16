"""Target-centric active-tracking maneuver generator aligned with Elastic-Tracker MINCO trajectories.

混合候选轨迹生成器，融合分叉机动原语库与 Action Expert 采样并生成走廊控制点。
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from topobelief.core.types import CandidateManeuverSet, CoupledScenarios


class CandidateManeuverGenerator:
    """Generates target-centric strategic active-tracking motion primitives A_t^{cand}:
              1. Standoff Hold (hover / decelerate)
              2. Pure Pursuit (track mean predicted target at desired standoff distance)
              3. Left / Right Lateral Peek (offset perpendicular to LOS to disambiguate building-edge bifurcations)
              4. Left / Right Orbital Arcs (swing around occluder corners while maintaining standoff radius)
              5. Altitude Climb / Vantage Shift (elevate to clear low occluders)

            Trajectories are parameterized via smooth cubic Hermite splines (C^1 continuous in position & velocity)
            matching Elastic-Tracker's MINCO polynomial execution layer.

    中文说明：
    - 作用：`CandidateManeuverGenerator` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_cubic_hermite_rollout`、`generate`。
    """

    def __init__(
        self,
        lateral_peeks: Tuple[float, ...] = (-3.5, -1.8, 0.0, 1.8, 3.5),
        orbit_angles_deg: Tuple[float, ...] = (-45.0, -25.0, 25.0, 45.0),
        alt_shifts: Tuple[float, ...] = (0.0, 1.5),
        dt: float = 0.2,
        horizon: int = 12,
        split_step: int = 4,
        desired_dist: float = 4.0,
        max_speed: float = 5.0,
        corridor_pts: int = 4,
        corridor_lateral_offsets: Tuple[float, ...] = (-2.0, 0.0, 2.0),
    ) -> None:
        self.lateral_peeks = lateral_peeks
        self.orbit_angles_deg = orbit_angles_deg
        self.alt_shifts = alt_shifts
        self.dt = dt
        self.horizon = horizon
        self.split_step = split_step
        self.desired_dist = desired_dist
        self.max_speed = max_speed
        self.corridor_pts = corridor_pts
        self.corridor_lateral_offsets = corridor_lateral_offsets

    @staticmethod
    def _cubic_hermite_rollout(
        p0: torch.Tensor,
        v0: torch.Tensor,
        p1: torch.Tensor,
        v1: torch.Tensor,
        T_total: float,
        H: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate C^1 cubic Hermite spline from (p0, v0) to (p1, v1) over H steps.

                        Args:
                            p0, v0, p1, v1: [B, K, 3]
                        Returns:
                            positions [B, K, H, 3], velocities [B, K, H, 3]

        中文说明：
        - 作用：实现 `CandidateManeuverGenerator._cubic_hermite_rollout` 功能逻辑。
        - 输入：`p0` (torch.Tensor)、`v0` (torch.Tensor)、`p1` (torch.Tensor)、`v1` (torch.Tensor)、`T_total` (float)、`H` (int)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        device, dtype = p0.device, p0.dtype
        u = torch.linspace(1.0 / H, 1.0, H, device=device, dtype=dtype).view(1, 1, H, 1)
        u2 = u * u
        u3 = u2 * u

        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2

        pos = (
            h00 * p0.unsqueeze(2)
            + h10 * (T_total * v0).unsqueeze(2)
            + h01 * p1.unsqueeze(2)
            + h11 * (T_total * v1).unsqueeze(2)
        )

        dh00 = (6.0 * u2 - 6.0 * u) / T_total
        dh10 = 3.0 * u2 - 4.0 * u + 1.0
        dh01 = (-6.0 * u2 + 6.0 * u) / T_total
        dh11 = 3.0 * u2 - 2.0 * u
        vel = (
            dh00 * p0.unsqueeze(2)
            + dh10 * v0.unsqueeze(2)
            + dh01 * p1.unsqueeze(2)
            + dh11 * v1.unsqueeze(2)
        )
        return pos, vel

    def generate(
        self,
        observer_state: torch.Tensor,
        scenarios: CoupledScenarios,
    ) -> CandidateManeuverSet:
        """Execute `generate`.

        中文说明：
        - 作用：实现 `CandidateManeuverGenerator.generate` 功能逻辑。
        - 输入：`observer_state` (torch.Tensor)、`scenarios` (CoupledScenarios)。
        - 输出：`CandidateManeuverSet` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        B = observer_state.shape[0]
        S = scenarios.target_trajs.shape[1]
        H = min(self.horizon, scenarios.target_trajs.shape[2])
        T_total = H * self.dt
        device, dtype = observer_state.device, observer_state.dtype

        p0 = observer_state[:, :3]      # [B, 3]
        v0 = observer_state[:, 3:6]     # [B, 3]

        mean_tgt_traj = scenarios.target_trajs[:, :, :H, :3].mean(dim=1)  # [B, H, 3]
        p_tgt_end = mean_tgt_traj[:, -1, :]  # [B, 3]
        v_tgt_end = (mean_tgt_traj[:, -1, :] - mean_tgt_traj[:, max(H - 2, 0), :]) / self.dt

        # Target-centric LOS basis (fwd: observer -> target, up: +z, lat: up x fwd)
        rel0 = p_tgt_end - p0
        fwd = rel0 / rel0.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 3).expand(B, 3)
        lat = torch.linalg.cross(up, fwd, dim=-1)
        lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        goal_positions = []
        goal_velocities = []

        # 1. Standoff hold / brake primitive
        goal_positions.append(p0 + 0.25 * v0 * T_total)
        goal_velocities.append(torch.zeros_like(v0))

        # 2. Lateral peek + altitude vantage primitives anchored at desired standoff behind target
        standoff_pt = p_tgt_end - self.desired_dist * fwd
        for dz in self.alt_shifts:
            for dy in self.lateral_peeks:
                p_goal = standoff_pt + dy * lat + dz * up
                # Clamp displacement by kinematic reachability (max_speed * T_total)
                disp = p_goal - p0
                dist = disp.norm(dim=-1, keepdim=True).clamp(min=1e-5)
                scale = (self.max_speed * T_total / dist).clamp(max=1.0)
                goal_positions.append(p0 + disp * scale)
                goal_velocities.append(v_tgt_end * 0.5)

        # 3. Orbital cornering primitives around p_tgt_end
        rad_vec = -self.desired_dist * fwd  # vector from target to nominal standoff
        for deg in self.orbit_angles_deg:
            rad = math.radians(deg)
            c, s = math.cos(rad), math.sin(rad)
            rot_x = c * rad_vec[:, 0] - s * rad_vec[:, 1]
            rot_y = s * rad_vec[:, 0] + c * rad_vec[:, 1]
            p_orb = p_tgt_end + torch.stack([rot_x, rot_y, rad_vec[:, 2]], dim=-1)
            disp = p_orb - p0
            dist = disp.norm(dim=-1, keepdim=True).clamp(min=1e-5)
            scale = (self.max_speed * T_total / dist).clamp(max=1.0)
            goal_positions.append(p0 + disp * scale)
            goal_velocities.append(v_tgt_end * 0.5)

        p1 = torch.stack(goal_positions, dim=1)   # [B, K, 3]
        v1 = torch.stack(goal_velocities, dim=1)  # [B, K, 3]
        K = p1.shape[1]

        p0_exp = p0[:, None, :].expand(B, K, 3)
        v0_exp = v0[:, None, :].expand(B, K, 3)
        trajectories, velocities = self._cubic_hermite_rollout(p0_exp, v0_exp, p1, v1, T_total, H)

        rel_traj = mean_tgt_traj[:, None, :, :] - trajectories
        yaws = torch.atan2(rel_traj[..., 1], rel_traj[..., 0])

        # Smoothness (integrated acceleration norm) + standoff error
        acc = (velocities[:, :, 1:, :] - velocities[:, :, :-1, :]) / self.dt
        smooth_cost = acc.norm(dim=-1).mean(dim=-1)
        end_dist = rel_traj[:, :, -1, :].norm(dim=-1)
        effort_costs = 0.08 * smooth_cost + 0.05 * (end_dist - self.desired_dist).abs()

        # Kinematic recourse switching cost C_switch(A -> A') at split_step
        sp = min(self.split_step - 1, H - 1)
        v_sp = velocities[:, :, sp, :]
        transition_cost = 0.05 * torch.cdist(v_sp, v_sp)

        # Multi-homotopy coarse recovery corridors [B, K, S, M_cor, P_cor, 3]
        p_obs_sp = trajectories[:, :, sp, :]
        p_tgt_s = scenarios.target_trajs[:, :, H - 1, :3]
        rel_cor = p_tgt_s[:, None, :, :] - p_obs_sp[:, :, None, :]
        fwd_c = rel_cor / rel_cor.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        up_c = up[:, None, None, :].expand_as(fwd_c)
        lat_c = torch.linalg.cross(up_c, fwd_c, dim=-1)
        lat_c = lat_c / lat_c.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        s_lin = torch.linspace(0.0, 1.0, self.corridor_pts, device=device, dtype=dtype)
        arch = torch.sin(math.pi * s_lin).view(1, 1, 1, 1, self.corridor_pts, 1)
        s_view = s_lin.view(1, 1, 1, 1, self.corridor_pts, 1)
        offsets = torch.tensor(self.corridor_lateral_offsets, device=device, dtype=dtype).view(
            1, 1, 1, -1, 1, 1
        )
        base_line = (
            (1.0 - s_view) * p_obs_sp[:, :, None, None, None, :]
            + s_view * p_tgt_s[:, None, :, None, None, :]
        )
        corridor_ctrl = base_line + arch * offsets * lat_c[:, :, :, None, None, :]

        return CandidateManeuverSet(
            trajectories=trajectories,
            velocities=velocities,
            yaws=yaws,
            effort_costs=effort_costs,
            corridor_ctrl=corridor_ctrl,
            transition_cost=transition_cost,
        )
