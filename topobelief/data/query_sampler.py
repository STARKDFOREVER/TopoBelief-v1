"""Section 4.3 Topological Curve Query Sampler: LOS rays, critical-tangency rays, corridors & consistency pairs.

面向 1-Lipschitz 曲线探针训练的视线（LOS）与弯曲走廊临界相切查询采样器。
"""

from __future__ import annotations

from typing import Dict

import torch

from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.core.types import ObstaclePrimitives


class TopoQuerySampler:
    """Samples diverse LOS, near-tangency, homotopy corridor, and geometric-consistency curve queries.

    中文说明：
    - 作用：`TopoQuerySampler` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`sample_los_and_tangency`、`sample_homotopy_corridors`、`sample_consistency_pairs`。
    """

    def __init__(
        self,
        num_los_queries: int = 16,
        num_corridor_queries: int = 8,
        num_sdf_samples: int = 32,
        jitter_std: float = 2.0,
    ) -> None:
        self.num_los_queries = num_los_queries
        self.num_corridor_queries = num_corridor_queries
        self.num_sdf_samples = num_sdf_samples
        self.jitter_std = jitter_std

    def sample_los_and_tangency(
        self,
        obs_pos: torch.Tensor,
        tgt_pos: torch.Tensor,
        obstacles: ObstaclePrimitives,
    ) -> Dict[str, torch.Tensor]:
        """Sample Q line-of-sight rays [B, Q, 2, 3] including actual LOS + perturbed near-tangency rays.

        中文说明：
        - 作用：实现 `TopoQuerySampler.sample_los_and_tangency` 功能逻辑。
        - 输入：`obs_pos` (torch.Tensor)、`tgt_pos` (torch.Tensor)、`obstacles` (ObstaclePrimitives)。
        - 输出：`Dict[str, torch.Tensor]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        B = obs_pos.shape[0]
        Q = self.num_los_queries
        device, dtype = obs_pos.device, obs_pos.dtype

        # Ray 0 is exact observer -> target LOS; remaining Q-1 explore nearby occluded/tangency rays
        starts = obs_pos[:, None, :].expand(B, Q, 3).clone()
        ends = tgt_pos[:, None, :].expand(B, Q, 3).clone()

        if Q > 1:
            n_jit = Q - 1
            starts[:, 1:] = starts[:, 1:] + torch.randn(B, n_jit, 3, device=device, dtype=dtype) * (
                0.5 * self.jitter_std
            )
            ends[:, 1:] = ends[:, 1:] + torch.randn(B, n_jit, 3, device=device, dtype=dtype) * self.jitter_std
            starts[:, 1:, 2] = starts[:, 1:, 2].clamp(0.4, 4.5)
            ends[:, 1:, 2] = ends[:, 1:, 2].clamp(0.4, 4.5)

        ctrl_points = torch.stack([starts, ends], dim=-2)  # [B, Q, 2, 3]
        gt_min_c, gt_crit_s = compute_curve_min_clearance(
            ctrl_points, obstacles, num_samples=self.num_sdf_samples
        )
        return {
            "ctrl_points": ctrl_points,
            "gt_min_clearance": gt_min_c,
            "gt_crit_s": gt_crit_s,
        }

    def sample_homotopy_corridors(
        self,
        obs_pos: torch.Tensor,
        tgt_pos: torch.Tensor,
        obstacles: ObstaclePrimitives,
    ) -> Dict[str, torch.Tensor]:
        """Sample Q quadratic Bezier recovery corridors [B, Q, 3, 3] spanning left/right/vertical homotopy classes.

        中文说明：
        - 作用：实现 `TopoQuerySampler.sample_homotopy_corridors` 功能逻辑。
        - 输入：`obs_pos` (torch.Tensor)、`tgt_pos` (torch.Tensor)、`obstacles` (ObstaclePrimitives)。
        - 输出：`Dict[str, torch.Tensor]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        B = obs_pos.shape[0]
        Q = self.num_corridor_queries
        device, dtype = obs_pos.device, obs_pos.dtype

        starts = obs_pos[:, None, :].expand(B, Q, 3)
        ends = tgt_pos[:, None, :].expand(B, Q, 3)
        mid = 0.5 * (starts + ends)

        rel = ends - starts
        lat = torch.stack([-rel[..., 1], rel[..., 0], torch.zeros_like(rel[..., 2])], dim=-1)
        lat = lat / torch.linalg.norm(lat, dim=-1, keepdim=True).clamp(min=1e-4)

        offsets = torch.linspace(-2.5, 2.5, Q, device=device, dtype=dtype).view(1, Q, 1)
        z_jit = torch.randn(B, Q, 1, device=device, dtype=dtype) * 0.5
        mid_ctrl = mid + lat * offsets + torch.cat([torch.zeros_like(z_jit), torch.zeros_like(z_jit), z_jit], dim=-1)
        mid_ctrl[..., 2] = mid_ctrl[..., 2].clamp(0.5, 4.5)

        ctrl_points = torch.stack([starts, mid_ctrl, ends], dim=-2)  # [B, Q, 3, 3]
        gt_min_c, gt_crit_s = compute_curve_min_clearance(
            ctrl_points, obstacles, num_samples=self.num_sdf_samples
        )
        return {
            "ctrl_points": ctrl_points,
            "gt_min_clearance": gt_min_c,
            "gt_crit_s": gt_crit_s,
        }

    def sample_consistency_pairs(self, ctrl_points: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Construct reversal, sub-segment concatenation, and shared-point consistency queries for L_geo.

        中文说明：
        - 作用：实现 `TopoQuerySampler.sample_consistency_pairs` 功能逻辑。
        - 输入：`ctrl_points` (torch.Tensor)。
        - 输出：`Dict[str, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        # ctrl_points: [B, Q, 2, 3]
        p0 = ctrl_points[..., 0, :]
        p1 = ctrl_points[..., 1, :]
        pm = 0.5 * (p0 + p1)

        ctrl_rev = torch.stack([p1, p0], dim=-2)          # [B, Q, 2, 3]
        ctrl_part1 = torch.stack([p0, pm], dim=-2)        # [B, Q, 2, 3]
        ctrl_part2 = torch.stack([pm, p1], dim=-2)        # [B, Q, 2, 3]
        ctrl_concat = torch.stack([p0, pm, p1], dim=-2)   # [B, Q, 3, 3]

        # Another curve passing through the exact same midpoint pm (orthogonal perturbation)
        delta = 0.4 * (p1 - p0)
        perp = torch.stack([-delta[..., 1], delta[..., 0], torch.zeros_like(delta[..., 2])], dim=-1)
        ctrl_shared_b = torch.stack([pm - perp, pm, pm + perp], dim=-2)  # [B, Q, 3, 3]

        return {
            "ctrl_rev": ctrl_rev,
            "ctrl_part1": ctrl_part1,
            "ctrl_part2": ctrl_part2,
            "ctrl_concat": ctrl_concat,
            "ctrl_shared_b": ctrl_shared_b,
            "shared_pt": pm,
        }
