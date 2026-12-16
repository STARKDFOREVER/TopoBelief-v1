"""Section 4.3 Topological Curve Query Sampler: Boundary-focused tangency mining, corridors & consistency pairs.

面向 1-Lipschitz 曲线探针训练的临界相切困难样本挖掘采样器：
在零等值面（|m(gamma)| < tangency_band）附近高密度采样视线与弯曲走廊，显著提升遮挡边界精度。
"""

from __future__ import annotations

from typing import Dict

import torch

from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.core.types import ObstaclePrimitives


class TopoQuerySampler:
    """Samples boundary-focused LOS, critical-tangency, homotopy corridor, and consistency queries.

    Upgrades blind Gaussian jitter with multi-scale + obstacle-boundary-targeted oversampling
    followed by stratified importance selection around the zero-level set |m(gamma)| ~ 0,
    directly improving probe accuracy near grazing occlusions.

    中文说明：
    - 作用：`TopoQuerySampler` 为 Stage 1/3 拓扑探针构造视线（LOS）、临界相切、多同伦弯曲走廊与几何一致性查询。
    - 核心方法：`sample_los_and_tangency`、`sample_homotopy_corridors`、`sample_consistency_pairs`。
    """

    def __init__(
        self,
        num_los_queries: int = 16,
        num_corridor_queries: int = 8,
        num_sdf_samples: int = 32,
        jitter_std: float = 2.0,
        oversample_factor: int = 3,
        tangency_band: float = 0.6,
    ) -> None:
        self.num_los_queries = num_los_queries
        self.num_corridor_queries = num_corridor_queries
        self.num_sdf_samples = num_sdf_samples
        self.jitter_std = jitter_std
        self.oversample_factor = max(int(oversample_factor), 1)
        self.tangency_band = float(tangency_band)

    def _select_stratified_tangency(
        self,
        ctrl_pool: torch.Tensor,
        gt_min_pool: torch.Tensor,
        gt_crit_pool: torch.Tensor,
        num_keep: int,
    ) -> Dict[str, torch.Tensor]:
        """Select `num_keep` rays per batch prioritizing exact LOS (idx 0) + near-tangency boundaries."""
        B, P_pool = gt_min_pool.shape
        if P_pool <= num_keep:
            return {
                "ctrl_points": ctrl_pool[:, :num_keep],
                "gt_min_clearance": gt_min_pool[:, :num_keep],
                "gt_crit_s": gt_crit_pool[:, :num_keep],
            }

        device = gt_min_pool.device
        # Priority score for candidate rays 1..P_pool-1:
        # High score for near-zero grazing rays (|m| < tangency_band), plus small diversity noise
        abs_m = gt_min_pool[:, 1:].abs()
        tangency_score = torch.exp(-abs_m / max(self.tangency_band, 1e-2))
        diversity_noise = 0.15 * torch.rand_like(tangency_score)
        priority = tangency_score + diversity_noise  # [B, P_pool - 1]

        _, top_rel = torch.topk(priority, k=num_keep - 1, dim=1)
        top_idx = top_rel + 1  # shift back to pool indices [1..P_pool-1]
        zero_idx = torch.zeros(B, 1, device=device, dtype=torch.long)
        sel_idx = torch.cat([zero_idx, top_idx], dim=1)  # [B, num_keep]

        ctrl_sel = torch.gather(
            ctrl_pool, 1, sel_idx[:, :, None, None].expand(B, num_keep, ctrl_pool.shape[2], 3)
        )
        min_sel = torch.gather(gt_min_pool, 1, sel_idx)
        crit_sel = torch.gather(gt_crit_pool, 1, sel_idx)
        return {
            "ctrl_points": ctrl_sel,
            "gt_min_clearance": min_sel,
            "gt_crit_s": crit_sel,
        }

    def sample_los_and_tangency(
        self,
        obs_pos: torch.Tensor,
        tgt_pos: torch.Tensor,
        obstacles: ObstaclePrimitives,
    ) -> Dict[str, torch.Tensor]:
        """Sample Q line-of-sight rays [B, Q, 2, 3] with boundary-focused critical-tangency mining.

        中文说明：
        - 作用：采样实际视线与临界相切查询射线，通过多尺度过采样与零等值面重要性筛选聚焦障碍物擦边区域。
        - 输入：`obs_pos` ([B, 3])、`tgt_pos` ([B, 3])、`obstacles` (ObstaclePrimitives)。
        - 输出：包含 `ctrl_points`、`gt_min_clearance`、`gt_crit_s` 的字典。
        - 计算方法：组合精确 LOS、近距离擦边扰动、障碍物边缘瞄准射线与广域探索射线，计算解析 SDF 并优先保留临界相切样本。
        """
        B = obs_pos.shape[0]
        Q = self.num_los_queries
        device, dtype = obs_pos.device, obs_pos.dtype

        if Q <= 1:
            ctrl_points = torch.stack([obs_pos[:, None, :], tgt_pos[:, None, :]], dim=-2)
            gt_min_c, gt_crit_s = compute_curve_min_clearance(
                ctrl_points, obstacles, num_samples=self.num_sdf_samples
            )
            return {
                "ctrl_points": ctrl_points,
                "gt_min_clearance": gt_min_c,
                "gt_crit_s": gt_crit_s,
            }

        P_pool = max(Q * self.oversample_factor, Q)
        n_cand = P_pool - 1

        starts = obs_pos[:, None, :].expand(B, P_pool, 3).clone()
        ends = tgt_pos[:, None, :].expand(B, P_pool, 3).clone()

        # Multi-scale perturbations: 40% tight grazing, 30% medium, 30% broad exploration
        n_tight = max(int(0.4 * n_cand), 1)
        n_med = max(int(0.3 * n_cand), 1)
        n_broad = max(n_cand - n_tight - n_med, 0)

        scales = torch.cat(
            [
                torch.full((n_tight,), 0.25 * self.jitter_std, device=device, dtype=dtype),
                torch.full((n_med,), 0.60 * self.jitter_std, device=device, dtype=dtype),
                torch.full((n_broad,), 1.00 * self.jitter_std, device=device, dtype=dtype),
            ],
            dim=0,
        )[:n_cand].view(1, n_cand, 1)

        starts[:, 1:] = starts[:, 1:] + torch.randn(B, n_cand, 3, device=device, dtype=dtype) * (
            0.5 * scales
        )
        ends[:, 1:] = ends[:, 1:] + torch.randn(B, n_cand, 3, device=device, dtype=dtype) * scales

        # Aim a subset of candidate rays near actual obstacle boundary corners/edges when present
        n_obs_aim = min(n_tight // 2, n_cand)
        if n_obs_aim > 0 and obstacles.boxes.shape[1] > 0:
            M_b = obstacles.boxes.shape[1]
            # Pick valid box centers + surface-offset edge points
            valid_f = obstacles.box_valid.to(dtype)  # [B, M_b]
            has_box = valid_f.sum(dim=1) > 0  # [B]
            if has_box.any():
                probs = valid_f + (~has_box).unsqueeze(-1).to(dtype)
                probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-6)
                b_idx = torch.multinomial(probs, num_samples=n_obs_aim, replacement=True)  # [B, n_obs_aim]
                box_sel = torch.gather(
                    obstacles.boxes, 1, b_idx.unsqueeze(-1).expand(B, n_obs_aim, 7)
                )
                center = box_sel[..., :3]
                half_ext = box_sel[..., 3:6]
                # Point slightly outside one random face/edge of the box -> near-zero grazing target
                signs = torch.where(
                    torch.rand(B, n_obs_aim, 3, device=device) > 0.5, 1.0, -1.0
                ).to(dtype)
                edge_pt = center + signs * (half_ext + 0.15)
                # Extend ray slightly past the grazing edge point from obs_pos
                ray_dir = edge_pt - obs_pos[:, None, :]
                grazing_end = obs_pos[:, None, :] + 1.35 * ray_dir
                # Replace the last n_obs_aim slots of the tight bucket where boxes are valid
                slot_start = 1
                slot_end = 1 + n_obs_aim
                mask_b = has_box.view(B, 1, 1)
                ends[:, slot_start:slot_end] = torch.where(
                    mask_b, grazing_end, ends[:, slot_start:slot_end]
                )
                starts[:, slot_start:slot_end] = torch.where(
                    mask_b,
                    obs_pos[:, None, :].expand(B, n_obs_aim, 3)
                    + torch.randn(B, n_obs_aim, 3, device=device, dtype=dtype) * 0.2,
                    starts[:, slot_start:slot_end],
                )

        starts[:, 1:, 2] = starts[:, 1:, 2].clamp(0.4, 4.5)
        ends[:, 1:, 2] = ends[:, 1:, 2].clamp(0.4, 4.5)

        ctrl_pool = torch.stack([starts, ends], dim=-2)  # [B, P_pool, 2, 3]
        gt_min_pool, gt_crit_pool = compute_curve_min_clearance(
            ctrl_pool, obstacles, num_samples=self.num_sdf_samples
        )
        return self._select_stratified_tangency(ctrl_pool, gt_min_pool, gt_crit_pool, num_keep=Q)

    def sample_homotopy_corridors(
        self,
        obs_pos: torch.Tensor,
        tgt_pos: torch.Tensor,
        obstacles: ObstaclePrimitives,
    ) -> Dict[str, torch.Tensor]:
        """Sample Q quadratic Bezier recovery corridors [B, Q, 3, 3] spanning left/right/vertical homotopy classes.

        中文说明：
        - 作用：采样跨越左/右/垂直多同伦拓扑类别的二次贝塞尔恢复走廊查询。
        - 输入：`obs_pos` ([B, 3])、`tgt_pos` ([B, 3])、`obstacles` (ObstaclePrimitives)。
        - 输出：包含 `ctrl_points`、`gt_min_clearance`、`gt_crit_s` 的字典。
        - 计算方法：在起止点中点施加横向与垂向（含立交桥上下穿）偏移构造贝塞尔控制点，并计算解析 SDF。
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
        # Include structured vertical offsets (overpass/underpass) alongside stochastic jitter
        z_struct = torch.linspace(-0.8, 1.2, Q, device=device, dtype=dtype).view(1, Q, 1)
        z_jit = z_struct + torch.randn(B, Q, 1, device=device, dtype=dtype) * 0.35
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
        - 作用：构造反向、分段拼接与共享交点曲线对，用于施加几何一致性约束 L_geo。
        - 输入：`ctrl_points` ([B, Q, 2, 3])。
        - 输出：包含反向、分段、拼接与正交相交曲线控制点及交点的字典。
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
