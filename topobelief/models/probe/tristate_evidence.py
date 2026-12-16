"""Multi-frame evidence aggregator with decoupled `use_depth` switch (default: pure RGB latent).

Design Philosophy (Decoupled Switch Route):
  - `use_depth=False` (Default — Pure-RGB World Model): Projects 3D anchor points q_i into
    historical camera frames, encodes pure camera-frustum visibility + viewing ray depth z_{i,l},
    and bilinearly samples pure-RGB JEPA latent feature maps at u_{i,l}. Never reads depth maps.
  - `use_depth=True` (Depth-Prior Ablation): Additionally compares ray depth z_{i,l} against
    measured depth D_l(u_{i,l}) to construct explicit metric tri-state observability markers
    (Free / Surface / Unknown) + signed depth margin.
Both modes use identical 4-D projection heads and parameter counts for a strictly controlled ablation.

解耦式三态（Free/Surface/Unknown）视觉证据聚合器，支持视场外（Out-of-FoV）零泄漏门控与可选深度先验。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.geometry import invert_se3, project_points, transform_points
from topobelief.core.types import LatentContext, ObservationHistory


class TriStateEvidenceAggregator(nn.Module):
    """Projects 3D anchor points q_i into historical frames: u_{i,l} = Pi_K(T_{C_l W} q_i).

    中文说明：
    - 作用：`TriStateEvidenceAggregator` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(
        self,
        context_dim: int = 128,
        evidence_dim: int = 64,
        surface_tol: float = 0.25,
        max_depth: float = 20.0,
        use_depth: bool = False,
    ) -> None:
        super().__init__()
        self.surface_tol = surface_tol
        self.max_depth = max_depth
        self.use_depth = use_depth
        self.tri_proj = nn.Sequential(
            nn.Linear(4, evidence_dim),
            nn.LayerNorm(evidence_dim),
            nn.GELU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(context_dim, evidence_dim),
            nn.LayerNorm(evidence_dim),
        )
        self.out_dim = evidence_dim

    def forward(
        self,
        anchor_pts: torch.Tensor,
        history: ObservationHistory | None,
        z_t: LatentContext | None,
    ) -> torch.Tensor:
        """Compute per-anchor geometric + bilinearly sampled JEPA evidence [B, S, Q, N, evidence_dim].

        中文说明：
        - 作用：执行 `TriStateEvidenceAggregator.forward` 神经网络前向推理。
        - 输入：`anchor_pts` (torch.Tensor)、`history` (ObservationHistory | None)、`z_t` (LatentContext | None)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, S, Q, N, _ = anchor_pts.shape
        device = anchor_pts.device
        dtype = anchor_pts.dtype
        M = S * Q * N

        if history is None:
            tri_feat = torch.zeros(B, S, Q, N, 4, device=device, dtype=dtype)
            tri_feat[..., 2] = 1.0  # Unknown
            return self.tri_proj(tri_feat)

        T = history.rgb.shape[1]
        _, _, _, H_img, W_img = history.rgb.shape
        pts_flat = anchor_pts.reshape(B, M, 3)

        T_CW = invert_se3(history.cam_poses)  # [B, T, 4, 4]
        pts_exp = pts_flat[:, None].expand(B, T, M, 3)
        pts_cam = transform_points(T_CW, pts_exp)  # [B, T, M, 3]

        K_exp = history.cam_intrinsics[:, None].expand(B, T, 3, 3)
        uv, z_pt = project_points(pts_cam, K_exp)  # [B, T, M, 2], [B, T, M]

        u_norm = 2.0 * (uv[..., 0] / max(W_img - 1, 1)) - 1.0
        v_norm = 2.0 * (uv[..., 1] / max(H_img - 1, 1)) - 1.0
        in_fov = (
            (z_pt > 0.05)
            & (u_norm >= -1.0)
            & (u_norm <= 1.0)
            & (v_norm >= -1.0)
            & (v_norm <= 1.0)
        )

        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(B * T, M, 1, 2)
        recency = torch.linspace(0.5, 1.0, T, device=device, dtype=dtype).view(1, T, 1)
        recency = recency / recency.sum(dim=1, keepdim=True)

        if self.use_depth and history.depth is not None:
            depth_flat = history.depth.reshape(B * T, 1, H_img, W_img)
            sampled_depth = F.grid_sample(
                depth_flat, grid, mode="bilinear", padding_mode="border", align_corners=True
            ).reshape(B, T, M)

            valid_depth = (sampled_depth > 0.05) & (sampled_depth < self.max_depth)
            obs_valid = in_fov & valid_depth
            depth_diff = sampled_depth - z_pt  # > 0 => anchor is in front of surface (Free)

            is_free = (obs_valid & (depth_diff > self.surface_tol)).to(dtype)
            is_surface = (obs_valid & (depth_diff.abs() <= self.surface_tol)).to(dtype)
            is_unknown = 1.0 - torch.clamp(is_free + is_surface, 0.0, 1.0)

            p_free = (is_free * recency).sum(dim=1)
            p_surf = (is_surface * recency).sum(dim=1)
            p_unk = (is_unknown * recency).sum(dim=1)
            mean_margin = (
                torch.where(obs_valid, depth_diff.clamp(-5.0, 5.0), torch.zeros_like(depth_diff))
                * recency
            ).sum(dim=1)
            tri_feat = torch.stack([p_free, p_surf, p_unk, mean_margin], dim=-1)
        else:
            # Pure-RGB mode: frustum observability + camera-frame ray range (no depth sensor)
            in_fov_f = in_fov.to(dtype)
            p_in_fov = (in_fov_f * recency).sum(dim=1)
            p_out_fov = 1.0 - p_in_fov
            norm_z = (z_pt.clamp(0.0, self.max_depth) / self.max_depth) * in_fov_f
            mean_z = (norm_z * recency).sum(dim=1)
            parallax_cov = in_fov_f.mean(dim=1)
            tri_feat = torch.stack([p_in_fov, p_out_fov, mean_z, parallax_cov], dim=-1)

        ev = self.tri_proj(tri_feat.reshape(B, S, Q, N, 4))

        # Bilinearly sample dense 2D pure-RGB JEPA feature map at projected pixel locations u_{i,l}
        if z_t is not None and z_t.feature_map is not None:
            fmap = z_t.feature_map  # [B, T, d, Hp, Wp]
            d = fmap.shape[2]
            fmap_flat = fmap.reshape(B * T, d, fmap.shape[3], fmap.shape[4])
            sampled_jepa = F.grid_sample(
                fmap_flat, grid, mode="bilinear", padding_mode="zeros", align_corners=True
            )  # [B*T, d, M, 1]
            sampled_jepa = sampled_jepa.squeeze(-1).transpose(1, 2).reshape(B, T, M, d)
            any_in_fov = in_fov.any(dim=1).to(dtype).reshape(B, S, Q, N, 1)
            fov_w = in_fov.to(dtype) * recency
            fov_w = fov_w / fov_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            jepa_agg = (sampled_jepa * fov_w.unsqueeze(-1)).sum(dim=1).reshape(B, S, Q, N, d)
            # Gate out-of-FOV anchors strictly to 0 so ctx_proj bias/LayerNorm never leaks into unseen space
            ev = ev + any_in_fov * self.ctx_proj(jepa_agg)

        return ev
