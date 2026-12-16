"""JEPA-native Multi-View Latent Epipolar Evidence Aggregator (replacing handcrafted tri-state rules).

Design Philosophy (JEPA-Native Latent Evidence):
  - Instead of handcrafted scalar heuristics (hard depth thresholds `is_free/is_surface/is_unknown`
    or fixed linear `recency = linspace(0.5, 1.0)`), 3D anchor points q_i are projected into
    historical camera frames to sample dense JEPA latent features f_{i,l} = Z_t^{fmap}[l](u_{i,l})
    alongside continuous camera-ray geometry (log-range, unit viewing ray, relative timestamp).
  - Multi-view attention weights alpha_{i,l} are learned directly in joint latent-ray space
    (strictly masked to in-FoV views), pooling:
      1. Attended JEPA latent mean:         f_bar_i = sum_l alpha_{i,l} f_{i,l}
      2. Multi-view latent dispersion:       sigma_i = sqrt(sum_l alpha_{i,l} (f_{i,l} - f_bar_i)^2 + eps)
      3. O(T) multi-view cosine agreement:   c_i     = ||sum_l alpha_{i,l} f_hat_{i,l}||_2^2 in [0, 1]
      4. Multi-view parallax diversity:      p_i     = 1 - ||sum_l alpha_{i,l} d_{world,i,l}||_2
    In pure-RGB JEPA space, a point lying on an actual obstacle surface exhibits high multi-view
    latent agreement (low dispersion), whereas free-space or occluded points exhibit parallax
    disagreement — allowing Free / Surface / Unknown belief to emerge natively in latent space.
  - Strict Out-of-FoV Zero-Leakage: Anchors unseen by all historical cameras receive ONLY a
    learned `unseen_prior` embedding, with `any_in_fov` strictly gating all JEPA (`ctx_proj`)
    and epipolar evidence pathways to 0.0.
  - Controlled `use_depth` Ablation: When `use_depth=False` (default), `history.depth` is never
    accessed (strictly depth-invariant). When `use_depth=True`, a zero-initialized continuous
    signed-margin residual adapter injects metric depth evidence into the exact same latent pipeline.

JEPA 原生多视角潜空间极线证据聚合器（兼容原 `TriStateEvidenceAggregator` 接口与视场外零泄漏约束）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.geometry import invert_se3, project_points, transform_points
from topobelief.core.types import LatentContext, ObservationHistory


class LatentEpipolarEvidenceAggregator(nn.Module):
    """JEPA-native multi-view latent epipolar evidence aggregator for 3D curve anchors.

    中文说明：
    - 作用：`LatentEpipolarEvidenceAggregator` 核心模块类（继承自 `nn.Module`），将 3D 锚点投影到历史多视角 JEPA 潜空间特征图，通过可学习视角注意力与多视角潜变量一致性（均值、方差/离散度、余弦一致性、视差角）隐式推断可见性与遮挡信念，消除人工硬编码三态规则。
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
        self.context_dim = context_dim
        self.evidence_dim = evidence_dim
        self.surface_tol = surface_tol
        self.max_depth = max_depth
        self.use_depth = use_depth
        self.out_dim = evidence_dim

        # Learned unseen-space prior token (strictly independent of ctx_proj / JEPA feature maps)
        self.unseen_prior = nn.Parameter(torch.zeros(evidence_dim))

        # Continuous camera-ray geometry encoder: [z/max_depth, log1p(z)/log1p(max_depth), dir_cam(3), rel_t]
        self.ray_geo_dim = 6
        self.ray_geo_encoder = nn.Sequential(
            nn.Linear(self.ray_geo_dim, evidence_dim),
            nn.LayerNorm(evidence_dim),
            nn.GELU(),
        )

        # Controlled metric depth-prior residual adapter (only used when use_depth=True)
        # Input: [smooth_signed_margin, abs_margin_exp, valid_depth]
        self.depth_prior_adapter = nn.Sequential(
            nn.Linear(3, evidence_dim),
            nn.GELU(),
            nn.Linear(evidence_dim, evidence_dim),
        )
        nn.init.normal_(self.depth_prior_adapter[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.depth_prior_adapter[-1].bias)

        # Learned multi-view attention scorer over [f_jepa_proj, ray_geo] (replaces fixed linspace recency)
        self.view_jepa_key = nn.Linear(context_dim, evidence_dim)
        self.view_attn_scorer = nn.Sequential(
            nn.Linear(evidence_dim * 2, evidence_dim // 2),
            nn.GELU(),
            nn.Linear(evidence_dim // 2, 1),
        )

        # JEPA attended latent projection (kept as `ctx_proj` Sequential with Linear at [0] for compatibility)
        self.ctx_proj = nn.Sequential(
            nn.Linear(context_dim, evidence_dim),
            nn.LayerNorm(evidence_dim),
        )

        # Multi-view latent epipolar consistency & epistemic uncertainty encoder:
        # Input: [pooled_ray_geo(E), latent_std_summary(2), cosine_agreement(1), parallax_div(1), vis_frac(1)]
        self.epipolar_proj = nn.Sequential(
            nn.Linear(evidence_dim + 5, evidence_dim),
            nn.LayerNorm(evidence_dim),
            nn.GELU(),
        )

        # Fallback ray-only projection when z_t.feature_map is absent (e.g., Stage 1 teacher-only pass)
        self.ray_only_proj = nn.Sequential(
            nn.Linear(evidence_dim + 2, evidence_dim),
            nn.LayerNorm(evidence_dim),
            nn.GELU(),
        )

    def _encode_ray_geometry(
        self,
        pts_cam: torch.Tensor,
        z_pt: torch.Tensor,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode continuous per-view camera-ray geometry [B, T, M, evidence_dim].

        中文说明：
        - 作用：将 3D 锚点在各历史相机坐标系下的连续射线几何编码为潜空间向量，替代人工离散阈值。
        - 输入：`pts_cam` (torch.Tensor)、`z_pt` (torch.Tensor)、`T` (int)、`device`、`dtype`。
        - 输出：`torch.Tensor`，形状 `[B, T, M, evidence_dim]`。
        - 计算方法：拼接归一化深度、对数深度、单位视线方向与相对时间戳并通过 MLP 投影。
        """
        B, _, M, _ = pts_cam.shape
        z_clamped = z_pt.clamp(min=0.0, max=self.max_depth)
        z_lin = z_clamped / max(self.max_depth, 1e-3)
        z_log = torch.log1p(z_clamped) / float(torch.log1p(torch.tensor(self.max_depth)).item())
        dir_cam = pts_cam / pts_cam.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        if T > 1:
            rel_t = torch.linspace(-1.0, 0.0, T, device=device, dtype=dtype).view(1, T, 1, 1)
        else:
            rel_t = torch.zeros(1, 1, 1, 1, device=device, dtype=dtype)
        rel_t_exp = rel_t.expand(B, T, M, 1)
        ray_raw = torch.cat(
            [z_lin.unsqueeze(-1), z_log.unsqueeze(-1), dir_cam, rel_t_exp],
            dim=-1,
        )  # [B, T, M, 6]
        return self.ray_geo_encoder(ray_raw)

    def forward(
        self,
        anchor_pts: torch.Tensor,
        history: ObservationHistory | None,
        z_t: LatentContext | None,
    ) -> torch.Tensor:
        """Compute JEPA-native multi-view epipolar latent evidence [B, S, Q, N, evidence_dim].

        中文说明：
        - 作用：执行 `LatentEpipolarEvidenceAggregator.forward` 前向推理，聚合多视角 JEPA 潜特征与极线一致性证据。
        - 输入：`anchor_pts` (torch.Tensor)、`history` (ObservationHistory | None)、`z_t` (LatentContext | None)。
        - 输出：`torch.Tensor`，形状 `[B, S, Q, N, evidence_dim]`。
        - 计算方法：将 3D 锚点投影到历史多视角相机，双线性采样 JEPA 稠密特征图，通过视场掩码注意力聚合潜特征均值、方差、余弦一致性与视差角，并严格门控视场外区域。
        """
        B, S, Q, N, _ = anchor_pts.shape
        device = anchor_pts.device
        dtype = anchor_pts.dtype
        M = S * Q * N

        prior = self.unseen_prior.to(device=device, dtype=dtype).view(1, 1, 1, 1, -1).expand(
            B, S, Q, N, self.evidence_dim
        )
        if history is None:
            return prior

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
        )  # [B, T, M]
        in_fov_f = in_fov.to(dtype)
        any_in_fov = in_fov.any(dim=1).to(dtype).reshape(B, S, Q, N, 1)  # [B, S, Q, N, 1]
        vis_frac = in_fov_f.mean(dim=1, keepdim=False)  # [B, M]

        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(B * T, M, 1, 2)

        # Continuous ray geometry embedding in latent space [B, T, M, E]
        ray_feat = self._encode_ray_geometry(pts_cam, z_pt, T, device, dtype)

        # Controlled metric depth-prior ablation: strictly untouched when use_depth=False
        if self.use_depth and history.depth is not None:
            depth_flat = history.depth.reshape(B * T, 1, H_img, W_img)
            sampled_depth = F.grid_sample(
                depth_flat, grid, mode="bilinear", padding_mode="border", align_corners=True
            ).reshape(B, T, M)
            valid_depth = (sampled_depth > 0.05) & (sampled_depth < self.max_depth)
            obs_valid = in_fov & valid_depth
            depth_diff = sampled_depth - z_pt
            # Smooth continuous signed margin & surface proximity (no hard step thresholds)
            tol = max(self.surface_tol, 1e-3)
            signed_margin = torch.where(
                obs_valid, torch.tanh(depth_diff / (2.0 * tol)), torch.zeros_like(depth_diff)
            )
            surf_prox = torch.where(
                obs_valid,
                torch.exp(-((depth_diff / tol) ** 2).clamp(max=20.0)),
                torch.zeros_like(depth_diff),
            )
            depth_raw = torch.stack([signed_margin, surf_prox, obs_valid.to(dtype)], dim=-1)
            ray_feat = ray_feat + self.depth_prior_adapter(depth_raw)

        # World-frame viewing ray directions for multi-view parallax diversity
        cam_origins = history.cam_poses[:, :, :3, 3].unsqueeze(2)  # [B, T, 1, 3]
        ray_world = pts_exp - cam_origins
        dir_world = ray_world / ray_world.norm(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, T, M, 3]

        if z_t is not None and z_t.feature_map is not None:
            fmap = z_t.feature_map  # [B, T, d, Hp, Wp]
            d = fmap.shape[2]
            fmap_flat = fmap.reshape(B * T, d, fmap.shape[3], fmap.shape[4])
            sampled_jepa = F.grid_sample(
                fmap_flat, grid, mode="bilinear", padding_mode="zeros", align_corners=True
            )  # [B*T, d, M, 1]
            sampled_jepa = sampled_jepa.squeeze(-1).transpose(1, 2).reshape(B, T, M, d)

            # Channel adaptation if upstream backbone feature_map dim differs from context_dim
            if d != self.context_dim:
                sampled_jepa = F.adaptive_avg_pool1d(
                    sampled_jepa.reshape(B * T * M, 1, d), self.context_dim
                ).reshape(B, T, M, self.context_dim)

            # Learned multi-view attention weights (strictly masked to in-FoV views)
            jepa_key = self.view_jepa_key(sampled_jepa)  # [B, T, M, E]
            attn_logits = self.view_attn_scorer(
                torch.cat([jepa_key, ray_feat], dim=-1)
            ).squeeze(-1)  # [B, T, M]
            attn_logits = attn_logits.masked_fill(~in_fov, -1e4)
            alpha = torch.softmax(attn_logits, dim=1) * in_fov_f
            alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp(min=1e-6)  # [B, T, M]
            alpha_u = alpha.unsqueeze(-1)  # [B, T, M, 1]

            # 1. Attended JEPA latent mean
            jepa_mean = (sampled_jepa * alpha_u).sum(dim=1)  # [B, M, C]

            # 2. Multi-view latent epistemic dispersion (variance across visible views)
            diff = sampled_jepa - jepa_mean.unsqueeze(1)
            jepa_var = ((diff ** 2) * alpha_u).sum(dim=1)  # [B, M, C]
            jepa_std = torch.sqrt(jepa_var + 1e-6)
            std_mean = jepa_std.mean(dim=-1, keepdim=True)  # [B, M, 1]
            std_max = jepa_std.amax(dim=-1, keepdim=True)   # [B, M, 1]

            # 3. O(T) exact multi-view latent cosine agreement: ||sum_l alpha_l * f_hat_l||^2 in [0, 1]
            jepa_unit = F.normalize(sampled_jepa, dim=-1, eps=1e-6)
            mean_unit = (jepa_unit * alpha_u).sum(dim=1)  # [B, M, C]
            cos_agreement = (mean_unit ** 2).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)  # [B, M, 1]

            # 4. Multi-view viewing-angle parallax diversity: 1 - ||sum_l alpha_l * d_world_l||
            mean_dir = (dir_world * alpha_u).sum(dim=1)
            parallax_div = (1.0 - mean_dir.norm(dim=-1, keepdim=True)).clamp(0.0, 1.0)  # [B, M, 1]

            # Pooled ray geometry
            ray_pooled = (ray_feat * alpha_u).sum(dim=1)  # [B, M, E]

            epipolar_in = torch.cat(
                [ray_pooled, std_mean, std_max, cos_agreement, parallax_div, vis_frac.unsqueeze(-1)],
                dim=-1,
            ).reshape(B, S, Q, N, self.evidence_dim + 5)

            jepa_ev = self.ctx_proj(jepa_mean.reshape(B, S, Q, N, self.context_dim))
            epi_ev = self.epipolar_proj(epipolar_in)
            # Strictly gate all observed evidence by any_in_fov -> zero leakage into unseen space
            return prior + any_in_fov * (jepa_ev + epi_ev)

        # Fallback when z_t is None (e.g., Stage 1 teacher-only or unit tests without z_t)
        fov_w = in_fov_f / in_fov_f.sum(dim=1, keepdim=True).clamp(min=1e-6)
        fov_w_u = fov_w.unsqueeze(-1)
        ray_pooled = (ray_feat * fov_w_u).sum(dim=1)  # [B, M, E]
        mean_dir = (dir_world * fov_w_u).sum(dim=1)
        parallax_div = (1.0 - mean_dir.norm(dim=-1, keepdim=True)).clamp(0.0, 1.0)
        ray_summary = torch.cat(
            [ray_pooled, parallax_div, vis_frac.unsqueeze(-1)], dim=-1
        ).reshape(B, S, Q, N, self.evidence_dim + 2)
        return prior + any_in_fov * self.ray_only_proj(ray_summary)


# Backward-compatible alias so all existing configs, imports, and tests continue to work seamlessly.
TriStateEvidenceAggregator = LatentEpipolarEvidenceAggregator
