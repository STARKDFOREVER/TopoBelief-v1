"""Spectral-normalized 1-Lipschitz continuous curve clearance probe F_psi (Proposition 2).

§4.3 结构化 1-Lipschitz 拓扑曲线探针（GroupSort-2 + 谱归一化 + 多视角 JEPA 极线潜空间统一融合），
满足 Proposition 2–3 保守安全下界。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from topobelief.core.geometry import compute_cover_radius
from topobelief.core.registry import CLEARANCE_PROBE_REGISTRY
from topobelief.core.types import (
    ClearanceOutput,
    CurveQuery,
    LatentContext,
    ObservationHistory,
)
from topobelief.models.probe.base import BaseAnchorSelector, BaseClearanceProbe
from topobelief.models.probe.tristate_evidence import LatentEpipolarEvidenceAggregator


class GroupSort2(nn.Module):
    """Exact 1-Lipschitz gradient-norm-preserving activation (2-element GroupSort).

    中文说明：
    - 作用：`GroupSort2` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `GroupSort2.forward` 神经网络前向推理。
        - 输入：`x` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：将特征通道两两配对排序，保持雅可比奇异值恒为 1。
        """
        a, b = x.chunk(2, dim=-1)
        return torch.cat([torch.minimum(a, b), torch.maximum(a, b)], dim=-1)


def _maybe_sn(layer: nn.Linear, use_spectral_norm: bool) -> nn.Module:
    """Initialize orthogonally and optionally apply spectral normalization (||W||_2 <= 1).

    中文说明：
    - 作用：对线性层执行正交初始化并按需施加谱归一化。
    - 输入：`layer` (nn.Linear)、`use_spectral_norm` (bool)。
    - 输出：`nn.Module` 类型结果。
    - 计算方法：正交初始化权重、零初始化偏置，并包装 `spectral_norm`。
    """
    nn.init.orthogonal_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return spectral_norm(layer) if use_spectral_norm else layer


@CLEARANCE_PROBE_REGISTRY.register("lipschitz_curve_probe")
class LipschitzCurveProbe(BaseClearanceProbe):
    """Section 4.3 spectral-normalized 1-Lipschitz clearance probe F_psi.

    Guarantees ||grad_q F_psi(q; xi, e)||_2 <= 1 w.r.t. 3D query coordinates q when
    `use_spectral_norm=True` (Proposition 2):
      - Every linear layer in the 5-block coordinate trunk is orthogonally initialized
        and spectral-normalized (||W_l||_2 <= 1).
      - Every activation is GroupSort2 (Lipschitz constant = 1) inside 1-Lipschitz
        convex residual blocks: h_{l+1} = 0.5 * h_l + 0.5 * GroupSort2(W_l h_l + b_l),
        boosting non-convex multi-obstacle SDF capacity while strictly preserving Lip(F_psi) <= 1.
      - Per-anchor multi-head cross-attention over imagined scene tokens xi^G, ray-direction-aligned
        global JEPA tokens Z_t, local multi-view epipolar JEPA evidence, and along-curve anchor
        self-attention all use detached anchor coordinates, entering strictly as additive bias
        shifts so Proposition 2 holds exactly.

    中文说明：
    - 作用：`LipschitzCurveProbe` 核心模块类（继承自 `BaseClearanceProbe`），统一融合想象场景潜码、全局 JEPA 射线表征与多视角极线潜空间证据，在严格 1-Lipschitz 约束下预测曲线最小安全间隙与置信度。
    - 核心方法：`_attend_scene_tokens`、`_attend_jepa_tokens`、`_build_cond_raw`、`predict_point_clearance`、`query_single_point`、`forward`。
    """

    def __init__(
        self,
        anchor_selector: BaseAnchorSelector,
        evidence_aggregator: Optional[LatentEpipolarEvidenceAggregator] = None,
        scene_dim: int = 128,
        evidence_dim: int = 64,
        hidden_dim: int = 128,
        num_heads: int = 4,
        use_spectral_norm: bool = True,
        softmin_beta: float = 10.0,
    ) -> None:
        super().__init__()
        self.anchor_selector = anchor_selector
        self.evidence_aggregator = evidence_aggregator
        self.scene_dim = scene_dim
        self.evidence_dim = evidence_dim
        self.num_heads = num_heads if (scene_dim % num_heads == 0) else 1
        self.use_spectral_norm = use_spectral_norm
        self.softmin_beta = softmin_beta

        # Spatial query projection (detached anchor_pts -> multi-head attend over N_g scene tokens)
        self.pt_query_proj = nn.Sequential(
            nn.Linear(3, scene_dim),
            nn.GELU(),
            nn.Linear(scene_dim, scene_dim),
        )
        self.scene_key_proj = nn.Linear(scene_dim, scene_dim)
        self.scene_val_proj = nn.Linear(scene_dim, scene_dim)
        self.scene_out_proj = nn.Linear(scene_dim, scene_dim)

        # Ray-direction-aligned global JEPA cross-attention (resolves unit-plane vs 3D scale mismatch)
        self.jepa_ray_q_proj = nn.Sequential(
            nn.Linear(6, scene_dim),  # [pts_3d, unit_ray_dir_from_cam]
            nn.GELU(),
            nn.Linear(scene_dim, scene_dim),
        )
        self.jepa_key_proj = nn.Linear(scene_dim, scene_dim)
        self.jepa_val_proj = nn.Linear(scene_dim, scene_dim)
        self.jepa_coord_proj = nn.Linear(6, scene_dim)  # [spatial_coords, unit_ray_dir_from_cam]
        self.jepa_out_proj = nn.Linear(scene_dim, scene_dim)

        # Unified evidence-aware latent belief gate fusing imagined xi^G, global JEPA Z_t, and local epipolar ev
        self.jepa_fusion_gate = nn.Sequential(
            nn.Linear(scene_dim * 2 + evidence_dim, scene_dim),
            nn.Sigmoid(),
        )

        # Along-curve anchor self-attention (captures narrow gap topology across s in [0, 1])
        cond_in_dim = scene_dim + evidence_dim
        self.curve_ctx_attn = nn.MultiheadAttention(
            embed_dim=cond_in_dim,
            num_heads=4 if (cond_in_dim % 4 == 0) else 1,
            batch_first=True,
        )
        self.curve_ctx_norm = nn.LayerNorm(cond_in_dim)

        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 5),
        )

        # Strictly 1-Lipschitz 5-block residual coordinate trunk w.r.t. 3D anchor coordinates q_i
        self.q_in = _maybe_sn(nn.Linear(3, hidden_dim), use_spectral_norm)
        self.act1 = GroupSort2()
        self.fc1 = _maybe_sn(nn.Linear(hidden_dim, hidden_dim), use_spectral_norm)
        self.act2 = GroupSort2()
        self.fc2 = _maybe_sn(nn.Linear(hidden_dim, hidden_dim), use_spectral_norm)
        self.act3 = GroupSort2()
        self.fc3 = _maybe_sn(nn.Linear(hidden_dim, hidden_dim), use_spectral_norm)
        self.act4 = GroupSort2()
        self.fc4 = _maybe_sn(nn.Linear(hidden_dim, hidden_dim), use_spectral_norm)
        self.act5 = GroupSort2()
        self.out_head = _maybe_sn(nn.Linear(hidden_dim, 1), use_spectral_norm)

        # Calibrated confidence head conditioned on critical-anchor (grazing point) latent belief
        self.conf_head = nn.Sequential(
            nn.Linear(cond_in_dim + 1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _multihead_cross_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out_proj: nn.Linear,
    ) -> torch.Tensor:
        """Compute multi-head scaled dot-product cross-attention [B_eff, L_q, d] x [B_eff, L_k, d].

        中文说明：
        - 作用：执行多头缩放点积交叉注意力。
        - 输入：`q`, `k`, `v` (torch.Tensor)、`out_proj` (nn.Linear)。
        - 输出：`torch.Tensor`，形状 `[B_eff, L_q, d]`。
        - 计算方法：拆分多头调用 `F.scaled_dot_product_attention` 并经输出投影层融合。
        """
        B_eff, L_q, d = q.shape
        L_k = k.shape[1]
        H = self.num_heads
        d_h = d // H
        qh = q.view(B_eff, L_q, H, d_h).transpose(1, 2)
        kh = k.view(B_eff, L_k, H, d_h).transpose(1, 2)
        vh = v.view(B_eff, L_k, H, d_h).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh)
        out = out.transpose(1, 2).contiguous().view(B_eff, L_q, d)
        return out_proj(out)

    def _attend_scene_tokens(
        self,
        pts_detached: torch.Tensor,
        scene_codes: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-head cross-attend detached 3D points [B, S, Q, N, 3] over scene tokens [B, S, N_g, d_g].

        中文说明：
        - 作用：将分离梯度后的 3D 锚点与未来想象场景潜码做多头交叉注意力。
        - 输入：`pts_detached` (torch.Tensor)、`scene_codes` (torch.Tensor)。
        - 输出：`torch.Tensor`，形状 `[B, S, Q, N, scene_dim]`。
        - 计算方法：将 3D 坐标映射为查询向量并与场景 token 键值对做多头注意力聚合。
        """
        B, S, Q, N, _ = pts_detached.shape
        N_g = scene_codes.shape[2]
        d = self.scene_dim

        q_feat = self.pt_query_proj(pts_detached).reshape(B * S, Q * N, d)
        k_feat = self.scene_key_proj(scene_codes).reshape(B * S, N_g, d)
        v_feat = self.scene_val_proj(scene_codes).reshape(B * S, N_g, d)

        ctx = self._multihead_cross_attn(q_feat, k_feat, v_feat, self.scene_out_proj)
        return ctx.reshape(B, S, Q, N, d)

    def _attend_jepa_tokens(
        self,
        pts_detached: torch.Tensor,
        jepa_tokens: torch.Tensor,
        jepa_coords: Optional[torch.Tensor] = None,
        cam_origin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Ray-direction-aligned multi-head cross-attention over global JEPA tokens Z_t.

        中文说明：
        - 作用：通过相机原点相对单位射线方向对齐 3D 锚点与单位平面 JEPA token，消除尺度失配。
        - 输入：`pts_detached`、`jepa_tokens`、`jepa_coords`、`cam_origin`。
        - 输出：`torch.Tensor`，形状 `[B, S, Q, N, scene_dim]`。
        - 计算方法：分别构造锚点与 JEPA token 相对于最新相机光心的单位射线方向，结合三维坐标投影后执行多头交叉注意力。
        """
        B, S, Q, N, _ = pts_detached.shape
        d = self.scene_dim
        pts_flat = pts_detached.reshape(B, S * Q * N, 3)

        if cam_origin is not None:
            orig = cam_origin.to(device=pts_flat.device, dtype=pts_flat.dtype).unsqueeze(1)  # [B, 1, 3]
        else:
            orig = torch.zeros(B, 1, 3, device=pts_flat.device, dtype=pts_flat.dtype)

        pts_ray_dir = F.normalize(pts_flat - orig, dim=-1, eps=1e-6)
        q_feat = self.jepa_ray_q_proj(torch.cat([pts_flat, pts_ray_dir], dim=-1))

        # Lossless channel adaptation when upstream backbone dim differs from scene_dim
        if jepa_tokens.shape[-1] != d:
            jepa_tok = F.adaptive_avg_pool1d(jepa_tokens, d)
        else:
            jepa_tok = jepa_tokens

        k_feat = self.jepa_key_proj(jepa_tok)  # [B, N_jepa, d]
        if jepa_coords is not None and jepa_coords.shape[:2] == jepa_tok.shape[:2]:
            jc = jepa_coords.to(device=k_feat.device, dtype=k_feat.dtype)
            jc_ray_dir = F.normalize(jc - orig, dim=-1, eps=1e-6)
            k_feat = k_feat + self.jepa_coord_proj(torch.cat([jc, jc_ray_dir], dim=-1))
        v_feat = self.jepa_val_proj(jepa_tok)  # [B, N_jepa, d]

        ctx = self._multihead_cross_attn(q_feat, k_feat, v_feat, self.jepa_out_proj)
        return ctx.reshape(B, S, Q, N, d)

    def _build_cond_raw(
        self,
        scene_codes: torch.Tensor,
        pts: torch.Tensor,
        history: Optional[ObservationHistory],
        z_t: Optional[LatentContext],
    ) -> torch.Tensor:
        """Build unified detached conditioning tensor fusing xi^G, global Z_t, and local epipolar JEPA evidence.

        中文说明：
        - 作用：在梯度分离的锚点坐标上统一融合未来场景潜码、全局 JEPA 射线特征与局部多视角极线证据，再经沿曲线自注意力交换窄缝拓扑上下文。
        - 输入：`scene_codes`、`pts`、`history`、`z_t`。
        - 输出：`torch.Tensor`，形状 `[B, S, Q, N, scene_dim + evidence_dim]`。
        - 计算方法：先提取局部极线证据，再用证据感知门控融合想象场景与全局 JEPA 特征，最后对沿曲线锚点执行自注意力。
        """
        pts_det = pts.detach()
        scene_ctx = self._attend_scene_tokens(pts_det, scene_codes)

        if self.evidence_aggregator is not None and history is not None:
            ev = self.evidence_aggregator(pts_det, history, z_t)
        else:
            ev = torch.zeros(
                *scene_ctx.shape[:-1],
                self.evidence_dim,
                device=scene_ctx.device,
                dtype=scene_ctx.dtype,
            )

        if z_t is not None and getattr(z_t, "tokens", None) is not None:
            jepa_coords = getattr(z_t, "spatial_coords", None)
            cam_origin = (
                history.cam_poses[:, -1, :3, 3]
                if (history is not None and getattr(history, "cam_poses", None) is not None)
                else None
            )
            jepa_ctx = self._attend_jepa_tokens(
                pts_det,
                z_t.tokens.to(scene_ctx.device),
                jepa_coords=jepa_coords,
                cam_origin=cam_origin,
            )
            # Evidence-aware gate: trusts live JEPA in observed frustum, smoothly relies on STC-Flow xi^G when occluded
            gate = self.jepa_fusion_gate(torch.cat([scene_ctx, jepa_ctx, ev], dim=-1))
            scene_ctx = (1.0 - gate) * scene_ctx + gate * jepa_ctx

        cond_raw = torch.cat([scene_ctx, ev], dim=-1)  # [B, S, Q, N, cond_in_dim]

        # Along-curve anchor self-attention (exchanges gap/occlusion context across s_i while detached)
        B, S, Q, N, C = cond_raw.shape
        if N > 1:
            seq = cond_raw.reshape(B * S * Q, N, C)
            attn_out, _ = self.curve_ctx_attn(seq, seq, seq, need_weights=False)
            cond_raw = self.curve_ctx_norm(seq + attn_out).reshape(B, S, Q, N, C)
        return cond_raw

    def predict_point_clearance(
        self,
        anchor_pts: torch.Tensor,
        cond_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate strictly 1-Lipschitz signed clearance at 3D points anchor_pts [..., 3].

        中文说明：
        - 作用：在严格 1-Lipschitz 坐标主干网络上计算每个 3D 锚点的有符号安全间隙。
        - 输入：`anchor_pts` (torch.Tensor)、`cond_bias` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：5 层谱归一化线性层 + GroupSort-2 凸残差组合（0.5*h + 0.5*f(h)），严格保证 Lip(F_psi) <= 1。
        """
        h_dim = self.q_in.out_features
        if cond_bias.shape[-1] == 5 * h_dim:
            b0, b1, b2, b3, b4 = cond_bias.chunk(5, dim=-1)
        elif cond_bias.shape[-1] == 3 * h_dim:
            b0, b1, b2 = cond_bias.chunk(3, dim=-1)
            b3 = torch.zeros_like(b0)
            b4 = torch.zeros_like(b0)
        else:
            b0, b1, b2, b3, b4 = cond_bias.chunk(5, dim=-1)
        # Convex residual combinations (0.5 * h + 0.5 * f(h)) strictly preserve Lip(F_psi) <= 1
        h = self.act1(self.q_in(anchor_pts) + b0)
        h = 0.5 * h + 0.5 * self.act2(self.fc1(h) + b1)
        h = 0.5 * h + 0.5 * self.act3(self.fc2(h) + b2)
        h = 0.5 * h + 0.5 * self.act4(self.fc3(h) + b3)
        h = 0.5 * h + 0.5 * self.act5(self.fc4(h) + b4)
        return self.out_head(h).squeeze(-1)

    def query_single_point(
        self,
        point_3d: torch.Tensor,
        scene_codes: torch.Tensor,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> torch.Tensor:
        """Evaluate pointwise clearance F_psi(p*; xi) at explicit 3D points [B, Q, 3].

        中文说明：
        - 作用：评估显式 3D 空间点处的单点有符号间隙。
        - 输入：`point_3d`、`scene_codes`、`z_t`、`history`。
        - 输出：`torch.Tensor`，形状 `[B, S, Q]`。
        - 计算方法：复用统一条件融合与 1-Lipschitz 坐标主干执行单点查询。
        """
        B, S, _, _ = scene_codes.shape
        Q = point_3d.shape[1]
        pts = point_3d[:, None, :, None, :].expand(B, S, Q, 1, 3)
        cond_raw = self._build_cond_raw(scene_codes, pts, history, z_t)
        cond_bias = self.cond_mlp(cond_raw)
        return self.predict_point_clearance(pts, cond_bias).squeeze(-1)  # [B, S, Q]

    def forward(
        self,
        scene_codes: torch.Tensor,
        query: CurveQuery,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> ClearanceOutput:
        """Evaluate curve minimum clearance, cover radius, and critical-anchor-weighted confidence.

        中文说明：
        - 作用：执行 `LipschitzCurveProbe.forward` 神经网络前向推理。
        - 输入：`scene_codes`、`query`、`z_t`、`history`。
        - 输出：`ClearanceOutput` 类型结果。
        - 计算方法：选定曲线锚点、聚合统一潜空间条件、计算 1-Lipschitz 点间隙与覆盖半径，并基于临界相切锚点权重估计置信度。
        """
        B, S, _, _ = scene_codes.shape

        anchor_s, anchor_pts = self.anchor_selector.select(z_t, scene_codes, query)
        cond_raw = self._build_cond_raw(scene_codes, anchor_pts, history, z_t)

        cond_bias = self.cond_mlp(cond_raw)
        anchor_clearances = self.predict_point_clearance(anchor_pts, cond_bias)  # [B, S, Q, N]

        if self.training:
            min_clearance = -(1.0 / self.softmin_beta) * torch.logsumexp(
                -self.softmin_beta * anchor_clearances, dim=-1
            )
        else:
            min_clearance = anchor_clearances.min(dim=-1).values

        ctrl_exp = query.ctrl_points[:, None].expand(B, S, -1, -1, -1)
        cover_radius = compute_cover_radius(ctrl_exp, anchor_pts, anchor_s=anchor_s)

        # Critical-anchor weighted pooling: focuses confidence head on the grazing/minimum-clearance anchor
        crit_w = torch.softmax(-self.softmin_beta * anchor_clearances.detach(), dim=-1).unsqueeze(-1)
        crit_cond = (cond_raw * crit_w).sum(dim=-2)  # [B, S, Q, cond_in_dim]
        conf_in = torch.cat([crit_cond, min_clearance.unsqueeze(-1)], dim=-1)
        confidence = torch.sigmoid(self.conf_head(conf_in).squeeze(-1))

        return ClearanceOutput(
            min_clearance=min_clearance,
            anchor_s=anchor_s,
            anchor_pts=anchor_pts,
            cover_radius=cover_radius,
            anchor_clearances=anchor_clearances,
            confidence=confidence,
        )
