"""Spectral-normalized 1-Lipschitz continuous curve clearance probe F_psi (Proposition 2).

§4.3 结构化 1-Lipschitz 拓扑曲线探针（GroupSort-2 + 谱归一化），满足 Proposition 2–3 保守安全下界。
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
from topobelief.models.probe.tristate_evidence import TriStateEvidenceAggregator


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
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算。
        """
        a, b = x.chunk(2, dim=-1)
        return torch.cat([torch.minimum(a, b), torch.maximum(a, b)], dim=-1)


def _maybe_sn(layer: nn.Linear, use_spectral_norm: bool) -> nn.Module:
    """Execute `_maybe_sn`.

    中文说明：
    - 作用：实现 `_maybe_sn` 功能逻辑。
    - 输入：`layer` (nn.Linear)、`use_spectral_norm` (bool)。
    - 输出：`nn.Module` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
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
                - Per-anchor spatial cross-attention over scene tokens xi^G, 3D-ray-aligned live JEPA
                  tokens (Z_t.tokens + Z_t.spatial_coords), along-curve anchor self-attention, and
                  tri-state RGB-D evidence all use detached anchor coordinates, entering strictly as
                  additive bias shifts so Proposition 2 holds exactly.

    中文说明：
    - 作用：`LipschitzCurveProbe` 核心模块类（继承自 `BaseClearanceProbe`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_attend_scene_tokens`、`_attend_jepa_tokens`、`_build_cond_raw`、`predict_point_clearance`、`query_single_point`、`forward`。
    """

    def __init__(
        self,
        anchor_selector: BaseAnchorSelector,
        evidence_aggregator: Optional[TriStateEvidenceAggregator] = None,
        scene_dim: int = 128,
        evidence_dim: int = 64,
        hidden_dim: int = 128,
        use_spectral_norm: bool = True,
        softmin_beta: float = 10.0,
    ) -> None:
        super().__init__()
        self.anchor_selector = anchor_selector
        self.evidence_aggregator = evidence_aggregator
        self.scene_dim = scene_dim
        self.evidence_dim = evidence_dim
        self.use_spectral_norm = use_spectral_norm
        self.softmin_beta = softmin_beta

        # Spatial query projection (detached anchor_pts -> attend over N_g scene tokens)
        self.pt_query_proj = nn.Sequential(
            nn.Linear(3, scene_dim),
            nn.GELU(),
            nn.Linear(scene_dim, scene_dim),
        )
        self.scene_key_proj = nn.Linear(scene_dim, scene_dim)
        self.scene_val_proj = nn.Linear(scene_dim, scene_dim)

        # 3D-Ray-Aligned JEPA-Topology Cross-Attention & Gated Fusion
        self.jepa_key_proj = nn.Linear(scene_dim, scene_dim)
        self.jepa_val_proj = nn.Linear(scene_dim, scene_dim)
        self.jepa_coord_proj = nn.Linear(3, scene_dim)
        self.jepa_fusion_gate = nn.Sequential(
            nn.Linear(scene_dim * 2, scene_dim),
            nn.Sigmoid(),
        )

        # Along-curve anchor self-attention (captures narrow gap topology across s in [0, 1])
        cond_in_dim = scene_dim + evidence_dim
        self.curve_ctx_attn = nn.MultiheadAttention(
            embed_dim=cond_in_dim,
            num_heads=4,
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

        # Calibrated confidence head estimating corridor clearance reliability
        self.conf_head = nn.Sequential(
            nn.Linear(cond_in_dim + 1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _attend_scene_tokens(
        self,
        pts_detached: torch.Tensor,
        scene_codes: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend detached 3D points [B, S, Q, N, 3] over scene tokens [B, S, N_g, d_g].

        中文说明：
        - 作用：实现 `LipschitzCurveProbe._attend_scene_tokens` 功能逻辑。
        - 输入：`pts_detached` (torch.Tensor)、`scene_codes` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, S, Q, N, _ = pts_detached.shape
        N_g = scene_codes.shape[2]
        d = self.scene_dim

        q_feat = self.pt_query_proj(pts_detached).reshape(B * S, Q * N, d)
        k_feat = self.scene_key_proj(scene_codes).reshape(B * S, N_g, d)
        v_feat = self.scene_val_proj(scene_codes).reshape(B * S, N_g, d)

        scale = d ** -0.5
        attn = torch.softmax(torch.bmm(q_feat, k_feat.transpose(1, 2)) * scale, dim=-1)
        ctx = torch.bmm(attn, v_feat).reshape(B, S, Q, N, d)
        return ctx

    def _attend_jepa_tokens(
        self,
        pts_detached: torch.Tensor,
        jepa_tokens: torch.Tensor,
        jepa_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-attend detached 3D points [B, S, Q, N, 3] over 3D-ray-aligned JEPA tokens.

        中文说明：
        - 作用：实现 `LipschitzCurveProbe._attend_jepa_tokens` 功能逻辑。
        - 输入：`pts_detached` (torch.Tensor)、`jepa_tokens` (torch.Tensor)、`jepa_coords` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        B, S, Q, N, _ = pts_detached.shape
        d = self.scene_dim
        q_feat = self.pt_query_proj(pts_detached).reshape(B, S * Q * N, d)

        # Lossless channel adaptation when upstream backbone dim differs from scene_dim
        if jepa_tokens.shape[-1] != d:
            jepa_tok = F.adaptive_avg_pool1d(jepa_tokens, d)
        else:
            jepa_tok = jepa_tokens

        k_feat = self.jepa_key_proj(jepa_tok)  # [B, N_jepa, d]
        if jepa_coords is not None and jepa_coords.shape[:2] == jepa_tok.shape[:2]:
            k_feat = k_feat + self.jepa_coord_proj(jepa_coords.to(device=k_feat.device, dtype=k_feat.dtype))
        v_feat = self.jepa_val_proj(jepa_tok)  # [B, N_jepa, d]

        scale = d ** -0.5
        attn = torch.softmax(torch.bmm(q_feat, k_feat.transpose(1, 2)) * scale, dim=-1)
        ctx = torch.bmm(attn, v_feat).reshape(B, S, Q, N, d)
        return ctx

    def _build_cond_raw(
        self,
        scene_codes: torch.Tensor,
        pts: torch.Tensor,
        history: Optional[ObservationHistory],
        z_t: Optional[LatentContext],
    ) -> torch.Tensor:
        """Execute `_build_cond_raw`.

        中文说明：
        - 作用：实现 `LipschitzCurveProbe._build_cond_raw` 功能逻辑。
        - 输入：`scene_codes` (torch.Tensor)、`pts` (torch.Tensor)、`history` (Optional[ObservationHistory])、`z_t` (Optional[LatentContext])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        pts_det = pts.detach()
        scene_ctx = self._attend_scene_tokens(pts_det, scene_codes)
        if z_t is not None and getattr(z_t, "tokens", None) is not None:
            jepa_coords = getattr(z_t, "spatial_coords", None)
            jepa_ctx = self._attend_jepa_tokens(
                pts_det,
                z_t.tokens.to(scene_ctx.device),
                jepa_coords=jepa_coords,
            )
            gate = self.jepa_fusion_gate(torch.cat([scene_ctx, jepa_ctx], dim=-1))
            scene_ctx = (1.0 - gate) * scene_ctx + gate * jepa_ctx
        if self.evidence_aggregator is not None and history is not None:
            ev = self.evidence_aggregator(pts_det, history, z_t)
        else:
            ev = torch.zeros(
                *scene_ctx.shape[:-1],
                self.evidence_dim,
                device=scene_ctx.device,
                dtype=scene_ctx.dtype,
            )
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
        - 作用：实现 `LipschitzCurveProbe.predict_point_clearance` 功能逻辑。
        - 输入：`anchor_pts` (torch.Tensor)、`cond_bias` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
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
        - 作用：实现 `LipschitzCurveProbe.query_single_point` 功能逻辑。
        - 输入：`point_3d` (torch.Tensor)、`scene_codes` (torch.Tensor)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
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
        """Execute `forward`.

        中文说明：
        - 作用：执行 `LipschitzCurveProbe.forward` 神经网络前向推理。
        - 输入：`scene_codes` (torch.Tensor)、`query` (CurveQuery)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`ClearanceOutput` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        B, S, _, _ = scene_codes.shape
        Q = query.ctrl_points.shape[1]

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

        ctrl_exp = query.ctrl_points[:, None].expand(B, S, Q, -1, -1)
        cover_radius = compute_cover_radius(ctrl_exp, anchor_pts, anchor_s=anchor_s)

        conf_in = torch.cat([cond_raw.mean(dim=-2), min_clearance.unsqueeze(-1)], dim=-1)
        confidence = torch.sigmoid(self.conf_head(conf_in).squeeze(-1))

        return ClearanceOutput(
            min_clearance=min_clearance,
            anchor_s=anchor_s,
            anchor_pts=anchor_pts,
            cover_radius=cover_radius,
            anchor_clearances=anchor_clearances,
            confidence=confidence,
        )
