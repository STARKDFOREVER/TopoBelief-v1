"""Learned 3D curve anchor selector S_omega with scene/context cross-attention and uniform ablation.

可学习单调曲线锚点选择器，自适应在障碍物临界相切点附近加密采样以收紧覆盖半径。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.geometry import evaluate_curve
from topobelief.core.registry import ANCHOR_SELECTOR_REGISTRY
from topobelief.core.types import CurveQuery, LatentContext
from topobelief.models.probe.base import BaseAnchorSelector


@ANCHOR_SELECTOR_REGISTRY.register("learned_anchor_selector")
class LearnedAnchorSelector(BaseAnchorSelector):
    """Query-conditioned anchor selector S_omega.

            Samples M coarse guide points along curve gamma, cross-attends them to scene tokens xi^G
            (and optional JEPA context Z_t) to locate potential grazing/tangency zones, and predicts
            N+1 positive softplus intervals whose normalized cumsum yields monotonic s_i in (0, 1).

    中文说明：
    - 作用：`LearnedAnchorSelector` 核心模块类（继承自 `BaseAnchorSelector`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`select`。
    """

    def __init__(
        self,
        num_anchors: int = 8,
        scene_dim: int = 128,
        context_dim: int = 256,
        hidden_dim: int = 128,
        num_guide_pts: int = 6,
        num_heads: int = 4,
        min_gap: float = 1e-3,
    ) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.num_guide_pts = num_guide_pts
        self.min_gap = min_gap

        self.guide_proj = nn.Linear(4, hidden_dim)  # (x, y, z, s)
        self.scene_kv = nn.Linear(scene_dim, hidden_dim)
        self.ctx_kv = nn.Linear(context_dim + 3, hidden_dim)

        self.cross_scene = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm_scene = nn.LayerNorm(hidden_dim)
        self.cross_ctx = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm_ctx = nn.LayerNorm(hidden_dim)

        self.num_interior = max(num_anchors - 2, 1) if num_anchors >= 3 else num_anchors
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * num_guide_pts, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_interior + 1),
        )

    def select(
        self,
        z_t: Optional[LatentContext],
        scene_codes: torch.Tensor,
        query: CurveQuery,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict anchor_s [B, S, Q, N] and anchor_pts [B, S, Q, N, 3].

        中文说明：
        - 作用：实现 `LearnedAnchorSelector.select` 功能逻辑。
        - 输入：`z_t` (Optional[LatentContext])、`scene_codes` (torch.Tensor)、`query` (CurveQuery)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        B, S, N_g, _ = scene_codes.shape
        Q = query.ctrl_points.shape[1]
        M = self.num_guide_pts
        device = scene_codes.device
        dtype = scene_codes.dtype

        s_guide = torch.linspace(0.0, 1.0, M, device=device, dtype=dtype)
        s_exp = s_guide.view(1, 1, M).expand(B, Q, M)
        guide_pts = evaluate_curve(query.ctrl_points, s_exp)  # [B, Q, M, 3]
        # Canonicalize guide & JEPA coordinates relative to query centroid for global translation invariance
        query_center = query.ctrl_points.mean(dim=(1, 2), keepdim=True)  # [B, 1, 1, 3]
        rel_guide_pts = guide_pts - query_center
        guide_in = torch.cat([rel_guide_pts, s_exp.unsqueeze(-1)], dim=-1)  # [B, Q, M, 4]
        q_tok = self.guide_proj(guide_in)[:, None].expand(B, S, Q, M, -1)  # [B, S, Q, M, H]

        # Cross-attend curve guide points to scene codes xi^G per (B, S)
        BS = B * S
        q_flat = q_tok.reshape(BS, Q * M, -1)
        kv_scene = self.scene_kv(scene_codes.reshape(BS, N_g, -1))
        attn_s, _ = self.cross_scene(q_flat, kv_scene, kv_scene)
        h = self.norm_scene(q_flat + attn_s)

        if z_t is not None:
            rel_ctx_xyz = z_t.spatial_coords - query_center.squeeze(1)  # [B, N_tok, 3]
            ctx_with_xyz = torch.cat([z_t.tokens, rel_ctx_xyz], dim=-1)
            kv_ctx = (
                self.ctx_kv(ctx_with_xyz)[:, None]
                .expand(B, S, -1, -1)
                .reshape(BS, z_t.tokens.shape[1], -1)
            )
            attn_c, _ = self.cross_ctx(h, kv_ctx, kv_ctx)
            h = self.norm_ctx(h + attn_c)

        h_curve = h.reshape(B, S, Q, M * h.shape[-1])
        raw_gaps = F.softplus(self.head(h_curve)) + self.min_gap  # [B, S, Q, N_int+1]
        norm_gaps = raw_gaps / raw_gaps.sum(dim=-1, keepdim=True)
        interior_s = torch.cumsum(norm_gaps, dim=-1)[..., :-1]  # [B, S, Q, N_int]
        if self.num_anchors >= 3:
            zeros = torch.zeros(B, S, Q, 1, device=device, dtype=dtype)
            ones = torch.ones(B, S, Q, 1, device=device, dtype=dtype)
            anchor_s = torch.cat([zeros, interior_s, ones], dim=-1)  # [B, S, Q, N] with exact endpoints
        else:
            anchor_s = interior_s

        ctrl_exp = query.ctrl_points[:, None].expand(B, S, Q, -1, -1)
        anchor_pts = evaluate_curve(ctrl_exp, anchor_s)
        return anchor_s, anchor_pts


@ANCHOR_SELECTOR_REGISTRY.register("uniform_anchor_selector")
class UniformAnchorSelector(BaseAnchorSelector):
    """Table 3 ablation `w/o Learned Anchors`: fixed uniform interior sampling on (0, 1).

    中文说明：
    - 作用：`UniformAnchorSelector` 核心模块类（继承自 `BaseAnchorSelector`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`select`。
    """

    def __init__(self, num_anchors: int = 8, **kwargs) -> None:
        super().__init__()
        self.num_anchors = num_anchors

    def select(
        self,
        z_t: Optional[LatentContext],
        scene_codes: torch.Tensor,
        query: CurveQuery,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute `select`.

        中文说明：
        - 作用：实现 `UniformAnchorSelector.select` 功能逻辑。
        - 输入：`z_t` (Optional[LatentContext])、`scene_codes` (torch.Tensor)、`query` (CurveQuery)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, S, _, _ = scene_codes.shape
        Q = query.ctrl_points.shape[1]
        device = scene_codes.device
        dtype = scene_codes.dtype

        s_1d = (torch.arange(self.num_anchors, device=device, dtype=dtype) + 0.5) / float(
            self.num_anchors
        )
        anchor_s = s_1d.view(1, 1, 1, self.num_anchors).expand(B, S, Q, self.num_anchors)
        ctrl_exp = query.ctrl_points[:, None].expand(B, S, Q, -1, -1)
        anchor_pts = evaluate_curve(ctrl_exp, anchor_s)
        return anchor_s, anchor_pts
