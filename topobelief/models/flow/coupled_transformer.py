"""Bidirectional cross-attention conditional velocity field v_phi conditioned on Z_t and target_hist.

基于 PyTorch SDPA 加速的场景-轨迹耦合流速度场 Transformer 网络。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.registry import VELOCITY_FIELD_REGISTRY
from topobelief.core.types import LatentContext
from topobelief.models.flow.base import BaseCoupledVelocityField


class SinusoidalTimeEmbedding(nn.Module):
    """SinusoidalTimeEmbedding implementation.

    中文说明：
    - 作用：`SinusoidalTimeEmbedding` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `SinusoidalTimeEmbedding.forward` 神经网络前向推理。
        - 输入：`s` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=s.device, dtype=s.dtype) / max(half, 1)
        )
        args = s.reshape(-1, 1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class TargetHistoryEncoder(nn.Module):
    """Encodes translation-invariant target kinematic history [B, T, 7] with missing-detection tokens.

            Subtracts the last valid observed target 3D position p^T_{last_valid} before linear projection
            so the kinematic encoder generalizes identically across arbitrary global map coordinates.

    中文说明：
    - 作用：`TargetHistoryEncoder` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_last_valid_anchor`、`forward`。
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.state_proj = nn.Linear(7, hidden_dim)
        self.missing_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _last_valid_anchor(
        target_hist: torch.Tensor,
        target_valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Execute `_last_valid_anchor`.

        中文说明：
        - 作用：实现 `TargetHistoryEncoder._last_valid_anchor` 功能逻辑。
        - 输入：`target_hist` (torch.Tensor)、`target_valid` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, T, _ = target_hist.shape
        if target_valid is None:
            return target_hist[:, -1:, :3]
        valid_bool = target_valid.to(dtype=torch.bool)
        t_idx = torch.arange(T, device=target_hist.device).view(1, T).expand(B, T)
        masked_idx = torch.where(valid_bool, t_idx, torch.full_like(t_idx, -1))
        last_valid_idx = masked_idx.max(dim=1).values
        any_valid = last_valid_idx >= 0
        safe_idx = torch.where(any_valid, last_valid_idx, torch.full_like(last_valid_idx, T - 1))
        gather_idx = safe_idx.view(B, 1, 1).expand(B, 1, 3)
        return torch.gather(target_hist[..., :3], dim=1, index=gather_idx)

    def forward(
        self,
        target_hist: Optional[torch.Tensor],
        target_valid: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `TargetHistoryEncoder.forward` 神经网络前向推理。
        - 输入：`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])、`batch_size` (int)、`device` (torch.device)、`dtype` (torch.dtype)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if target_hist is None:
            return torch.zeros(batch_size, self.missing_token.shape[-1], device=device, dtype=dtype)
        anchor = self._last_valid_anchor(target_hist, target_valid)
        rel_hist = target_hist.clone()
        rel_hist[..., :3] = target_hist[..., :3] - anchor
        h = self.state_proj(rel_hist)
        if target_valid is not None:
            miss = self.missing_token.expand_as(h)
            h = torch.where(target_valid.unsqueeze(-1), h, miss)
        _, h_last = self.gru(h)
        return self.norm(h_last.squeeze(0))


class AdaLNZeroBlock(nn.Module):
    """AdaLNZeroBlock implementation.

    中文说明：
    - 作用：`AdaLNZeroBlock` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn_ctx = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 9))
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

    def forward(self, x: torch.Tensor, ctx_kv: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `AdaLNZeroBlock.forward` 神经网络前向推理。
        - 输入：`x` (torch.Tensor)、`ctx_kv` (torch.Tensor)、`cond` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_mlp(cond).chunk(9, dim=-1)
        h1 = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.self_attn(h1, h1, h1, need_weights=False)[0]
        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.cross_attn_ctx(h2, ctx_kv, ctx_kv, need_weights=False)[0]
        h3 = self.norm3(x) * (1.0 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        return x + g3.unsqueeze(1) * self.ffn(h3)


class BidirectionalCouplingLayer(nn.Module):
    """BidirectionalCouplingLayer implementation.

    中文说明：
    - 作用：`BidirectionalCouplingLayer` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.scene_block = AdaLNZeroBlock(dim, num_heads)
        self.traj_block = AdaLNZeroBlock(dim, num_heads)
        self.norm_s = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_t = nn.LayerNorm(dim, elementwise_affine=False)
        self.scene_to_traj = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.traj_to_scene = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.gate_mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self,
        h_scene: torch.Tensor,
        h_traj: torch.Tensor,
        ctx_kv: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `BidirectionalCouplingLayer.forward` 神经网络前向推理。
        - 输入：`h_scene` (torch.Tensor)、`h_traj` (torch.Tensor)、`ctx_kv` (torch.Tensor)、`cond` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        h_scene = self.scene_block(h_scene, ctx_kv, cond)
        h_traj = self.traj_block(h_traj, ctx_kv, cond)
        gate_s, gate_t = self.gate_mlp(cond).chunk(2, dim=-1)
        s_norm, t_norm = self.norm_s(h_scene), self.norm_t(h_traj)
        traj_delta, _ = self.scene_to_traj(query=t_norm, key=s_norm, value=s_norm, need_weights=False)
        scene_delta, _ = self.traj_to_scene(query=s_norm, key=t_norm, value=t_norm, need_weights=False)
        return (
            h_scene + gate_s.unsqueeze(1) * scene_delta,
            h_traj + gate_t.unsqueeze(1) * traj_delta,
        )


@VELOCITY_FIELD_REGISTRY.register("coupled_flow_transformer")
class CoupledFlowTransformer(BaseCoupledVelocityField):
    """Section 4.2 joint scene-trajectory conditional velocity field v_phi.

    中文说明：
    - 作用：`CoupledFlowTransformer` 核心模块类（继承自 `BaseCoupledVelocityField`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(
        self,
        scene_dim: int = 128,
        traj_dim: int = 6,
        context_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        horizon: int = 12,
    ) -> None:
        super().__init__()
        self.scene_in = nn.Linear(scene_dim, hidden_dim)
        self.traj_in = nn.Linear(traj_dim, hidden_dim)
        self.ctx_in = nn.Linear(context_dim + 3, hidden_dim)
        self.time_embed = SinusoidalTimeEmbedding(hidden_dim)
        self.target_hist_enc = TargetHistoryEncoder(hidden_dim)
        self.horizon_pe = nn.Parameter(torch.randn(1, horizon, hidden_dim) * 0.02)
        # Learnable slot positional embedding matching PrivilegedSceneTeacher's ordered latent queries
        self.scene_pe = nn.Parameter(torch.randn(1, 64, hidden_dim) * 0.02)

        self.layers = nn.ModuleList(
            [BidirectionalCouplingLayer(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.scene_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, scene_dim))
        self.traj_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, traj_dim))
        nn.init.zeros_(self.scene_out[-1].weight)
        nn.init.zeros_(self.scene_out[-1].bias)
        nn.init.zeros_(self.traj_out[-1].weight)
        nn.init.zeros_(self.traj_out[-1].bias)

    def forward(
        self,
        scene_s: torch.Tensor,
        traj_s: torch.Tensor,
        s: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `CoupledFlowTransformer.forward` 神经网络前向推理。
        - 输入：`scene_s` (torch.Tensor)、`traj_s` (torch.Tensor)、`s` (torch.Tensor)、`z_t` (LatentContext)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, H, _ = traj_s.shape
        N_g = scene_s.shape[1]
        h_scene = self.scene_in(scene_s) + self.scene_pe[:, :N_g, :]
        h_traj = self.traj_in(traj_s) + self.horizon_pe[:, :H, :]

        # Canonicalize JEPA 3D ray coordinates relative to target anchor (or context centroid)
        # so STC-Flow is strictly translation-invariant across arbitrary global map coordinates.
        if target_hist is not None:
            coord_anchor = TargetHistoryEncoder._last_valid_anchor(target_hist, target_valid)  # [B, 1, 3]
        else:
            coord_anchor = z_t.spatial_coords.mean(dim=1, keepdim=True)
        rel_coords = z_t.spatial_coords - coord_anchor.to(
            device=z_t.spatial_coords.device, dtype=z_t.spatial_coords.dtype
        )
        ctx_kv = self.ctx_in(torch.cat([z_t.tokens, rel_coords], dim=-1))
        tgt_cond = self.target_hist_enc(target_hist, target_valid, B, traj_s.device, traj_s.dtype)
        cond = self.time_embed(s) + ctx_kv.mean(dim=1) + tgt_cond

        for layer in self.layers:
            h_scene, h_traj = layer(h_scene, h_traj, ctx_kv, cond)

        return self.scene_out(h_scene), self.traj_out(h_traj)
