"""Bidirectional cross-attention conditional velocity field v_phi with QK-Norm, slot PE, translation invariance, 3D spatial grounding & Shortcut step-size conditioning.

基于 PyTorch SDPA 与 QK-Norm 加速的场景-轨迹耦合流速度场 Transformer，
融合平移不变相对坐标、可学习场景槽位编码（scene_pe）、3D 空间邻域交叉注意力偏置与 Shortcut 步长条件化。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.registry import VELOCITY_FIELD_REGISTRY
from topobelief.core.types import LatentContext
from topobelief.models.flow.base import BaseCoupledVelocityField


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for continuous flow time s in [0, 1] or Shortcut step size d."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=s.device, dtype=s.dtype) / max(half, 1)
        )
        args = s.reshape(-1, 1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class QKNormSDPA(nn.Module):
    """Multi-head SDPA with per-head QK-LayerNorm and optional additive spatial attention bias."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Lq, _ = query.shape
        Lk = key.shape[1]
        q = self.q_norm(self.q_proj(query).view(B, Lq, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(key).view(B, Lk, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(value).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, Lq, self.dim))


class TargetHistoryEncoder(nn.Module):
    """Encodes translation-invariant target kinematic history [B, T, 7] with missing-detection tokens."""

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
    """DiT-style AdaLN-Zero Transformer block with QK-Norm SDPA and optional spatial cross-attention bias."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = QKNormSDPA(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_attn_ctx = QKNormSDPA(dim, num_heads)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.ada_mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 9))
        nn.init.zeros_(self.ada_mlp[-1].weight)
        nn.init.zeros_(self.ada_mlp[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        ctx_kv: torch.Tensor,
        cond: torch.Tensor,
        ctx_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_mlp(cond).chunk(9, dim=-1)
        h1 = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.self_attn(h1, h1, h1)
        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.cross_attn_ctx(h2, ctx_kv, ctx_kv, attn_bias=ctx_bias)
        h3 = self.norm3(x) * (1.0 + sc3.unsqueeze(1)) + s3.unsqueeze(1)
        return x + g3.unsqueeze(1) * self.ffn(h3)


class BidirectionalCouplingLayer(nn.Module):
    """Bidirectional scene-trajectory coupling layer with QK-Norm cross-attention and gated joint FFN."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.scene_block = AdaLNZeroBlock(dim, num_heads)
        self.traj_block = AdaLNZeroBlock(dim, num_heads)
        self.norm_s = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_t = nn.LayerNorm(dim, elementwise_affine=False)
        self.scene_to_traj = QKNormSDPA(dim, num_heads)
        self.traj_to_scene = QKNormSDPA(dim, num_heads)
        self.norm_s_ffn = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_t_ffn = nn.LayerNorm(dim, elementwise_affine=False)
        self.joint_ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.gate_mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 4))
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self,
        h_scene: torch.Tensor,
        h_traj: torch.Tensor,
        ctx_kv: torch.Tensor,
        cond: torch.Tensor,
        traj_ctx_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_scene = self.scene_block(h_scene, ctx_kv, cond)
        h_traj = self.traj_block(h_traj, ctx_kv, cond, ctx_bias=traj_ctx_bias)
        gate_s, gate_t, gate_sf, gate_tf = self.gate_mlp(cond).chunk(4, dim=-1)
        s_norm, t_norm = self.norm_s(h_scene), self.norm_t(h_traj)
        traj_delta = self.scene_to_traj(query=t_norm, key=s_norm, value=s_norm)
        scene_delta = self.traj_to_scene(query=s_norm, key=t_norm, value=t_norm)
        h_scene = h_scene + gate_s.unsqueeze(1) * scene_delta
        h_traj = h_traj + gate_t.unsqueeze(1) * traj_delta
        h_scene = h_scene + gate_sf.unsqueeze(1) * self.joint_ffn(self.norm_s_ffn(h_scene))
        h_traj = h_traj + gate_tf.unsqueeze(1) * self.joint_ffn(self.norm_t_ffn(h_traj))
        return h_scene, h_traj


@VELOCITY_FIELD_REGISTRY.register("coupled_flow_transformer")
class CoupledFlowTransformer(BaseCoupledVelocityField):
    """Section 4.2 joint scene-trajectory conditional velocity field v_phi(u_s, s, d; Z_t).

    中文说明：
    - 作用：`CoupledFlowTransformer` 结合场景槽位编码、目标锚点规范化平移不变性、QK-Norm 双向交叉注意力、
      3D 空间邻域偏置与 Shortcut 步长条件化预测耦合速度场。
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
        use_spatial_bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_spatial_bias = use_spatial_bias
        self.scene_in = nn.Linear(scene_dim, hidden_dim)
        self.traj_in = nn.Linear(traj_dim, hidden_dim)
        self.ctx_in = nn.Linear(context_dim + 3, hidden_dim)
        self.time_embed = SinusoidalTimeEmbedding(hidden_dim)
        self.step_embed = SinusoidalTimeEmbedding(hidden_dim)
        nn.init.zeros_(self.step_embed.mlp[-1].weight)
        nn.init.zeros_(self.step_embed.mlp[-1].bias)

        self.target_hist_enc = TargetHistoryEncoder(hidden_dim)
        self.horizon_pe = nn.Parameter(torch.randn(1, horizon, hidden_dim) * 0.02)
        # Learnable slot positional embedding matching PrivilegedSceneTeacher's ordered latent queries
        self.scene_pe = nn.Parameter(torch.randn(1, 64, hidden_dim) * 0.02)
        self.spatial_log_scale = nn.Parameter(torch.tensor(-2.0))

        self.layers = nn.ModuleList(
            [BidirectionalCouplingLayer(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.scene_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, scene_dim))
        self.traj_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, traj_dim))
        nn.init.zeros_(self.scene_out[-1].weight)
        nn.init.zeros_(self.scene_out[-1].bias)
        nn.init.zeros_(self.traj_out[-1].weight)
        nn.init.zeros_(self.traj_out[-1].bias)

    def _compute_traj_spatial_bias(
        self,
        traj_s: torch.Tensor,
        rel_coords: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Compute translation-invariant 3D proximity bias [B, 1, H, N_ctx] in anchor-relative coordinates."""
        if not self.use_spatial_bias:
            return None
        dist_sq = torch.cdist(traj_s[..., :3], rel_coords, p=2).pow(2)  # [B, H, N_ctx]
        scale = F.softplus(self.spatial_log_scale).clamp(max=2.0)
        return (-scale * dist_sq.clamp(max=100.0)).unsqueeze(1)

    def forward(
        self,
        scene_s: torch.Tensor,
        traj_s: torch.Tensor,
        s: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
        step_size: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, H, _ = traj_s.shape
        N_g = scene_s.shape[1]
        h_scene = self.scene_in(scene_s) + self.scene_pe[:, :N_g, :]
        h_traj = self.traj_in(traj_s) + self.horizon_pe[:, :H, :]

        # Canonicalize JEPA 3D ray coordinates relative to target anchor (or context centroid)
        if target_hist is not None:
            coord_anchor = TargetHistoryEncoder._last_valid_anchor(target_hist, target_valid)
        else:
            coord_anchor = z_t.spatial_coords.mean(dim=1, keepdim=True)
        rel_coords = z_t.spatial_coords - coord_anchor.to(
            device=z_t.spatial_coords.device, dtype=z_t.spatial_coords.dtype
        )
        ctx_kv = self.ctx_in(torch.cat([z_t.tokens, rel_coords], dim=-1))
        tgt_cond = self.target_hist_enc(target_hist, target_valid, B, traj_s.device, traj_s.dtype)
        cond = self.time_embed(s) + ctx_kv.mean(dim=1) + tgt_cond
        if step_size is not None:
            cond = cond + self.step_embed(step_size)

        traj_ctx_bias = self._compute_traj_spatial_bias(traj_s, rel_coords)

        for layer in self.layers:
            h_scene, h_traj = layer(h_scene, h_traj, ctx_kv, cond, traj_ctx_bias=traj_ctx_bias)

        return self.scene_out(h_scene), self.traj_out(h_traj)
