"""Table 3 ablation: Factorized independent flow removing bidirectional cross-attention.

Table 3 消融基线：解耦（非联合）的场景与目标轨迹因子分解流模型。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.registry import VELOCITY_FIELD_REGISTRY
from topobelief.core.types import LatentContext
from topobelief.models.flow.base import BaseCoupledVelocityField
from topobelief.models.flow.coupled_transformer import (
    AdaLNZeroBlock,
    SinusoidalTimeEmbedding,
    TargetHistoryEncoder,
)


@VELOCITY_FIELD_REGISTRY.register("factorized_flow_baseline")
class FactorizedFlowBaseline(BaseCoupledVelocityField):
    """Ablation variant `w/o Coupled Flow`: predicts v_scene and v_traj without cross-attention.

    中文说明：
    - 作用：`FactorizedFlowBaseline` 核心模块类（继承自 `BaseCoupledVelocityField`），负责封装对应子系统的状态管理与计算接口。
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

        self.scene_blocks = nn.ModuleList(
            [AdaLNZeroBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.traj_blocks = nn.ModuleList(
            [AdaLNZeroBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.scene_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, scene_dim))
        self.traj_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, traj_dim))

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
        - 作用：执行 `FactorizedFlowBaseline.forward` 神经网络前向推理。
        - 输入：`scene_s` (torch.Tensor)、`traj_s` (torch.Tensor)、`s` (torch.Tensor)、`z_t` (LatentContext)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, H, _ = traj_s.shape
        h_scene = self.scene_in(scene_s)
        h_traj = self.traj_in(traj_s) + self.horizon_pe[:, :H, :]
        ctx_kv = self.ctx_in(torch.cat([z_t.tokens, z_t.spatial_coords], dim=-1))

        tgt_cond = self.target_hist_enc(target_hist, target_valid, B, traj_s.device, traj_s.dtype)
        cond = self.time_embed(s) + ctx_kv.mean(dim=1) + tgt_cond
        for s_blk, t_blk in zip(self.scene_blocks, self.traj_blocks):
            h_scene = s_blk(h_scene, ctx_kv, cond)
            h_traj = t_blk(h_traj, ctx_kv, cond)

        return self.scene_out(h_scene), self.traj_out(h_traj)
