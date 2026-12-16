"""Ablation Baseline: Dense 3D Voxel Occupancy/SDF Decoder Probe vs. Query-Conditioned TopoProbe.

Demonstrates why TopoBelief omits an online pixel/voxel reconstruction decoder: decoding a full
3D voxel grid (32^3 or 64^3) wastes >90% compute on query-irrelevant space and suffers voxel
quantization artifacts at grazing occlusion boundaries.

Table 3 消融基线：稠密 32³ 三维体素占据网格解码器探针替代方案。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.geometry import evaluate_curve
from topobelief.core.registry import CLEARANCE_PROBE_REGISTRY
from topobelief.core.types import ClearanceOutput, CurveQuery, LatentContext, ObservationHistory
from topobelief.models.probe.base import BaseClearanceProbe


@CLEARANCE_PROBE_REGISTRY.register("dense_voxel_decoder")
class DenseVoxelDecoderProbe(BaseClearanceProbe):
    """Decodes scene_codes xi^G into a dense 3D signed-distance voxel grid and samples curves via grid_sample.

    中文说明：
    - 作用：`DenseVoxelDecoderProbe` 核心模块类（继承自 `BaseClearanceProbe`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(
        self,
        scene_code_dim: int = 128,
        voxel_res: int = 32,
        num_anchors: int = 8,
        world_min: tuple[float, float, float] = (-12.0, -12.0, 0.0),
        world_max: tuple[float, float, float] = (12.0, 12.0, 8.0),
        anchor_selector=None,
        evidence_aggregator=None,
    ) -> None:
        super().__init__()
        self.voxel_res = int(voxel_res)
        self.num_anchors = int(num_anchors)
        self.register_buffer("world_min", torch.tensor(world_min, dtype=torch.float32))
        self.register_buffer("world_max", torch.tensor(world_max, dtype=torch.float32))

        self.fc = nn.Linear(scene_code_dim, 16 * 4 * 4 * 4)
        layers = [
            nn.ConvTranspose3d(16, 16, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),  # 8
            nn.ConvTranspose3d(16, 8, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),  # 16
            nn.ConvTranspose3d(8, 4, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),  # 32
        ]
        if self.voxel_res >= 64:
            layers.extend(
                [
                    nn.ConvTranspose3d(4, 2, 4, stride=2, padding=1),
                    nn.ReLU(inplace=True),  # 64
                    nn.Conv3d(2, 1, 3, padding=1),
                ]
            )
        else:
            layers.append(nn.Conv3d(4, 1, 3, padding=1))
        self.decoder = nn.Sequential(*layers)

    def forward(
        self,
        scene_codes: torch.Tensor,
        query: CurveQuery,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> ClearanceOutput:
        # scene_codes: [B, S, N_g, d_g]
        """Execute `forward`.

        中文说明：
        - 作用：执行 `DenseVoxelDecoderProbe.forward` 神经网络前向推理。
        - 输入：`scene_codes` (torch.Tensor)、`query` (CurveQuery)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`ClearanceOutput` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, S, _, d_g = scene_codes.shape
        Q = query.ctrl_points.shape[1]
        device, dtype = scene_codes.device, scene_codes.dtype

        pooled = scene_codes.mean(dim=2)  # [B, S, d_g]
        if z_t is not None and getattr(z_t, "tokens", None) is not None:
            z_pool = z_t.tokens.mean(dim=1)  # [B, d_j]
            if z_pool.shape[-1] != d_g:
                z_pool = F.adaptive_avg_pool1d(z_pool.unsqueeze(1), d_g).squeeze(1)
            pooled = 0.7 * pooled + 0.3 * z_pool[:, None, :]
        pooled = pooled.reshape(B * S, d_g)
        vol = self.decoder(self.fc(pooled).view(B * S, 16, 4, 4, 4))  # [B*S, 1, R, R, R]

        s_vals = torch.linspace(0.0, 1.0, self.num_anchors, device=device, dtype=dtype)
        s_grid = s_vals.view(1, 1, self.num_anchors).expand(B, Q, self.num_anchors)
        anchor_pts = evaluate_curve(query.ctrl_points, s_grid)  # [B, Q, N, 3]
        anchor_pts_bs = anchor_pts[:, None].expand(B, S, Q, self.num_anchors, 3)

        # Ego-centric local bounding box centered around observer/query origin
        half_extent = 0.5 * (self.world_max - self.world_min).to(device=device, dtype=dtype).clamp(min=1e-4)
        center = anchor_pts[:, :, 0, :].mean(dim=1, keepdim=True)[:, None, :, None, :]  # [B, 1, 1, 1, 3]
        norm_pts = (anchor_pts_bs - center) / half_extent
        # grid_sample expects [BS, D_out, H_out, W_out, 3] in (x, y, z) order
        sample_grid = norm_pts.reshape(B * S, Q, self.num_anchors, 1, 3)
        sampled = F.grid_sample(
            vol, sample_grid, mode="bilinear", padding_mode="border", align_corners=True
        )  # [B*S, 1, Q, N, 1]
        anchor_clear = sampled.view(B, S, Q, self.num_anchors)
        min_clear = anchor_clear.min(dim=-1).values

        # Cover radius bound from anchor segment lengths
        segs = (anchor_pts_bs[..., 1:, :] - anchor_pts_bs[..., :-1, :]).norm(dim=-1)
        cover_rad = 0.5 * segs.max(dim=-1).values

        return ClearanceOutput(
            min_clearance=min_clear,
            anchor_s=s_grid[:, None].expand(B, S, Q, self.num_anchors),
            anchor_pts=anchor_pts_bs,
            cover_radius=cover_rad,
            anchor_clearances=anchor_clear,
            confidence=torch.ones_like(min_clear),
        )
