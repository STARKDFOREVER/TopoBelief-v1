"""Offline Hybrid Multimodal Privileged Scene Teacher T_eta -> xi^G.

Combines up to three offline privileged signals (all removed at online inference, where
only pure RGB -> JEPA -> STC-Flow runs):
  1. Unprojected 3D RGB-D surface point cloud from privileged multi-frame history
     (works in ANY AirSim / Webots / real-world mesh scene without manual box labels).
  2. Exact closed 3D obstacle primitives (boxes & cylinders) when provided by simulator,
     supplying complete back-side geometry hidden behind occluders.
  3. Optional external privileged visual tokens (e.g., multi-view DINOv3 / V-JEPA 2).

Stage 1 离线特权场景教师，融合多模态 RGB-D 特征与精确三维障碍物几何编码供 Stage 2 蒸馏。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.geometry import unproject_grid_to_world_and_plucker
from topobelief.core.registry import PRIVILEGED_TEACHER_REGISTRY
from topobelief.core.types import ObservationHistory, ObstaclePrimitives
from topobelief.models.flow.base import BasePrivilegedTeacher


def _fourier_encode_xyz(xyz: torch.Tensor, num_freqs: int) -> torch.Tensor:
    """Execute `_fourier_encode_xyz`.

    中文说明：
    - 作用：实现 `_fourier_encode_xyz` 功能逻辑。
    - 输入：`xyz` (torch.Tensor)、`num_freqs` (int)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    freqs = 2.0 ** torch.arange(num_freqs, device=xyz.device, dtype=xyz.dtype)
    angles = xyz.unsqueeze(-1) * freqs
    return torch.cat([xyz, torch.sin(angles).flatten(-2), torch.cos(angles).flatten(-2)], dim=-1)


@PRIVILEGED_TEACHER_REGISTRY.register("privileged_scene_teacher")
class PrivilegedSceneTeacher(BasePrivilegedTeacher):
    """Perceiver-style multimodal privileged scene encoder mapping (G, RGB-D) -> xi^G.

            Backward-compatible with primitive-only calls (`encode_gt(obstacles)`) while natively
            supporting RGB-D unprojected 3D point clouds (`encode_gt(obstacles, history=history_ctx)`
            or `encode_gt(None, history=history_ctx)`) for arbitrary AirSim / Webots / real scenes.

    中文说明：
    - 作用：`PrivilegedSceneTeacher` 核心模块类（继承自 `BasePrivilegedTeacher`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_encode_rgbd_history`、`encode_gt`。
    """

    def __init__(
        self,
        num_scene_tokens: int = 32,
        scene_dim: int = 128,
        hidden_dim: Optional[int] = None,
        num_heads: int = 4,
        num_layers: int = 2,
        num_cross_layers: int = 1,
        use_fourier_pos: bool = False,
        num_fourier_freqs: int = 6,
        use_rgbd_points: bool = True,
        rgbd_grid_size: int = 6,
        max_depth: float = 20.0,
        visual_dim: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_scene_tokens = num_scene_tokens
        self.scene_dim = scene_dim
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else int(scene_dim)
        self.num_cross_layers = max(1, int(num_cross_layers))
        self.use_fourier_pos = bool(use_fourier_pos)
        self.num_fourier_freqs = int(num_fourier_freqs)
        self.use_rgbd_points = bool(use_rgbd_points)
        self.rgbd_grid_size = int(rgbd_grid_size)
        self.max_depth = float(max_depth)

        pos_extra = 3 * 2 * self.num_fourier_freqs if self.use_fourier_pos else 0
        # 0: Box primitive [cx, cy, cz (+ Fourier), hx, hy, hz, sin(yaw), cos(yaw), log_vol]
        self.box_encoder = nn.Sequential(
            nn.Linear(9 + pos_extra, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # 1: Cylinder primitive [cx, cy, cz (+ Fourier), radius, half_h, log_vol]
        self.cyl_encoder = nn.Sequential(
            nn.Linear(6 + pos_extra, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # 2: Unprojected RGB-D 3D surface point [x, y, z (+ Fourier), r, g, b, depth_norm]
        self.rgbd_point_encoder = nn.Sequential(
            nn.Linear(7 + pos_extra, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # Type embeddings: 0=box, 1=cyl, 2=rgbd_3d_point, 3=privileged_visual_token
        self.type_embed = nn.Embedding(4, self.hidden_dim)

        self.visual_proj: Optional[nn.Module] = None
        if visual_dim is not None and int(visual_dim) > 0:
            self.visual_proj = nn.Sequential(
                nn.Linear(int(visual_dim), self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
            )

        self.latent_queries = nn.Parameter(
            torch.randn(1, num_scene_tokens, self.hidden_dim) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(self.hidden_dim)

        self.extra_cross_attns = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=self.hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
                )
                for _ in range(self.num_cross_layers - 1)
            ]
        )
        self.extra_cross_norms = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.num_cross_layers - 1)]
        )
        self.extra_cross_ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(self.hidden_dim),
                    nn.Linear(self.hidden_dim, self.hidden_dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.hidden_dim * 4, self.hidden_dim),
                )
                for _ in range(self.num_cross_layers - 1)
            ]
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=num_heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.self_attn = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.out_proj: nn.Module = (
            nn.Linear(self.hidden_dim, scene_dim) if self.hidden_dim != scene_dim else nn.Identity()
        )
        self.out_norm = nn.LayerNorm(scene_dim)

    def _encode_rgbd_history(
        self,
        history: ObservationHistory,
        ref_origin: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unproject privileged multi-frame RGB-D into world-frame 3D colored surface tokens.

        中文说明：
        - 作用：实现 `PrivilegedSceneTeacher._encode_rgbd_history` 功能逻辑。
        - 输入：`history` (ObservationHistory)、`ref_origin` (Optional[torch.Tensor])。
        - 输出：`tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, T, _, H_img, W_img = history.rgb.shape
        G = self.rgbd_grid_size
        device = history.rgb.device
        dtype = history.rgb.dtype

        # Static mask removes dynamic target pixels so teacher encodes static scene geometry
        static_mask = (1.0 - history.dynamic_mask.to(dtype)).clamp(0.0, 1.0)
        rgb_ds = F.interpolate(
            history.rgb.reshape(B * T, 3, H_img, W_img), size=(G, G), mode="bilinear", align_corners=False
        )
        depth_ds = F.interpolate(
            history.depth.reshape(B * T, 1, H_img, W_img), size=(G, G), mode="bilinear", align_corners=False
        ).clamp(0.1, self.max_depth)
        static_ds = F.interpolate(
            static_mask.reshape(B * T, 1, H_img, W_img), size=(G, G), mode="area"
        )

        K_scaled = history.cam_intrinsics.clone()
        K_scaled[:, 0, :] *= G / float(W_img)
        K_scaled[:, 1, :] *= G / float(H_img)
        K_exp = K_scaled[:, None].expand(B, T, 3, 3).reshape(B * T, 3, 3)
        poses_flat = history.cam_poses.reshape(B * T, 4, 4)

        pts_world, _ = unproject_grid_to_world_and_plucker(depth_ds, K_exp, poses_flat)
        pts_world = pts_world.reshape(B, T * G * G, 3)
        if ref_origin is not None:
            pts_world = pts_world - ref_origin[:, None, :]

        pts_enc = _fourier_encode_xyz(pts_world, self.num_fourier_freqs) if self.use_fourier_pos else pts_world
        rgb_flat = rgb_ds.flatten(2).transpose(1, 2).reshape(B, T * G * G, 3)
        depth_norm = (depth_ds.flatten(2).transpose(1, 2).reshape(B, T * G * G, 1)) / self.max_depth
        pt_feat = torch.cat([pts_enc, rgb_flat, depth_norm], dim=-1)

        pt_tok = self.rgbd_point_encoder(pt_feat) + self.type_embed(
            torch.full((1,), 2, dtype=torch.long, device=device)
        )
        valid_depth = (depth_ds.reshape(B, T * G * G) < (self.max_depth - 0.25)) & (
            static_ds.reshape(B, T * G * G) > 0.3
        )
        return pt_tok, valid_depth

    def encode_gt(
        self,
        gt_obstacles: Optional[ObstaclePrimitives] = None,
        ref_origin: Optional[torch.Tensor] = None,
        history: Optional[ObservationHistory] = None,
        privileged_visual_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode privileged obstacle primitives and/or RGB-D point clouds into xi^G [B, N_g, d_g].

        中文说明：
        - 作用：实现 `PrivilegedSceneTeacher.encode_gt` 功能逻辑。
        - 输入：`gt_obstacles` (Optional[ObstaclePrimitives])、`ref_origin` (Optional[torch.Tensor])、`history` (Optional[ObservationHistory])、`privileged_visual_tokens` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        token_parts: List[torch.Tensor] = []
        mask_parts: List[torch.Tensor] = []
        B: Optional[int] = None
        device: Optional[torch.device] = None

        if gt_obstacles is not None:
            B = gt_obstacles.boxes.shape[0]
            device = gt_obstacles.boxes.device
            box_c = gt_obstacles.boxes[..., :3]
            cyl_c = gt_obstacles.cylinders[..., :3]
            if ref_origin is not None:
                box_c = box_c - ref_origin[:, None, :]
                cyl_c = cyl_c - ref_origin[:, None, :]

            box_c_enc = _fourier_encode_xyz(box_c, self.num_fourier_freqs) if self.use_fourier_pos else box_c
            cyl_c_enc = _fourier_encode_xyz(cyl_c, self.num_fourier_freqs) if self.use_fourier_pos else cyl_c

            box_h = gt_obstacles.boxes[..., 3:6].clamp(min=1e-3)
            box_yaw = gt_obstacles.boxes[..., 6:7]
            box_vol = torch.log(8.0 * box_h.prod(dim=-1, keepdim=True) + 1e-4)
            box_feat = torch.cat(
                [box_c_enc, box_h, torch.sin(box_yaw), torch.cos(box_yaw), box_vol], dim=-1
            )

            cyl_r = gt_obstacles.cylinders[..., 3:4].clamp(min=1e-3)
            cyl_h = gt_obstacles.cylinders[..., 4:5].clamp(min=1e-3)
            cyl_vol = torch.log(2.0 * torch.pi * (cyl_r ** 2) * cyl_h + 1e-4)
            cyl_feat = torch.cat([cyl_c_enc, cyl_r, cyl_h, cyl_vol], dim=-1)

            box_tok = self.box_encoder(box_feat) + self.type_embed(
                torch.zeros(1, dtype=torch.long, device=device)
            )
            cyl_tok = self.cyl_encoder(cyl_feat) + self.type_embed(
                torch.ones(1, dtype=torch.long, device=device)
            )
            token_parts.extend([box_tok, cyl_tok])
            mask_parts.extend([gt_obstacles.box_valid, gt_obstacles.cyl_valid])

        if self.use_rgbd_points and history is not None:
            B = history.rgb.shape[0]
            device = history.rgb.device
            pt_tok, pt_valid = self._encode_rgbd_history(history, ref_origin=ref_origin)
            token_parts.append(pt_tok)
            mask_parts.append(pt_valid)

        if privileged_visual_tokens is not None and self.visual_proj is not None:
            B = privileged_visual_tokens.shape[0]
            device = privileged_visual_tokens.device
            vis_tok = self.visual_proj(privileged_visual_tokens) + self.type_embed(
                torch.full((1,), 3, dtype=torch.long, device=device)
            )
            token_parts.append(vis_tok)
            mask_parts.append(torch.ones(B, vis_tok.shape[1], dtype=torch.bool, device=device))

        if not token_parts or B is None or device is None:
            raise ValueError("PrivilegedSceneTeacher.encode_gt requires at least one of gt_obstacles, history, or privileged_visual_tokens.")

        obs_tokens = torch.cat(token_parts, dim=1)
        valid_mask = torch.cat(mask_parts, dim=1)

        all_invalid = ~valid_mask.any(dim=1)
        if all_invalid.any():
            valid_mask = valid_mask.clone()
            valid_mask[all_invalid, 0] = True

        h = self.latent_queries.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(
            query=h,
            key=obs_tokens,
            value=obs_tokens,
            key_padding_mask=~valid_mask,
            need_weights=False,
        )
        h = self.cross_norm(h + attn_out)

        for ca, cn, ffn in zip(self.extra_cross_attns, self.extra_cross_norms, self.extra_cross_ffns):
            ca_out, _ = ca(
                query=h,
                key=obs_tokens,
                value=obs_tokens,
                key_padding_mask=~valid_mask,
                need_weights=False,
            )
            h = cn(h + ca_out)
            h = h + ffn(h)

        h = self.self_attn(h)
        return self.out_norm(self.out_proj(h))
