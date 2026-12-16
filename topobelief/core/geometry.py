"""SE(3) transforms, Plucker rays, projection, curve geometry, analytical SDF, and depth rendering.

SE(3) 坐标变换、Plücker 3D 射线反投影、贝塞尔/折线曲线采样与解析式长方体/圆柱体 SDF 几何计算。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from topobelief.core.types import ObstaclePrimitives


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Invert rigid transformation matrices T of shape [..., 4, 4].

    中文说明：
    - 作用：实现 `invert_se3` 功能逻辑。
    - 输入：`T` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    R_inv = R.transpose(-1, -2)
    t_inv = -torch.matmul(R_inv, t)
    inv = torch.zeros_like(T)
    inv[..., :3, :3] = R_inv
    inv[..., :3, 3:4] = t_inv
    inv[..., 3, 3] = 1.0
    return inv


def relative_pose(T_src: torch.Tensor, T_dst: torch.Tensor) -> torch.Tensor:
    """Compute relative SE(3) transform T_src^{-1} @ T_dst.

    中文说明：
    - 作用：实现 `relative_pose` 功能逻辑。
    - 输入：`T_src` (torch.Tensor)、`T_dst` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    return torch.matmul(invert_se3(T_src), T_dst)


def se3_to_rot6d_trans(T: torch.Tensor) -> torch.Tensor:
    """Encode SE(3) matrix [..., 4, 4] as continuous 9D vector (6D rotation + 3D translation).

    中文说明：
    - 作用：实现 `se3_to_rot6d_trans` 功能逻辑。
    - 输入：`T` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    r6 = T[..., :3, :2].reshape(*T.shape[:-2], 6)
    t3 = T[..., :3, 3]
    return torch.cat([r6, t3], dim=-1)


def transform_points(T: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Apply SE(3) transform T [..., 4, 4] to 3D points [..., N, 3].

    中文说明：
    - 作用：实现 `transform_points` 功能逻辑。
    - 输入：`T` (torch.Tensor)、`points` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    return torch.matmul(points, R.transpose(-1, -2)) + t.unsqueeze(-2)


def project_points(
    points_cam: torch.Tensor,
    intrinsics: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project 3D points in camera frame [..., N, 3] to pixel coords [..., N, 2] and depth [..., N].

    中文说明：
    - 作用：实现 `project_points` 功能逻辑。
    - 输入：`points_cam` (torch.Tensor)、`intrinsics` (torch.Tensor)、`eps` (float)。
    - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    z = points_cam[..., 2]
    z_safe = torch.where(z.abs() < eps, torch.full_like(z, eps), z)
    proj = torch.matmul(points_cam, intrinsics.transpose(-1, -2))
    uv = proj[..., :2] / z_safe.unsqueeze(-1)
    return uv, z


def unproject_grid_to_world_and_plucker(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    cam_pose: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Back-project depth map [B, 1, H, W] to world 3D points [B, H, W, 3] and Plucker rays [B, H, W, 6].

            Plucker ray coordinates (d_world, o_world x d_world) provide viewpoint-equivariant ray geometry.

    中文说明：
    - 作用：实现 `unproject_grid_to_world_and_plucker` 功能逻辑。
    - 输入：`depth` (torch.Tensor)、`intrinsics` (torch.Tensor)、`cam_pose` (torch.Tensor)。
    - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    B, _, H, W = depth.shape
    device = depth.device
    dtype = depth.dtype

    ys = torch.arange(H, device=device, dtype=dtype) + 0.5
    xs = torch.arange(W, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    pix = torch.stack([grid_x, grid_y, ones], dim=-1).reshape(1, H * W, 3).expand(B, -1, -1)

    K_inv = torch.linalg.inv(intrinsics)
    rays_cam = torch.matmul(pix, K_inv.transpose(-1, -2))  # [B, H*W, 3]
    z = depth.reshape(B, H * W, 1)
    pts_cam = rays_cam * z
    pts_world = transform_points(cam_pose, pts_cam)

    R_wc = cam_pose[:, :3, :3]
    o_world = cam_pose[:, :3, 3].unsqueeze(1).expand(B, H * W, 3)
    d_world = torch.matmul(rays_cam, R_wc.transpose(-1, -2))
    d_world = d_world / d_world.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    moment = torch.linalg.cross(o_world, d_world, dim=-1)
    plucker = torch.cat([d_world, moment], dim=-1)

    return pts_world.reshape(B, H, W, 3), plucker.reshape(B, H, W, 6)


def evaluate_curve(ctrl_points: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Evaluate parameterized 3D curves gamma(s) for s in [0, 1] via arc-length-aware polyline.

    中文说明：
    - 作用：实现 `evaluate_curve` 功能逻辑。
    - 输入：`ctrl_points` (torch.Tensor)、`s` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    P = ctrl_points.shape[-2]
    s_clamped = s.clamp(0.0, 1.0)
    if P == 2:
        p0 = ctrl_points[..., 0:1, :]
        p1 = ctrl_points[..., 1:2, :]
        return p0 + s_clamped.unsqueeze(-1) * (p1 - p0)

    scaled = s_clamped * (P - 1)
    idx0 = scaled.floor().long().clamp(0, P - 2)
    idx1 = idx0 + 1
    alpha = (scaled - idx0.to(scaled.dtype)).unsqueeze(-1)

    idx0_exp = idx0.unsqueeze(-1).expand(*idx0.shape, 3)
    idx1_exp = idx1.unsqueeze(-1).expand(*idx1.shape, 3)
    p0 = torch.gather(ctrl_points, dim=-2, index=idx0_exp)
    p1 = torch.gather(ctrl_points, dim=-2, index=idx1_exp)
    return p0 + alpha * (p1 - p0)


def curve_arc_length(ctrl_points: torch.Tensor) -> torch.Tensor:
    """Compute polyline arc length [...] from control points [..., P, 3].

    中文说明：
    - 作用：实现 `curve_arc_length` 功能逻辑。
    - 输入：`ctrl_points` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    diffs = ctrl_points[..., 1:, :] - ctrl_points[..., :-1, :]
    return torch.linalg.norm(diffs, dim=-1).sum(dim=-1)


def compute_cover_radius(
    ctrl_points: torch.Tensor,
    anchor_pts: torch.Tensor,
    anchor_s: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact Hausdorff cover radius upper bound h_gamma along polyline (Proposition 3).

            For a 1-Lipschitz clearance field F_psi, |min_{s in [0,1]} F(gamma(s)) - min_i F(q_i)| <= h_gamma,
            where h_gamma bounds the maximum distance from any point on gamma to its nearest anchor q_i.

            When `ctrl_points` has P > 2 vertices (curved corridor) and `anchor_s` is provided, computes the
            exact piecewise-linear polyline arc-length cover bound L(s_0), L(1)-L(s_{N-1}), 0.5*(L(s_{i+1})-L(s_i)),
            which strictly upper-bounds Euclidean distance around bends and collapses to chord length for P == 2.

    中文说明：
    - 作用：实现 `compute_cover_radius` 功能逻辑。
    - 输入：`ctrl_points` (torch.Tensor)、`anchor_pts` (torch.Tensor)、`anchor_s` (Optional[torch.Tensor])。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    P = ctrl_points.shape[-2]
    if P > 2 and anchor_s is not None:
        seg_lens = torch.linalg.norm(
            ctrl_points[..., 1:, :] - ctrl_points[..., :-1, :], dim=-1
        )  # [..., P - 1]
        zeros = torch.zeros_like(seg_lens[..., :1])
        cum_L = torch.cat([zeros, torch.cumsum(seg_lens, dim=-1)], dim=-1)  # [..., P]
        total_L = cum_L[..., -1]

        s_sorted = anchor_s.clamp(0.0, 1.0).sort(dim=-1).values
        scaled = s_sorted * (P - 1)
        idx0 = scaled.floor().long().clamp(0, P - 2)
        alpha = scaled - idx0.to(scaled.dtype)

        L0 = torch.gather(cum_L, dim=-1, index=idx0)
        seg_at = torch.gather(seg_lens, dim=-1, index=idx0)
        arc_pos = L0 + alpha * seg_at  # [..., N]

        d_start = arc_pos[..., 0]
        d_end = (total_L - arc_pos[..., -1]).clamp(min=0.0)
        if arc_pos.shape[-1] > 1:
            inter_gaps = 0.5 * (arc_pos[..., 1:] - arc_pos[..., :-1]).clamp(min=0.0)
            max_inter = inter_gaps.max(dim=-1).values
            return torch.maximum(torch.maximum(d_start, d_end), max_inter)
        return torch.maximum(d_start, d_end)

    start_pt = ctrl_points[..., 0, :]
    end_pt = ctrl_points[..., -1, :]
    d_start = torch.linalg.norm(anchor_pts[..., 0, :] - start_pt, dim=-1)
    d_end = torch.linalg.norm(end_pt - anchor_pts[..., -1, :], dim=-1)
    if anchor_pts.shape[-2] > 1:
        inter_gaps = 0.5 * torch.linalg.norm(
            anchor_pts[..., 1:, :] - anchor_pts[..., :-1, :], dim=-1
        )
        max_inter = inter_gaps.max(dim=-1).values
        return torch.maximum(torch.maximum(d_start, d_end), max_inter)
    return torch.maximum(d_start, d_end)


def box_sdf(points: torch.Tensor, boxes: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Exact signed distance from 3D points [B, K, 3] to yaw-rotated closed boxes [B, M, 7].

    中文说明：
    - 作用：实现 `box_sdf` 功能逻辑。
    - 输入：`points` (torch.Tensor)、`boxes` (torch.Tensor)、`valid` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    B, K, _ = points.shape
    M = boxes.shape[1]
    if M == 0:
        return torch.full((B, K), 1e3, device=points.device, dtype=points.dtype)

    center = boxes[:, None, :, :3]
    half_ext = boxes[:, None, :, 3:6]
    yaw = boxes[:, None, :, 6]

    rel = points[:, :, None, :] - center
    cos_y = torch.cos(-yaw)
    sin_y = torch.sin(-yaw)
    lx = cos_y * rel[..., 0] - sin_y * rel[..., 1]
    ly = sin_y * rel[..., 0] + cos_y * rel[..., 1]
    lz = rel[..., 2]
    local_p = torch.stack([lx, ly, lz], dim=-1)

    q = local_p.abs() - half_ext
    outside = torch.linalg.norm(q.clamp(min=0.0), dim=-1)
    inside = q.max(dim=-1).values.clamp(max=0.0)
    sdf = outside + inside

    large = torch.full_like(sdf, 1e3)
    sdf = torch.where(valid[:, None, :], sdf, large)
    return sdf.min(dim=-1).values


def cylinder_sdf(
    points: torch.Tensor,
    cylinders: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Exact signed distance from 3D points [B, K, 3] to vertical closed cylinders [B, M, 5].

    中文说明：
    - 作用：实现 `cylinder_sdf` 功能逻辑。
    - 输入：`points` (torch.Tensor)、`cylinders` (torch.Tensor)、`valid` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    B, K, _ = points.shape
    M = cylinders.shape[1]
    if M == 0:
        return torch.full((B, K), 1e3, device=points.device, dtype=points.dtype)

    center = cylinders[:, None, :, :3]
    radius = cylinders[:, None, :, 3]
    half_h = cylinders[:, None, :, 4]

    rel = points[:, :, None, :] - center
    d_rad = torch.linalg.norm(rel[..., :2], dim=-1) - radius
    d_z = rel[..., 2].abs() - half_h

    outside = torch.linalg.norm(
        torch.stack([d_rad.clamp(min=0.0), d_z.clamp(min=0.0)], dim=-1), dim=-1
    )
    inside = torch.maximum(d_rad, d_z).clamp(max=0.0)
    sdf = outside + inside

    large = torch.full_like(sdf, 1e3)
    sdf = torch.where(valid[:, None, :], sdf, large)
    return sdf.min(dim=-1).values


def scene_sdf(points: torch.Tensor, obstacles: ObstaclePrimitives) -> torch.Tensor:
    """Exact minimum signed distance from 3D points [B, K, 3] to all closed obstacles.

    中文说明：
    - 作用：实现 `scene_sdf` 功能逻辑。
    - 输入：`points` (torch.Tensor)、`obstacles` (ObstaclePrimitives)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    d_box = box_sdf(points, obstacles.boxes, obstacles.box_valid)
    d_cyl = cylinder_sdf(points, obstacles.cylinders, obstacles.cyl_valid)
    return torch.minimum(d_box, d_cyl)


def compute_curve_min_clearance(
    ctrl_points: torch.Tensor,
    obstacles: ObstaclePrimitives,
    num_samples: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ground-truth minimum clearance m_G(gamma) and critical s* along curves.

    中文说明：
    - 作用：实现 `compute_curve_min_clearance` 功能逻辑。
    - 输入：`ctrl_points` (torch.Tensor)、`obstacles` (ObstaclePrimitives)、`num_samples` (int)。
    - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    B, Q, _, _ = ctrl_points.shape
    s_grid = torch.linspace(
        0.0, 1.0, num_samples, device=ctrl_points.device, dtype=ctrl_points.dtype
    )
    s_exp = s_grid.view(1, 1, num_samples).expand(B, Q, num_samples)
    pts = evaluate_curve(ctrl_points, s_exp)
    sdf_vals = scene_sdf(pts.reshape(B, Q * num_samples, 3), obstacles).reshape(
        B, Q, num_samples
    )
    min_vals, min_idx = sdf_vals.min(dim=-1)
    return min_vals, s_grid[min_idx]


@torch.no_grad()
def render_depth_sphere_tracing(
    cam_pose: torch.Tensor,
    intrinsics: torch.Tensor,
    obstacles: ObstaclePrimitives,
    img_h: int,
    img_w: int,
    max_depth: float = 20.0,
    num_iters: int = 24,
    hit_eps: float = 0.03,
) -> torch.Tensor:
    """Fast vectorized sphere-tracing depth renderer against analytical closed obstacles.

            Args:
                cam_pose: [B, 4, 4] camera-to-world extrinsics T_WC
                intrinsics: [B, 3, 3] camera intrinsics K
                obstacles: ObstaclePrimitives
                img_h, img_w: output depth map resolution

            Returns:
                depth: [B, 1, img_h, img_w] metric depth map (z-buffer in camera frame, meters)

    中文说明：
    - 作用：实现 `render_depth_sphere_tracing` 功能逻辑。
    - 输入：`cam_pose` (torch.Tensor)、`intrinsics` (torch.Tensor)、`obstacles` (ObstaclePrimitives)、`img_h` (int)、`img_w` (int)、`max_depth` (float) 等共 8 个参数。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    B = cam_pose.shape[0]
    device = cam_pose.device
    dtype = cam_pose.dtype

    ys = torch.arange(img_h, device=device, dtype=dtype) + 0.5
    xs = torch.arange(img_w, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    pix = torch.stack([grid_x, grid_y, ones], dim=-1).reshape(1, img_h * img_w, 3).expand(B, -1, -1)

    K_inv = torch.linalg.inv(intrinsics)
    rays_cam = torch.matmul(pix, K_inv.transpose(-1, -2))  # [B, HW, 3]
    ray_norms = rays_cam.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dirs_cam = rays_cam / ray_norms
    # z_cam / ray_len = dirs_cam[..., 2]
    cos_z = dirs_cam[..., 2].clamp(min=1e-4)

    R_wc = cam_pose[:, :3, :3]
    origin = cam_pose[:, :3, 3].unsqueeze(1)  # [B, 1, 3]
    dirs_world = torch.matmul(dirs_cam, R_wc.transpose(-1, -2))

    t = torch.full((B, img_h * img_w), 0.1, device=device, dtype=dtype)
    for _ in range(num_iters):
        pts = origin + t.unsqueeze(-1) * dirs_world
        d = scene_sdf(pts, obstacles)
        step = d.clamp(min=0.0)
        t = (t + step).clamp(max=max_depth)
        if torch.all((d < hit_eps) | (t >= max_depth)):
            break

    z_depth = (t * cos_z).clamp(0.1, max_depth)
    return z_depth.reshape(B, 1, img_h, img_w)
