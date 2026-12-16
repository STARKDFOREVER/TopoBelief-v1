"""Convert TartanAir / TartanAir-V2 trajectories (RGB + Depth + NED poses) into TopoBelief .npz episodes.

将 TartanAir / TartanAir-V2 数据集轨迹（RGB 图像 + 深度图 + AirSim/NED 相机位姿）
一键转换为 TopoBelief Stage 2（纯 RGB Plücker JEPA + STC-Flow）可直接训练的离线 .npz 数据集。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image

from topobelief.data.collector import TrajectoryCollector
from topobelief.envs.airsim_env import airsim_pose_to_T_WC


def build_pinhole_intrinsics(height: int, width: int, fov_deg: float = 90.0) -> np.ndarray:
    """Compute a 3x3 pinhole camera intrinsic matrix K for given resolution and horizontal FoV.

    中文说明：
    - 作用：实现 `build_pinhole_intrinsics` 功能逻辑。
    - 输入：`height` (int)、`width` (int)、`fov_deg` (float)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    fx = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    fy = fx
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def load_tartanair_poses_ned(pose_file: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load TartanAir pose_left.txt lines (`tx ty tz qx qy qz qw` in NED frame).

    中文说明：
    - 作用：实现 `load_tartanair_poses_ned` 功能逻辑。
    - 输入：`pose_file` (Path)。
    - 输出：`Tuple[np.ndarray, np.ndarray]` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    raw = np.loadtxt(str(pose_file), dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.shape[1] < 7:
        raise ValueError(f"Expected >= 7 columns in {pose_file}, got shape {raw.shape}")
    pos_ned = raw[:, :3]
    # TartanAir stores (qx, qy, qz, qw); airsim_pose_to_T_WC expects (qw, qx, qy, qz).
    quat_wxyz = np.stack([raw[:, 6], raw[:, 3], raw[:, 4], raw[:, 5]], axis=-1)
    return pos_ned, quat_wxyz


def discover_tartanair_trajectories(root: Path) -> List[Path]:
    """Recursively find TartanAir trajectory folders containing `image_left` and `pose_left.txt`.

    中文说明：
    - 作用：实现 `discover_tartanair_trajectories` 功能逻辑。
    - 输入：`root` (Path)。
    - 输出：`List[Path]` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    found: List[Path] = []
    for pose_file in sorted(root.rglob("pose_left.txt")):
        traj_dir = pose_file.parent
        if (traj_dir / "image_left").is_dir():
            found.append(traj_dir)
    return found


def load_rgb_frame(path: Path, height: int, width: int) -> np.ndarray:
    """Load an RGB image, resize to (H, W), and normalize to float32 [3, H, W] in [0, 1].

    中文说明：
    - 作用：实现 `load_rgb_frame` 功能逻辑。
    - 输入：`path` (Path)、`height` (int)、`width` (int)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    im = Image.open(path).convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def load_depth_frame(
    depth_dir: Path,
    frame_stem: str,
    height: int,
    width: int,
    max_depth: float = 20.0,
) -> np.ndarray:
    """Load matching TartanAir depth `.npy` (if present), sanitize NaNs, and resize to [1, H, W].

    中文说明：
    - 作用：实现 `load_depth_frame` 功能逻辑。
    - 输入：`depth_dir` (Path)、`frame_stem` (str)、`height` (int)、`width` (int)、`max_depth` (float)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    cand_names = [
        f"{frame_stem.replace('_left', '_left_depth')}.npy",
        f"{frame_stem}_depth.npy",
        f"{frame_stem}.npy",
    ]
    depth_path: Optional[Path] = None
    for name in cand_names:
        p = depth_dir / name
        if p.exists():
            depth_path = p
            break

    if depth_path is None:
        return np.full((1, height, width), max_depth * 0.5, dtype=np.float32)

    d = np.load(str(depth_path)).astype(np.float32)
    d = np.nan_to_num(d, nan=max_depth, posinf=max_depth, neginf=0.1)
    d = np.clip(d, 0.05, max_depth)
    if d.shape != (height, width):
        d_im = Image.fromarray(d, mode="F").resize((width, height), Image.Resampling.NEAREST)
        d = np.asarray(d_im, dtype=np.float32)
    return d[None, :, :]


def convert_tartanair_dataset(
    tartanair_dir: str | Path,
    output_dir: str | Path,
    img_height: int = 128,
    img_width: int = 128,
    episode_steps: int = 80,
    stride: int = 40,
    dt: float = 0.1,
    fov_deg: float = 90.0,
    max_depth: float = 20.0,
    max_episodes: Optional[int] = None,
    virtual_target_dist: float = 3.5,
) -> List[Path]:
    """Convert TartanAir trajectories into TopoBelief compressed `.npz` episodes.

        Because TartanAir provides photorealistic AirSim RGB-D + exact 6-DoF SE(3) poses without an
        active moving target, a smooth virtual target trajectory is synthesized along the camera's
        forward look-ahead ray in free space so Stage 2 (Pure-RGB Plücker JEPA + STC-Flow) and
        OfflineEpisodeDataset work directly out of the box.

    中文说明：
    - 作用：实现 `convert_tartanair_dataset` 功能逻辑。
    - 输入：`tartanair_dir` (str | Path)、`output_dir` (str | Path)、`img_height` (int)、`img_width` (int)、`episode_steps` (int)、`stride` (int) 等共 11 个参数。
    - 输出：`List[Path]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    root = Path(tartanair_dir)
    traj_dirs = discover_tartanair_trajectories(root)
    if not traj_dirs:
        raise FileNotFoundError(
            f"No TartanAir trajectories found under {root} (expected image_left/ + pose_left.txt)."
        )

    collector = TrajectoryCollector(output_dir)
    K = build_pinhole_intrinsics(img_height, img_width, fov_deg=fov_deg)
    empty_boxes = np.zeros((0, 7), dtype=np.float32)
    empty_cyls = np.zeros((0, 5), dtype=np.float32)

    saved_paths: List[Path] = []
    ep_id = 0

    for traj_dir in traj_dirs:
        img_paths = sorted((traj_dir / "image_left").glob("*.png"))
        if not img_paths:
            img_paths = sorted((traj_dir / "image_left").glob("*.jpg"))
        pos_ned, quat_wxyz = load_tartanair_poses_ned(traj_dir / "pose_left.txt")
        n_frames = min(len(img_paths), len(pos_ned))
        if n_frames < episode_steps:
            continue

        # Convert all poses from AirSim/TartanAir NED to TopoBelief ENU T_WC (camera-to-world)
        T_WCs = np.stack(
            [airsim_pose_to_T_WC(pos_ned[i], tuple(quat_wxyz[i].tolist())) for i in range(n_frames)],
            axis=0,
        ).astype(np.float32)

        obs_pos = T_WCs[:, :3, 3]
        obs_vel = np.zeros_like(obs_pos)
        obs_vel[1:] = (obs_pos[1:] - obs_pos[:-1]) / max(dt, 1e-3)
        obs_acc = np.zeros_like(obs_pos)
        obs_acc[1:] = (obs_vel[1:] - obs_vel[:-1]) / max(dt, 1e-3)

        # Synthesize smooth forward virtual target along camera +Z optical axis in world ENU
        cam_fwd = T_WCs[:, :3, 2]
        tgt_pos = obs_pos + virtual_target_dist * cam_fwd
        tgt_vel = np.zeros_like(tgt_pos)
        tgt_vel[1:] = (tgt_pos[1:] - tgt_pos[:-1]) / max(dt, 1e-3)

        depth_dir = traj_dir / "depth_left"
        for start in range(0, n_frames - episode_steps + 1, max(1, stride)):
            if max_episodes is not None and ep_id >= max_episodes:
                return saved_paths
            collector.start_episode(cam_intrinsics=K, boxes=empty_boxes, cylinders=empty_cyls)
            for idx in range(start, start + episode_steps):
                rgb = load_rgb_frame(img_paths[idx], img_height, img_width)
                depth = load_depth_frame(depth_dir, img_paths[idx].stem, img_height, img_width, max_depth=max_depth)
                obs_state = np.concatenate([obs_pos[idx], obs_vel[idx], obs_acc[idx]], axis=0).astype(np.float32)
                tgt_state = np.concatenate(
                    [tgt_pos[idx], tgt_vel[idx], np.array([1.0], dtype=np.float32)], axis=0
                ).astype(np.float32)
                dyn_mask = np.zeros((1, img_height, img_width), dtype=np.float32)
                collector.add_step(
                    rgb=rgb,
                    depth=depth,
                    cam_pose=T_WCs[idx],
                    observer_state=obs_state,
                    target_state=tgt_state,
                    target_valid=True,
                    dynamic_mask=dyn_mask,
                )
            saved_paths.append(collector.save_episode(ep_id))
            ep_id += 1

    return saved_paths


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for TartanAir conversion.

    中文说明：
    - 作用：实现 `parse_args` 功能逻辑。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：`argparse.Namespace` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过 argparse 定义并解析命令行参数配置。
    """
    p = argparse.ArgumentParser(description="Convert TartanAir trajectories to TopoBelief .npz episodes")
    p.add_argument("--tartanair-dir", type=str, required=True, help="Root folder containing TartanAir trajectories.")
    p.add_argument("--output-dir", type=str, default="data/tartanair_episodes", help="Output directory for .npz files.")
    p.add_argument("--img-height", type=int, default=128)
    p.add_argument("--img-width", type=int, default=128)
    p.add_argument("--episode-steps", type=int, default=80, help="Frames per output episode (must be >= 16).")
    p.add_argument("--stride", type=int, default=40, help="Sliding-window stride between episodes.")
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--fov-deg", type=float, default=90.0)
    p.add_argument("--max-depth", type=float, default=20.0)
    p.add_argument("--max-episodes", type=int, default=None, help="Optional cap on total exported episodes.")
    return p.parse_args()


def main() -> None:
    """CLI entrypoint for converting TartanAir trajectories to TopoBelief .npz format.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    args = parse_args()
    paths = convert_tartanair_dataset(
        tartanair_dir=args.tartanair_dir,
        output_dir=args.output_dir,
        img_height=args.img_height,
        img_width=args.img_width,
        episode_steps=args.episode_steps,
        stride=args.stride,
        dt=args.dt,
        fov_deg=args.fov_deg,
        max_depth=args.max_depth,
        max_episodes=args.max_episodes,
    )
    print(f"[TartanAir] Converted {len(paths)} episodes into {args.output_dir}")


if __name__ == "__main__":
    main()
