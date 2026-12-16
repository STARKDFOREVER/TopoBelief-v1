"""Offline episode PyTorch Dataset and batch collation for Stages 1-3.

面向 Stage 1–3 解耦训练的离线轨迹滑动窗口 PyTorch Dataset 封装。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from topobelief.core.types import ObservationHistory, ObstaclePrimitives


def _pad_primitives(arr: np.ndarray, max_count: int, feat_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute `_pad_primitives`.

    中文说明：
    - 作用：实现 `_pad_primitives` 功能逻辑。
    - 输入：`arr` (np.ndarray)、`max_count` (int)、`feat_dim` (int)。
    - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    padded = np.zeros((max_count, feat_dim), dtype=np.float32)
    valid = np.zeros((max_count,), dtype=np.bool_)
    n = min(arr.shape[0], max_count)
    if n > 0:
        padded[:n] = arr[:n]
        valid[:n] = True
    return torch.from_numpy(padded), torch.from_numpy(valid)


class TopoBeliefDataset(Dataset):
    """Sliding-window dataset returning context/future ObservationHistory, GT obstacles, and future target trajectories.

    中文说明：
    - 作用：`TopoBeliefDataset` 核心模块类（继承自 `Dataset`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_slice_history`。
    """

    def __init__(
        self,
        data_dir: str | Path,
        history_len: int = 4,
        future_horizon: int = 12,
        max_boxes: int = 16,
        max_cylinders: int = 8,
        jepa_stride: int = 2,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.history_len = history_len
        self.future_horizon = future_horizon
        self.max_boxes = max_boxes
        self.max_cylinders = max_cylinders
        self.jepa_stride = jepa_stride

        self.episode_files = sorted(self.data_dir.glob("episode_*.npz"))
        if not self.episode_files:
            raise FileNotFoundError(f"No episode_*.npz files found in {self.data_dir}")

        self.episodes: List[Dict[str, np.ndarray]] = []
        self.index: List[Tuple[int, int]] = []
        min_needed = history_len + max(future_horizon, jepa_stride)

        for ep_idx, path in enumerate(self.episode_files):
            with np.load(path) as data:
                ep = {k: data[k] for k in data.files}
            total_t = int(ep["rgb"].shape[0])
            if total_t < min_needed:
                continue
            self.episodes.append(ep)
            ep_local_idx = len(self.episodes) - 1
            for t in range(history_len - 1, total_t - max(future_horizon, jepa_stride)):
                self.index.append((ep_local_idx, t))

        if not self.index:
            raise RuntimeError(
                f"Episodes in {self.data_dir} are shorter than history_len+future_horizon={min_needed}."
            )

    def __len__(self) -> int:
        return len(self.index)

    def _slice_history(self, ep: Dict[str, np.ndarray], end_t: int) -> ObservationHistory:
        """Execute `_slice_history`.

        中文说明：
        - 作用：实现 `TopoBeliefDataset._slice_history` 功能逻辑。
        - 输入：`ep` (Dict[str, np.ndarray])、`end_t` (int)。
        - 输出：`ObservationHistory` 类型结果。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
        """
        start_t = end_t - self.history_len + 1
        sl = slice(start_t, end_t + 1)
        return ObservationHistory(
            rgb=torch.from_numpy(ep["rgb"][sl].copy()),
            depth=torch.from_numpy(ep["depth"][sl].copy()),
            cam_poses=torch.from_numpy(ep["cam_poses"][sl].copy()),
            cam_intrinsics=torch.from_numpy(ep["cam_intrinsics"].copy()),
            observer_state=torch.from_numpy(ep["observer_states"][end_t].copy()),
            target_hist=torch.from_numpy(ep["target_states"][sl].copy()),
            target_valid=torch.from_numpy(ep["target_valid"][sl].copy()),
            dynamic_mask=torch.from_numpy(ep["dynamic_masks"][sl].copy()),
        )

    def __getitem__(self, idx: int) -> Dict[str, object]:
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]

        hist_ctx = self._slice_history(ep, t)
        fut_t = t + self.jepa_stride
        hist_fut = self._slice_history(ep, fut_t)

        # Relative SE(3) camera pose from ctx end frame to future end frame
        pose_ctx = hist_ctx.cam_poses[-1]
        pose_fut = hist_fut.cam_poses[-1]
        delta_pose = torch.linalg.inv(pose_ctx) @ pose_fut
        delta_t = torch.tensor(float(self.jepa_stride), dtype=torch.float32)

        boxes, box_valid = _pad_primitives(ep["boxes"], self.max_boxes, 7)
        cyls, cyl_valid = _pad_primitives(ep["cylinders"], self.max_cylinders, 5)
        obstacles = ObstaclePrimitives(
            boxes=boxes,
            box_valid=box_valid,
            cylinders=cyls,
            cyl_valid=cyl_valid,
        )

        # Future target trajectory [H, 6]: (x, y, z, vx, vy, vz)
        fut_targets = ep["target_states"][t + 1 : t + 1 + self.future_horizon, :6].copy()
        gt_target_trajs = torch.from_numpy(fut_targets.astype(np.float32))

        return {
            "history_ctx": hist_ctx,
            "history_fut": hist_fut,
            "obstacles": obstacles,
            "delta_pose": delta_pose,
            "delta_t": delta_t,
            "gt_target_trajs": gt_target_trajs,
        }


def _stack_histories(items: List[ObservationHistory]) -> ObservationHistory:
    """Execute `_stack_histories`.

    中文说明：
    - 作用：实现 `_stack_histories` 功能逻辑。
    - 输入：`items` (List[ObservationHistory])。
    - 输出：`ObservationHistory` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    return ObservationHistory(
        rgb=torch.stack([x.rgb for x in items], dim=0),
        depth=torch.stack([x.depth for x in items], dim=0),
        cam_poses=torch.stack([x.cam_poses for x in items], dim=0),
        cam_intrinsics=torch.stack([x.cam_intrinsics for x in items], dim=0),
        observer_state=torch.stack([x.observer_state for x in items], dim=0),
        target_hist=torch.stack([x.target_hist for x in items], dim=0),
        target_valid=torch.stack([x.target_valid for x in items], dim=0),
        dynamic_mask=torch.stack([x.dynamic_mask for x in items], dim=0),
    )


def _stack_obstacles(items: List[ObstaclePrimitives]) -> ObstaclePrimitives:
    """Execute `_stack_obstacles`.

    中文说明：
    - 作用：实现 `_stack_obstacles` 功能逻辑。
    - 输入：`items` (List[ObstaclePrimitives])。
    - 输出：`ObstaclePrimitives` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    return ObstaclePrimitives(
        boxes=torch.stack([x.boxes for x in items], dim=0),
        box_valid=torch.stack([x.box_valid for x in items], dim=0),
        cylinders=torch.stack([x.cylinders for x in items], dim=0),
        cyl_valid=torch.stack([x.cyl_valid for x in items], dim=0),
    )


def collate_topobelief_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Collates a list of TopoBeliefDataset items into batched dataclass & tensor containers.

    中文说明：
    - 作用：实现 `collate_topobelief_batch` 功能逻辑。
    - 输入：`batch` (List[Dict[str, object]])。
    - 输出：`Dict[str, object]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    return {
        "history_ctx": _stack_histories([b["history_ctx"] for b in batch]),
        "history_fut": _stack_histories([b["history_fut"] for b in batch]),
        "obstacles": _stack_obstacles([b["obstacles"] for b in batch]),
        "delta_pose": torch.stack([b["delta_pose"] for b in batch], dim=0),
        "delta_t": torch.stack([b["delta_t"] for b in batch], dim=0),
        "gt_target_trajs": torch.stack([b["gt_target_trajs"] for b in batch], dim=0),
    }


def split_dataset_by_episode(
    dataset: TopoBeliefDataset,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Subset, Subset]:
    """Split a TopoBeliefDataset strictly by episode ID to prevent temporal window leakage.

    中文说明：
    - 作用：按完整轨迹（episode）划分训练集与验证集，杜绝同一轨迹相邻滑动窗口跨越训练/验证集的时间与场景几何泄漏。
    - 输入：`dataset` (`TopoBeliefDataset`)、`val_ratio` (float)、`seed` (int)。
    - 输出：`(train_subset, val_subset)`，两者对应的 episode 集合严格不交。
    """
    num_eps = len(dataset.episodes)
    if num_eps <= 1:
        # Degenerate 1-episode dataset: split temporally with a gap buffer
        n = len(dataset)
        split = max(1, int((1.0 - val_ratio) * n))
        return Subset(dataset, list(range(0, split))), Subset(dataset, list(range(split, n)))

    rng = np.random.default_rng(int(seed))
    ep_perm = rng.permutation(num_eps).tolist()
    num_val_eps = max(1, min(num_eps - 1, int(round(val_ratio * num_eps))))
    val_eps = set(ep_perm[:num_val_eps])

    train_indices = [i for i, (ep_idx, _) in enumerate(dataset.index) if ep_idx not in val_eps]
    val_indices = [i for i, (ep_idx, _) in enumerate(dataset.index) if ep_idx in val_eps]
    return Subset(dataset, train_indices), Subset(dataset, val_indices)
