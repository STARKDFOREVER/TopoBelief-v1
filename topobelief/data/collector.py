"""Stage 0 offline episode collector writing compressed .npz episode archives.

Stage 0 四类三维遮挡/分叉场景的离线 .npz 轨迹与 RGB-D/位姿数据采集器。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class TrajectoryCollector:
    """Buffers per-step observations and obstacle primitives and saves each episode to .npz.

    中文说明：`TrajectoryCollector` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._cam_intrinsics: Optional[np.ndarray] = None
        self._boxes: Optional[np.ndarray] = None
        self._cylinders: Optional[np.ndarray] = None
        self._steps: Dict[str, List[np.ndarray]] = {}

    def start_episode(
        self,
        cam_intrinsics: np.ndarray,
        boxes: np.ndarray,
        cylinders: np.ndarray,
    ) -> None:
        """Execute `start_episode`.

        中文：实现 `TrajectoryCollector.start_episode` 核心逻辑。
        """
        self._cam_intrinsics = np.asarray(cam_intrinsics, dtype=np.float32)
        self._boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 7)
        self._cylinders = np.asarray(cylinders, dtype=np.float32).reshape(-1, 5)
        self._steps = {
            "rgb": [],
            "depth": [],
            "cam_poses": [],
            "observer_states": [],
            "target_states": [],
            "target_valid": [],
            "dynamic_masks": [],
        }

    def add_step(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        cam_pose: np.ndarray,
        observer_state: np.ndarray,
        target_state: np.ndarray,
        target_valid: bool,
        dynamic_mask: np.ndarray,
    ) -> None:
        """Execute `add_step`.

        中文：实现 `TrajectoryCollector.add_step` 核心逻辑。
        """
        self._steps["rgb"].append(np.asarray(rgb, dtype=np.float32))
        self._steps["depth"].append(np.asarray(depth, dtype=np.float32))
        self._steps["cam_poses"].append(np.asarray(cam_pose, dtype=np.float32))
        self._steps["observer_states"].append(np.asarray(observer_state, dtype=np.float32))
        self._steps["target_states"].append(np.asarray(target_state, dtype=np.float32))
        self._steps["target_valid"].append(np.asarray(target_valid, dtype=np.bool_))
        self._steps["dynamic_masks"].append(np.asarray(dynamic_mask, dtype=np.float32))

    def save_episode(self, ep_id: int) -> Path:
        """Execute `save_episode`.

        中文：执行 `save_episode` 对应的数据/权重/报表读写与导出操作。
        """
        assert self._cam_intrinsics is not None
        assert self._boxes is not None
        assert self._cylinders is not None
        out_path = self.data_dir / f"episode_{ep_id:05d}.npz"
        np.savez_compressed(
            out_path,
            cam_intrinsics=self._cam_intrinsics,
            boxes=self._boxes,
            cylinders=self._cylinders,
            rgb=np.stack(self._steps["rgb"], axis=0),
            depth=np.stack(self._steps["depth"], axis=0),
            cam_poses=np.stack(self._steps["cam_poses"], axis=0),
            observer_states=np.stack(self._steps["observer_states"], axis=0),
            target_states=np.stack(self._steps["target_states"], axis=0),
            target_valid=np.stack(self._steps["target_valid"], axis=0),
            dynamic_masks=np.stack(self._steps["dynamic_masks"], axis=0),
        )
        return out_path
