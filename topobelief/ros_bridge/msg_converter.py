"""Converters between ROS topics and TopoBelief ObservationHistory / StrategicDecision.

ROS1 图像/深度/里程计消息与 TopoBelief PyTorch 张量之间的双向转换与 NaN/Inf 清洗工具。
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

from topobelief.core.types import ObservationHistory, StrategicDecision


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Execute `quat_to_rot_matrix`.

    中文：实现 `quat_to_rot_matrix` 核心逻辑。
    """
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) + 1e-12
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def quat_to_euler(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Execute `quat_to_euler`.

    中文：实现 `quat_to_euler` 核心逻辑。
    """
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float32)


def odom_to_se3(pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Execute `odom_to_se3`.

    中文：实现 `odom_to_se3` 核心逻辑。
    """
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = quat_to_rot_matrix(*quat_xyzw)
    T[:3, 3] = np.asarray(pos, dtype=np.float32)
    return T


def project_target_dynamic_mask(
    target_pos_world: np.ndarray,
    cam_pose_wc: np.ndarray,
    intrinsics: np.ndarray,
    img_h: int,
    img_w: int,
    target_radius_m: float = 0.6,
) -> np.ndarray:
    """Project 3D target bounding sphere into image plane to build binary dynamic mask M [1, H, W].

    中文：实现 `project_target_dynamic_mask` 核心逻辑。
    """
    mask = np.zeros((1, img_h, img_w), dtype=np.float32)
    R_wc = cam_pose_wc[:3, :3]
    t_wc = cam_pose_wc[:3, 3]
    p_cam = R_wc.T @ (target_pos_world - t_wc)
    z = float(p_cam[2])
    if z <= 0.15:
        return mask

    uv = intrinsics @ p_cam
    u = float(uv[0] / z)
    v = float(uv[1] / z)
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    ru = max(int(round(fx * target_radius_m / z)), 2)
    rv = max(int(round(fy * target_radius_m / z)), 2)

    u0, u1 = max(0, int(u) - ru), min(img_w, int(u) + ru + 1)
    v0, v1 = max(0, int(v) - rv), min(img_h, int(v) + rv + 1)
    if u0 < u1 and v0 < v1:
        mask[0, v0:v1, u0:u1] = 1.0
    return mask


class HistoryRingBuffer:
    """Fixed-length rolling buffer assembling ROS frames into a batched ObservationHistory (B=1).

    中文说明：`HistoryRingBuffer` 核心类实现，封装对应模块的状态、前向推理与接口契约。
    """

    def __init__(self, history_len: int, cam_intrinsics: np.ndarray) -> None:
        self.history_len = history_len
        self.cam_intrinsics = np.asarray(cam_intrinsics, dtype=np.float32)
        self._rgb: Deque[np.ndarray] = deque(maxlen=history_len)
        self._depth: Deque[np.ndarray] = deque(maxlen=history_len)
        self._poses: Deque[np.ndarray] = deque(maxlen=history_len)
        self._target: Deque[np.ndarray] = deque(maxlen=history_len)
        self._valid: Deque[bool] = deque(maxlen=history_len)
        self._dyn_mask: Deque[np.ndarray] = deque(maxlen=history_len)
        self._last_observer_state: Optional[np.ndarray] = None

    def push(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        cam_pose: np.ndarray,
        observer_state: np.ndarray,
        target_state: np.ndarray,
        target_valid: bool,
        dynamic_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Execute `push`.

        中文：实现 `HistoryRingBuffer.push` 核心逻辑。
        """
        H_img, W_img = depth.shape[-2], depth.shape[-1]
        if dynamic_mask is None:
            if target_valid:
                dynamic_mask = project_target_dynamic_mask(
                    target_pos_world=target_state[:3],
                    cam_pose_wc=cam_pose,
                    intrinsics=self.cam_intrinsics,
                    img_h=H_img,
                    img_w=W_img,
                )
            else:
                dynamic_mask = np.zeros((1, H_img, W_img), dtype=np.float32)

        self._rgb.append(np.asarray(rgb, dtype=np.float32))
        self._depth.append(np.asarray(depth, dtype=np.float32))
        self._poses.append(np.asarray(cam_pose, dtype=np.float32))
        self._target.append(np.asarray(target_state, dtype=np.float32))
        self._valid.append(bool(target_valid))
        self._dyn_mask.append(np.asarray(dynamic_mask, dtype=np.float32))
        self._last_observer_state = np.asarray(observer_state, dtype=np.float32)

    @property
    def ready(self) -> bool:
        """Execute `ready`.

        中文：实现 `HistoryRingBuffer.ready` 核心逻辑。
        """
        return len(self._rgb) == self.history_len and self._last_observer_state is not None

    def to_observation_history(self) -> ObservationHistory:
        """Execute `to_observation_history`.

        中文：实现 `HistoryRingBuffer.to_observation_history` 核心逻辑。
        """
        if not self.ready:
            raise RuntimeError(
                f"HistoryRingBuffer has {len(self._rgb)}/{self.history_len} frames."
            )
        return ObservationHistory(
            rgb=torch.from_numpy(np.stack(list(self._rgb), axis=0)).unsqueeze(0),
            depth=torch.from_numpy(np.stack(list(self._depth), axis=0)).unsqueeze(0),
            cam_poses=torch.from_numpy(np.stack(list(self._poses), axis=0)).unsqueeze(0),
            cam_intrinsics=torch.from_numpy(self.cam_intrinsics).unsqueeze(0),
            observer_state=torch.from_numpy(self._last_observer_state).unsqueeze(0),
            target_hist=torch.from_numpy(np.stack(list(self._target), axis=0)).unsqueeze(0),
            target_valid=torch.tensor(list(self._valid), dtype=torch.bool).unsqueeze(0),
            dynamic_mask=torch.from_numpy(np.stack(list(self._dyn_mask), axis=0)).unsqueeze(0),
        )


def strategic_goal_to_dict(decision: StrategicDecision, lookahead_step: int = 2) -> Dict[str, float]:
    """Execute `strategic_goal_to_dict`.

    中文：实现 `strategic_goal_to_dict` 核心逻辑。
    """
    traj = decision.best_trajectory[0]
    yaws = decision.best_yaw[0]
    idx = min(lookahead_step, traj.shape[0] - 1)
    pt = traj[idx].detach().cpu().numpy()
    return {
        "x": float(pt[0]),
        "y": float(pt[1]),
        "z": float(pt[2]),
        "yaw": float(yaws[idx].detach().cpu().item()),
    }


def strategic_traj_to_waypoints(decision: StrategicDecision) -> List[Dict[str, float]]:
    """Export full horizon strategic trajectory A_t^{O*} for nav_msgs/Path publication.

    中文：实现 `strategic_traj_to_waypoints` 核心逻辑。
    """
    traj = decision.best_trajectory[0].detach().cpu().numpy()
    yaws = decision.best_yaw[0].detach().cpu().numpy()
    return [
        {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": float(y)}
        for p, y in zip(traj, yaws)
    ]
