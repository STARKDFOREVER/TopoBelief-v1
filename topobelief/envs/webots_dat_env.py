"""DAT-inspired Webots 6-DoF Active Aerial Tracking Environment.

Borrows key benchmark design principles from DAT (Drone Active Tracking /
Distractor-Aware Active Tracking):
1. Autonomous evasive/bifurcation target agent + moving distractor agents
   that cross paths near occluders to stress-test belief disambiguation.
2. Standardized DAT active-tracking reward & visibility metrics (ideal radial
   distance band, horizontal FOV alignment, LOS occlusion raycast, collision).
3. Clean decoupled TCP IPC bridge to a Webots Supervisor controller
   (`sim/webots/controllers/topobelief_dat_supervisor/topobelief_dat_supervisor.py`)
   so PyTorch GPU training/eval runs cleanly outside Webots's embedded Python,
   plus an exact offline `mode="mock"` mirror for unit testing & dry-runs.

Webots DAT 主动跟踪环境封装，支持首次 reset() 延迟 TCP 连接（端口 5556）、DAT 奖励与离线 Mock 模式。
"""

from __future__ import annotations

import json
import math
import socket
import struct
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from topobelief.core.geometry import compute_curve_min_clearance
from topobelief.core.types import (
    ObservationHistory,
    ObstaclePrimitives,
    StrategicDecision,
)
from topobelief.envs.base import BaseTrackingEnv, DeterministicSafetyExecutor, StepInfo
from topobelief.envs.scenarios import (
    SCENARIO_TYPES,
    ScenarioSpec,
    build_scenario,
    look_at_camera_pose,
)
from topobelief.ros_bridge.msg_converter import project_target_dynamic_mask


@dataclass
class DATRewardConfig:
    """DAT-style active tracking reward parameters.

    中文说明：
    - 作用：`DATRewardConfig` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：数据容器/配置结构。
    """

    ideal_distance: float = 3.2
    max_distance: float = 10.0
    max_fov_rad: float = math.radians(40.0)
    occlusion_penalty: float = -0.5
    collision_penalty: float = -5.0


def compute_dat_tracking_reward(
    p_obs: np.ndarray,
    yaw_obs: float,
    p_tgt: np.ndarray,
    is_visible: bool,
    collided: bool,
    cfg: DATRewardConfig = DATRewardConfig(),
) -> float:
    """Compute DAT-style dense active tracking reward (distance + azimuth alignment + visibility).

    中文说明：
    - 作用：实现 `compute_dat_tracking_reward` 功能逻辑。
    - 输入：`p_obs` (np.ndarray)、`yaw_obs` (float)、`p_tgt` (np.ndarray)、`is_visible` (bool)、`collided` (bool)、`cfg` (DATRewardConfig)。
    - 输出：`float` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if collided:
        return cfg.collision_penalty
    rel = p_tgt - p_obs
    dist = float(np.linalg.norm(rel[:2]))
    target_bearing = math.atan2(float(rel[1]), float(rel[0]))
    angle_err = abs((target_bearing - yaw_obs + math.pi) % (2.0 * math.pi) - math.pi)

    r_dist = max(0.0, 1.0 - abs(dist - cfg.ideal_distance) / max(cfg.max_distance, 1e-3))
    r_ang = max(0.0, 1.0 - angle_err / max(cfg.max_fov_rad, 1e-3))
    if not is_visible:
        return cfg.occlusion_penalty + 0.1 * r_dist
    return float(0.5 * r_dist + 0.5 * r_ang)


def _send_packet(sock: socket.socket, payload: Dict[str, Any]) -> None:
    """Execute `_send_packet`.

    中文说明：
    - 作用：实现 `_send_packet` 功能逻辑。
    - 输入：`sock` (socket.socket)、`payload` (Dict[str, Any])。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    raw = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    """Execute `_recv_exact`.

    中文说明：
    - 作用：实现 `_recv_exact` 功能逻辑。
    - 输入：`sock` (socket.socket)、`nbytes` (int)。
    - 输出：`bytes` 类型结果。
    - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Webots DAT Supervisor closed TCP connection.")
        buf.extend(chunk)
    return bytes(buf)


def _recv_packet(sock: socket.socket) -> Tuple[Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]:
    """Receive JSON header followed by optional raw float32 RGB & Depth binary blobs.

    中文说明：
    - 作用：实现 `_recv_packet` 功能逻辑。
    - 输入：`sock` (socket.socket)。
    - 输出：`Tuple[Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    hdr_len = struct.unpack("!I", _recv_exact(sock, 4))[0]
    header = json.loads(_recv_exact(sock, hdr_len).decode("utf-8"))

    rgb_arr: Optional[np.ndarray] = None
    depth_arr: Optional[np.ndarray] = None
    if header.get("rgb_bytes", 0) > 0:
        h, w = int(header["img_height"]), int(header["img_width"])
        raw_rgb = _recv_exact(sock, int(header["rgb_bytes"]))
        rgb_arr = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
        rgb_arr = np.transpose(rgb_arr, (2, 0, 1))  # [3, H, W]
    if header.get("depth_bytes", 0) > 0:
        h, w = int(header["img_height"]), int(header["img_width"])
        raw_depth = _recv_exact(sock, int(header["depth_bytes"]))
        depth_arr = np.frombuffer(raw_depth, dtype=np.float32).reshape(1, h, w).copy()

    return header, rgb_arr, depth_arr


class WebotsDATTrackingEnv(BaseTrackingEnv):
    """DAT-inspired Webots active tracking environment.

            Supports:
            - `mode="tcp"`: Connects to the live Webots Supervisor controller
              (`sim/webots/controllers/topobelief_dat_supervisor/topobelief_dat_supervisor.py`).
            - `mode="mock"`: Deterministic in-process mirror of the DAT Webots world with
              moving distractors, obstacle primitives, and analytical LOS clearance.

    中文说明：
    - 作用：`WebotsDATTrackingEnv` 核心模块类（继承自 `BaseTrackingEnv`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_connect`、`current_scenario`、`current_obstacles`、`distractor_positions`、`last_dat_reward`、`_build_obstacle_primitives` 等。
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5556,
        mode: str = "tcp",
        num_distractors: int = 2,
        history_len: int = 4,
        img_height: int = 128,
        img_width: int = 128,
        dt: float = 0.08,
        episode_steps: int = 100,
        max_depth: float = 20.0,
        collision_radius: float = 0.35,
        occluded_threshold: float = 0.05,
        scenario_types: Sequence[str] = SCENARIO_TYPES,
        use_safety_filter: bool = True,
        socket_timeout_s: float = 15.0,
        device: str = "cpu",
    ) -> None:
        self.host = host
        self.port = port
        self.mode = mode.lower()
        self.num_distractors = num_distractors
        self.history_len = history_len
        self.img_height = img_height
        self.img_width = img_width
        self.dt = dt
        self.episode_steps = episode_steps
        self.max_depth = max_depth
        self.collision_radius = collision_radius
        self.occluded_threshold = occluded_threshold
        self.scenario_types = tuple(scenario_types)
        self.use_safety_filter = use_safety_filter
        self.socket_timeout_s = socket_timeout_s
        self.device = torch.device(device)

        self.K_np = np.array(
            [
                [float(img_width), 0.0, img_width / 2.0],
                [0.0, float(img_width), img_height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.K_t = torch.from_numpy(self.K_np).unsqueeze(0).to(self.device)
        self.safety_exec = DeterministicSafetyExecutor(safety_margin=collision_radius + 0.10)
        self.reward_cfg = DATRewardConfig()

        self._sock: Optional[socket.socket] = None

        self._step_idx = 0
        self._scenario: Optional[ScenarioSpec] = None
        self._obstacles: Optional[ObstaclePrimitives] = None
        self._p_obs: Optional[np.ndarray] = None
        self._v_obs: Optional[np.ndarray] = None
        self._p_tgt: Optional[np.ndarray] = None
        self._v_tgt: Optional[np.ndarray] = None
        self._distractor_positions: np.ndarray = np.zeros((num_distractors, 3), dtype=np.float32)
        self._last_dat_reward: float = 0.0
        self._bufs: Optional[Tuple[deque, ...]] = None

    def _connect(self) -> None:
        """Execute `_connect`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv._connect` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.socket_timeout_s)
        try:
            sock.connect((self.host, self.port))
        except OSError as exc:
            sock.close()
            raise ConnectionError(
                f"Failed to connect to Webots DAT Supervisor at {self.host}:{self.port} ({exc}). "
                "Start sim/webots/worlds/topobelief_dat_urban.wbt first, or run offline with "
                "`eval.env_type=synthetic` or `eval.webots_dat.mode=mock`."
            ) from exc
        self._sock = sock

    @property
    def current_scenario(self) -> Optional[ScenarioSpec]:
        """Execute `current_scenario`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv.current_scenario` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[ScenarioSpec]` 类型结果。
        - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        return self._scenario

    @property
    def current_obstacles(self) -> Optional[ObstaclePrimitives]:
        """Execute `current_obstacles`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv.current_obstacles` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[ObstaclePrimitives]` 类型结果。
        - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        return self._obstacles

    @property
    def distractor_positions(self) -> np.ndarray:
        """Execute `distractor_positions`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv.distractor_positions` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`np.ndarray` 类型结果。
        - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        return self._distractor_positions

    @property
    def last_dat_reward(self) -> float:
        """Execute `last_dat_reward`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv.last_dat_reward` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`float` 类型结果。
        - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        return self._last_dat_reward

    def _build_obstacle_primitives(self, boxes: np.ndarray, cylinders: np.ndarray) -> ObstaclePrimitives:
        """Execute `_build_obstacle_primitives`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv._build_obstacle_primitives` 功能逻辑。
        - 输入：`boxes` (np.ndarray)、`cylinders` (np.ndarray)。
        - 输出：`ObstaclePrimitives` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        if len(boxes) > 0:
            b_arr = np.asarray(boxes, dtype=np.float32)
            if b_arr.shape[-1] == 6:
                b_arr = np.concatenate([b_arr, np.zeros((len(b_arr), 1), dtype=np.float32)], axis=-1)
            boxes_t = torch.from_numpy(b_arr).unsqueeze(0).to(self.device)
            box_valid = torch.ones(1, len(b_arr), dtype=torch.bool, device=self.device)
        else:
            boxes_t = torch.zeros(1, 1, 7, dtype=torch.float32, device=self.device)
            box_valid = torch.zeros(1, 1, dtype=torch.bool, device=self.device)

        if len(cylinders) > 0:
            c_arr = np.asarray(cylinders, dtype=np.float32).reshape(-1, 5)
            cyls_t = torch.from_numpy(c_arr).unsqueeze(0).to(self.device)
            cyl_valid = torch.ones(1, len(c_arr), dtype=torch.bool, device=self.device)
        else:
            cyls_t = torch.zeros(1, 1, 5, dtype=torch.float32, device=self.device)
            cyl_valid = torch.zeros(1, 1, dtype=torch.bool, device=self.device)

        return ObstaclePrimitives(
            boxes=boxes_t,
            box_valid=box_valid,
            cylinders=cyls_t,
            cyl_valid=cyl_valid,
        )

    def _update_mock_distractors(self, t_sec: float, seed_val: int) -> None:
        """Execute `_update_mock_distractors`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv._update_mock_distractors` 功能逻辑。
        - 输入：`t_sec` (float)、`seed_val` (int)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        if self._p_tgt is None or self.num_distractors <= 0:
            return
        pos = []
        for idx in range(self.num_distractors):
            phase = 0.7 * idx + 0.13 * seed_val
            # DAT distractors weave across the target's lateral corridor
            offset = np.array(
                [
                    1.2 * math.cos(0.45 * t_sec + phase),
                    2.0 * math.sin(0.65 * t_sec + phase),
                    0.0,
                ],
                dtype=np.float32,
            )
            pos.append(self._p_tgt + offset)
        self._distractor_positions = np.stack(pos, axis=0)

    def _package_observation(
        self,
        rgb_np: np.ndarray,
        depth_np: np.ndarray,
        T_WC_np: np.ndarray,
        p_obs_np: np.ndarray,
        v_obs_np: np.ndarray,
        p_tgt_np: np.ndarray,
        v_tgt_np: np.ndarray,
        yaw: float,
        collided: bool,
        sim_visible: Optional[bool] = None,
    ) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `_package_observation`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv._package_observation` 功能逻辑。
        - 输入：`rgb_np` (np.ndarray)、`depth_np` (np.ndarray)、`T_WC_np` (np.ndarray)、`p_obs_np` (np.ndarray)、`v_obs_np` (np.ndarray)、`p_tgt_np` (np.ndarray) 等共 10 个参数。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
        """
        assert self._obstacles is not None and self._bufs is not None

        p_obs_t = torch.from_numpy(p_obs_np).unsqueeze(0).to(self.device)
        v_obs_t = torch.from_numpy(v_obs_np).unsqueeze(0).to(self.device)
        p_tgt_t = torch.from_numpy(p_tgt_np).unsqueeze(0).to(self.device)
        v_tgt_t = torch.from_numpy(v_tgt_np).unsqueeze(0).to(self.device)

        los_ctrl = torch.stack([p_obs_t, p_tgt_t], dim=1).unsqueeze(1)
        gt_m_val: Optional[float] = None
        if self._obstacles.box_valid.any() or self._obstacles.cyl_valid.any():
            gt_m, _ = compute_curve_min_clearance(los_ctrl, self._obstacles, num_samples=32)
            gt_m_val = float(gt_m.item())
            is_vis = bool(gt_m_val > self.occluded_threshold) if sim_visible is None else bool(sim_visible)
        else:
            is_vis = True if sim_visible is None else bool(sim_visible)

        self._last_dat_reward = compute_dat_tracking_reward(
            p_obs_np, yaw, p_tgt_np, is_vis, collided, self.reward_cfg
        )

        mask_np = (
            project_target_dynamic_mask(p_tgt_np, T_WC_np, self.K_np, self.img_height, self.img_width)
            if is_vis
            else np.zeros((1, self.img_height, self.img_width), dtype=np.float32)
        )
        tgt_state = torch.cat([p_tgt_t[0], v_tgt_t[0], torch.tensor([yaw], device=self.device)], dim=0)
        entry = (
            torch.from_numpy(rgb_np).to(self.device),
            torch.from_numpy(depth_np).to(self.device),
            torch.from_numpy(T_WC_np).to(self.device),
            tgt_state,
            torch.tensor(is_vis, dtype=torch.bool, device=self.device),
            torch.from_numpy(mask_np).to(self.device),
        )
        for buf, item in zip(self._bufs, entry):
            buf.append(item)
            while len(buf) < self.history_len:
                buf.append(item)

        rgb_buf, depth_buf, pose_buf, tgt_buf, valid_buf, mask_buf = self._bufs
        history = ObservationHistory(
            rgb=torch.stack(list(rgb_buf), dim=0).unsqueeze(0),
            depth=torch.stack(list(depth_buf), dim=0).unsqueeze(0),
            cam_poses=torch.stack(list(pose_buf), dim=0).unsqueeze(0),
            cam_intrinsics=self.K_t,
            observer_state=torch.cat(
                [p_obs_t, v_obs_t, torch.tensor([[0.0, 0.0, yaw]], device=self.device)], dim=-1
            ),
            target_hist=torch.stack(list(tgt_buf), dim=0).unsqueeze(0),
            target_valid=torch.stack(list(valid_buf), dim=0).unsqueeze(0),
            dynamic_mask=torch.stack(list(mask_buf), dim=0).unsqueeze(0),
        )
        info = StepInfo(
            is_visible=is_vis,
            collided=collided,
            gt_los_clearance=gt_m_val,
            los_ctrl_pts=los_ctrl,
            done=self._step_idx >= self.episode_steps,
        )
        return history, info

    def reset(
        self, seed: Optional[int] = None, scenario_type: Optional[str] = None
    ) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `reset`.

        中文说明：
        - 作用：重置 `WebotsDATTrackingEnv.` 环境/规划器状态并初始化首帧观测。
        - 输入：`seed` (Optional[int])、`scenario_type` (Optional[str])。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        seed_val = 0 if seed is None else int(seed)
        sc_name = scenario_type or self.scenario_types[seed_val % len(self.scenario_types)]
        self._scenario = build_scenario(sc_name, seed_val)
        self._seed_val = seed_val
        self._step_idx = 0
        self._bufs = tuple(deque(maxlen=self.history_len) for _ in range(6))

        if self.mode == "mock":
            self._obstacles = self._build_obstacle_primitives(self._scenario.boxes, self._scenario.cylinders)
            self._p_obs = self._scenario.init_obs_pos.astype(np.float32).copy()
            self._v_obs = np.zeros(3, dtype=np.float32)
            self._p_tgt = self._scenario.init_tgt_pos.astype(np.float32).copy()
            self._v_tgt = self._scenario.target_velocity_fn(0, self._p_tgt, self.dt).astype(np.float32)
            self._update_mock_distractors(0.0, seed_val)
            T_WC_np, yaw = look_at_camera_pose(self._p_obs, self._p_tgt)
            dist = float(np.linalg.norm(self._p_tgt - self._p_obs))
            depth_np = np.full((1, self.img_height, self.img_width), np.clip(dist, 0.5, self.max_depth), dtype=np.float32)
            rgb_np = np.repeat((1.0 - depth_np / self.max_depth).clip(0.0, 1.0), 3, axis=0)
            return self._package_observation(
                rgb_np, depth_np, T_WC_np, self._p_obs, self._v_obs, self._p_tgt, self._v_tgt, yaw, collided=False
            )

        if self._sock is None:
            self._connect()
        assert self._sock is not None
        _send_packet(
            self._sock,
            {
                "cmd": "reset",
                "seed": seed_val,
                "scenario_type": sc_name,
                "dt": self.dt,
                "boxes": self._scenario.boxes.tolist(),
                "cylinders": self._scenario.cylinders.tolist(),
                "observer_init": self._scenario.init_obs_pos.tolist(),
                "target_init": self._scenario.init_tgt_pos.tolist(),
                "num_distractors": self.num_distractors,
            },
        )
        hdr, rgb_np, depth_np = _recv_packet(self._sock)
        raw_b = np.asarray(hdr.get("boxes", self._scenario.boxes.tolist()), dtype=np.float32)
        boxes = raw_b.reshape(-1, raw_b.shape[-1]) if raw_b.size > 0 else np.zeros((0, 7), dtype=np.float32)
        cyls = np.asarray(hdr.get("cylinders", self._scenario.cylinders.tolist()), dtype=np.float32).reshape(-1, 5)
        self._obstacles = self._build_obstacle_primitives(boxes, cyls)
        self._p_obs = np.asarray(hdr["obs_pos"], dtype=np.float32)
        self._v_obs = np.asarray(hdr["obs_vel"], dtype=np.float32)
        self._p_tgt = np.asarray(hdr["tgt_pos"], dtype=np.float32)
        self._v_tgt = np.asarray(hdr["tgt_vel"], dtype=np.float32)
        if "distractors" in hdr:
            self._distractor_positions = np.asarray(hdr["distractors"], dtype=np.float32)
        T_WC_np = np.asarray(hdr["T_WC"], dtype=np.float32).reshape(4, 4)
        yaw = float(hdr["obs_yaw"])
        if rgb_np is None:
            rgb_np = np.zeros((3, self.img_height, self.img_width), dtype=np.float32)
        if depth_np is None:
            depth_np = np.full((1, self.img_height, self.img_width), self.max_depth, dtype=np.float32)
        return self._package_observation(
            rgb_np,
            depth_np,
            T_WC_np,
            self._p_obs,
            self._v_obs,
            self._p_tgt,
            self._v_tgt,
            yaw,
            collided=bool(hdr.get("collided", False)),
            sim_visible=hdr.get("is_visible", None),
        )

    def step(self, decision: StrategicDecision) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `step`.

        中文说明：
        - 作用：推进 `WebotsDATTrackingEnv.` 单步闭环交互/规划计算并返回新状态。
        - 输入：`decision` (StrategicDecision)。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        assert self._p_obs is not None and self._scenario is not None and self._obstacles is not None
        self._step_idx += 1

        proposed_next = decision.best_trajectory[0, 0].detach().cpu()
        p_cur_t = torch.from_numpy(self._p_obs).unsqueeze(0).to(self.device)
        p_next_t = proposed_next.unsqueeze(0).to(self.device)

        if self.use_safety_filter and (self._obstacles.box_valid.any() or self._obstacles.cyl_valid.any()):
            safe_next_t = self.safety_exec.filter_action(p_cur_t, p_next_t, self._obstacles)
        else:
            safe_next_t = p_next_t

        safe_next_np = safe_next_t[0].detach().cpu().numpy()
        yaw_cmd = float(decision.best_yaw[0, 0].item())
        assert self._p_tgt is not None
        v_tgt_cmd = self._scenario.target_velocity_fn(self._step_idx, self._p_tgt, self.dt)
        p_tgt_cmd = self._p_tgt + v_tgt_cmd * self.dt

        if self.mode == "mock":
            self._v_obs = ((safe_next_np - self._p_obs) / max(self.dt, 1e-3)).astype(np.float32)
            self._p_obs = safe_next_np.astype(np.float32)
            self._p_tgt = p_tgt_cmd.astype(np.float32)
            self._v_tgt = v_tgt_cmd.astype(np.float32)
            self._update_mock_distractors(self._step_idx * self.dt, self._seed_val)
            seg = torch.stack([p_cur_t, safe_next_t], dim=1).unsqueeze(1)
            min_d, _ = compute_curve_min_clearance(seg, self._obstacles, num_samples=16)
            collided = bool(float(min_d.item()) < self.collision_radius)
            T_WC_np, yaw = look_at_camera_pose(self._p_obs, self._p_tgt)
            dist = float(np.linalg.norm(self._p_tgt - self._p_obs))
            depth_np = np.full((1, self.img_height, self.img_width), np.clip(dist, 0.5, self.max_depth), dtype=np.float32)
            rgb_np = np.repeat((1.0 - depth_np / self.max_depth).clip(0.0, 1.0), 3, axis=0)
            return self._package_observation(
                rgb_np, depth_np, T_WC_np, self._p_obs, self._v_obs, self._p_tgt, self._v_tgt, yaw, collided=collided
            )

        assert self._sock is not None
        _send_packet(
            self._sock,
            {
                "cmd": "step",
                "target_pos": p_tgt_cmd.tolist(),
                "target_vel": v_tgt_cmd.tolist(),
                "obs_next_pos": safe_next_np.tolist(),
                "obs_yaw": yaw_cmd,
                "dt": self.dt,
            },
        )
        hdr, rgb_np, depth_np = _recv_packet(self._sock)
        self._p_obs = np.asarray(hdr["obs_pos"], dtype=np.float32)
        self._v_obs = np.asarray(hdr["obs_vel"], dtype=np.float32)
        self._p_tgt = np.asarray(hdr["tgt_pos"], dtype=np.float32)
        self._v_tgt = np.asarray(hdr["tgt_vel"], dtype=np.float32)
        if "distractors" in hdr:
            self._distractor_positions = np.asarray(hdr["distractors"], dtype=np.float32)
        T_WC_np = np.asarray(hdr["T_WC"], dtype=np.float32).reshape(4, 4)
        yaw = float(hdr["obs_yaw"])
        if rgb_np is None:
            rgb_np = np.zeros((3, self.img_height, self.img_width), dtype=np.float32)
        if depth_np is None:
            depth_np = np.full((1, self.img_height, self.img_width), self.max_depth, dtype=np.float32)
        return self._package_observation(
            rgb_np,
            depth_np,
            T_WC_np,
            self._p_obs,
            self._v_obs,
            self._p_tgt,
            self._v_tgt,
            yaw,
            collided=bool(hdr.get("collided", False)),
            sim_visible=hdr.get("is_visible", None),
        )

    def close(self) -> None:
        """Execute `close`.

        中文说明：
        - 作用：实现 `WebotsDATTrackingEnv.close` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        if self._sock is not None:
            try:
                _send_packet(self._sock, {"cmd": "close"})
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
