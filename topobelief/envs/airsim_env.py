"""Microsoft AirSim / Colosseum 6-DoF active tracking environment adapter.

Conforms to BaseTrackingEnv so TopoBelief can run both offline Stage 0 episode
collection (scripts/collect_data.py) and online closed-loop evaluation
(scripts/eval_closed_loop.py) directly inside Unreal Engine / AirSim, with a
deterministic mock_mode fallback for CI and headless verification.

AirSim 主动跟踪仿真环境封装，实现 NED↔ENU 坐标转换、障碍物映射与离线 Mock 模式。
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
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

try:
    import airsim  # type: ignore

    HAS_AIRSIM = True
except ImportError:
    airsim = None
    HAS_AIRSIM = False


# ---------------------------------------------------------------------------
# Coordinate Frame Utilities: AirSim NED (X-N, Y-E, Z-D) <-> TopoBelief ENU (X-E, Y-N, Z-U)
# ---------------------------------------------------------------------------


def ned_to_enu_pos(p_ned: np.ndarray) -> np.ndarray:
    """Convert AirSim NED position [x_n, y_e, z_d] to TopoBelief ENU [x_e, y_n, z_u].

    中文说明：
    - 作用：实现 `ned_to_enu_pos` 功能逻辑。
    - 输入：`p_ned` (np.ndarray)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    p = np.asarray(p_ned, dtype=np.float32)
    return np.array([p[1], p[0], -p[2]], dtype=np.float32)


def enu_to_ned_pos(p_enu: np.ndarray) -> np.ndarray:
    """Convert TopoBelief ENU position [x_e, y_n, z_u] to AirSim NED [x_n, y_e, z_d].

    中文说明：
    - 作用：实现 `enu_to_ned_pos` 功能逻辑。
    - 输入：`p_enu` (np.ndarray)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    p = np.asarray(p_enu, dtype=np.float32)
    return np.array([p[1], p[0], -p[2]], dtype=np.float32)


def ned_quat_to_enu_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Convert AirSim NED quaternion (w, x, y, z) to 3x3 rotation matrix in ENU world frame.

    中文说明：
    - 作用：实现 `ned_quat_to_enu_rot` 功能逻辑。
    - 输入：`w` (float)、`x` (float)、`y` (float)、`z` (float)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    # Standard quaternion -> R_ned_body
    n = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / n, x / n, y / n, z / n
    R_ned = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    # NED <-> ENU permutation matrix P (orthogonal, P = P^T)
    P = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    return P @ R_ned @ P.T


def airsim_pose_to_T_WC(pos_ned: np.ndarray, quat_wxyz: Tuple[float, float, float, float]) -> np.ndarray:
    """Convert AirSim camera pose (NED) to 4x4 T_WC in ENU with OpenCV optical axes (+Z fwd, +X right, +Y down).

    中文说明：
    - 作用：实现 `airsim_pose_to_T_WC` 功能逻辑。
    - 输入：`pos_ned` (np.ndarray)、`quat_wxyz` (Tuple[float, float, float, float])。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    R_enu_body = ned_quat_to_enu_rot(*quat_wxyz)
    # Body FRD (after ENU basis transform: +X body fwd, +Y body left, +Z body up) -> OpenCV optical (+Z fwd, +X right, +Y down)
    R_body_cam = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    T_WC = np.eye(4, dtype=np.float32)
    T_WC[:3, :3] = R_enu_body @ R_body_cam
    T_WC[:3, 3] = ned_to_enu_pos(pos_ned)
    return T_WC


def _compute_intrinsics(img_width: int, img_height: int, fov_deg: float = 90.0) -> np.ndarray:
    """Execute `_compute_intrinsics`.

    中文说明：
    - 作用：实现 `_compute_intrinsics` 功能逻辑。
    - 输入：`img_width` (int)、`img_height` (int)、`fov_deg` (float)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    fx = (img_width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx
    return np.array(
        [
            [fx, 0.0, img_width / 2.0],
            [0.0, fy, img_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _resize_bilinear_np(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Pure-PyTorch resize helper avoiding OpenCV dependency.

    中文说明：
    - 作用：实现 `_resize_bilinear_np` 功能逻辑。
    - 输入：`img` (np.ndarray)、`target_h` (int)、`target_w` (int)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    t = torch.from_numpy(img).float()
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0)
        out = torch.nn.functional.interpolate(t, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return out[0, 0].numpy()
    # [C, H, W]
    t = t.unsqueeze(0)
    out = torch.nn.functional.interpolate(t, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return out[0].numpy()


class AirSimTrackingEnv(BaseTrackingEnv):
    """6-DoF active aerial tracking environment backed by Microsoft AirSim / Colosseum.

            Features:
            - Exact NED <-> ENU coordinate & OpenCV optical camera frame conversion.
            - Synchronized RGB + DepthPerspective + optional Segmentation dynamic target mask.
            - Target tracking via Unreal actor name (`target_object_name`), second multirotor
              (`target_vehicle_name`), or kinematic scenario waypoint driver.
            - Automatic obstacle primitive extraction from scene JSON/scenario or Unreal mesh names
              so analytical GT LOS clearance & Stage 1 Privileged Teacher labels remain available.
            - `mock_mode=True` enables full API verification without a running Unreal Engine instance.

    中文说明：
    - 作用：`AirSimTrackingEnv` 核心模块类（继承自 `BaseTrackingEnv`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`current_scenario`、`current_obstacles`、`_load_obstacles_from_json`、`_extract_unreal_obstacles`、`_build_obstacle_primitives`、`_fetch_live_sensors` 等。
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 41451,
        vehicle_name: str = "Drone1",
        camera_name: str = "front_center",
        target_object_name: str = "TargetAgent",
        target_vehicle_name: Optional[str] = None,
        target_segmentation_id: Optional[int] = None,
        obstacle_map_path: Optional[str] = None,
        fov_deg: float = 90.0,
        history_len: int = 4,
        img_height: int = 128,
        img_width: int = 128,
        dt: float = 0.1,
        episode_steps: int = 120,
        max_depth: float = 20.0,
        collision_radius: float = 0.35,
        occluded_threshold: float = 0.05,
        scenario_types: Sequence[str] = SCENARIO_TYPES,
        use_safety_filter: bool = True,
        mock_mode: bool = False,
        device: str = "cpu",
    ) -> None:
        self.host = host
        self.port = port
        self.vehicle_name = vehicle_name
        self.camera_name = camera_name
        self.target_object_name = target_object_name
        self.target_vehicle_name = target_vehicle_name
        self.target_segmentation_id = target_segmentation_id
        self.obstacle_map_path = obstacle_map_path
        self.fov_deg = fov_deg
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
        self.mock_mode = mock_mode
        self.device = torch.device(device)

        self.K_np = _compute_intrinsics(img_width, img_height, fov_deg)
        self.K_t = torch.from_numpy(self.K_np).unsqueeze(0).to(self.device)
        self.safety_exec = DeterministicSafetyExecutor(safety_margin=collision_radius + 0.10)

        self.client: Any = None
        if not self.mock_mode:
            if not HAS_AIRSIM:
                raise RuntimeError(
                    "Python package 'airsim' is not installed. Install via `pip install airsim` "
                    "(or Colosseum client), or set mock_mode=True for offline testing."
                )
            self.client = airsim.MultirotorClient(ip=self.host, port=self.port)
            self.client.confirmConnection()
            self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
            self.client.armDisarm(True, vehicle_name=self.vehicle_name)

        self._step_idx = 0
        self._scenario: Optional[ScenarioSpec] = None
        self._obstacles: Optional[ObstaclePrimitives] = None
        self._p_obs: Optional[np.ndarray] = None
        self._v_obs: Optional[np.ndarray] = None
        self._p_tgt: Optional[np.ndarray] = None
        self._v_tgt: Optional[np.ndarray] = None
        self._bufs: Optional[Tuple[deque, ...]] = None

    @property
    def current_scenario(self) -> Optional[ScenarioSpec]:
        """Execute `current_scenario`.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv.current_scenario` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[ScenarioSpec]` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        return self._scenario

    @property
    def current_obstacles(self) -> Optional[ObstaclePrimitives]:
        """Execute `current_obstacles`.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv.current_obstacles` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[ObstaclePrimitives]` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        return self._obstacles

    def _load_obstacles_from_json(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Execute `_load_obstacles_from_json`.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv._load_obstacles_from_json` 功能逻辑。
        - 输入：`path` (str)。
        - 输出：`Tuple[np.ndarray, np.ndarray]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_boxes = np.asarray(data.get("boxes", np.zeros((0, 7))), dtype=np.float32)
        if raw_boxes.size == 0:
            boxes = np.zeros((0, 7), dtype=np.float32)
        elif raw_boxes.ndim == 2 and raw_boxes.shape[1] == 6:
            boxes = np.concatenate([raw_boxes, np.zeros((len(raw_boxes), 1), dtype=np.float32)], axis=1)
        else:
            boxes = raw_boxes.reshape(-1, 7)
        cylinders = np.asarray(data.get("cylinders", np.zeros((0, 5))), dtype=np.float32).reshape(-1, 5)
        return boxes, cylinders

    def _extract_unreal_obstacles(self) -> Tuple[np.ndarray, np.ndarray]:
        """Query Unreal scene objects matching 'ObsBox*' / 'ObsCyl*' prefixes when live.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv._extract_unreal_obstacles` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Tuple[np.ndarray, np.ndarray]` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        boxes_list: List[List[float]] = []
        cyl_list: List[List[float]] = []
        if self.client is None:
            return np.zeros((0, 7), dtype=np.float32), np.zeros((0, 5), dtype=np.float32)

        try:
            for name in self.client.simListSceneObjects("ObsBox.*"):
                pose = self.client.simGetObjectPose(name)
                scale = self.client.simGetObjectScale(name)
                if math.isnan(pose.position.x_val):
                    continue
                c = ned_to_enu_pos(np.array([pose.position.x_val, pose.position.y_val, pose.position.z_val]))
                # Unreal default 1m cube half-extents = 0.5 * scale
                hx, hy, hz = max(abs(scale.y_val) * 0.5, 0.2), max(abs(scale.x_val) * 0.5, 0.2), max(abs(scale.z_val) * 0.5, 0.2)
                boxes_list.append([float(c[0]), float(c[1]), float(c[2]), float(hx), float(hy), float(hz), 0.0])
            for name in self.client.simListSceneObjects("ObsCyl.*"):
                pose = self.client.simGetObjectPose(name)
                scale = self.client.simGetObjectScale(name)
                if math.isnan(pose.position.x_val):
                    continue
                c = ned_to_enu_pos(np.array([pose.position.x_val, pose.position.y_val, pose.position.z_val]))
                rad = max(0.5 * max(abs(scale.x_val), abs(scale.y_val)), 0.2)
                hz = max(abs(scale.z_val) * 0.5, 0.5)
                cyl_list.append([float(c[0]), float(c[1]), float(c[2]), float(rad), float(hz)])
        except Exception:
            pass

        boxes = np.asarray(boxes_list, dtype=np.float32).reshape(-1, 7) if boxes_list else np.zeros((0, 7), dtype=np.float32)
        cyls = np.asarray(cyl_list, dtype=np.float32).reshape(-1, 5) if cyl_list else np.zeros((0, 5), dtype=np.float32)
        return boxes, cyls

    def _build_obstacle_primitives(self, boxes: np.ndarray, cylinders: np.ndarray) -> ObstaclePrimitives:
        """Execute `_build_obstacle_primitives`.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv._build_obstacle_primitives` 功能逻辑。
        - 输入：`boxes` (np.ndarray)、`cylinders` (np.ndarray)。
        - 输出：`ObstaclePrimitives` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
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

    def _fetch_live_sensors(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, Optional[np.ndarray]]:
        """Query AirSim RPC for RGB, Depth, Drone State, Target State, Collision, and Seg Mask.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv._fetch_live_sensors` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, Optional[np.ndarray]]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        assert self.client is not None and airsim is not None

        requests = [
            airsim.ImageRequest(self.camera_name, airsim.ImageType.Scene, False, False),
            airsim.ImageRequest(self.camera_name, airsim.ImageType.DepthPerspective, True, False),
        ]
        if self.target_segmentation_id is not None:
            requests.append(
                airsim.ImageRequest(self.camera_name, airsim.ImageType.Segmentation, False, False)
            )

        responses = self.client.simGetImages(requests, vehicle_name=self.vehicle_name)
        rgb_resp, depth_resp = responses[0], responses[1]

        # Decode BGR/RGB uint8 -> float32 [3, H, W] in [0, 1]
        raw_rgb = np.frombuffer(rgb_resp.image_data_uint8, dtype=np.uint8)
        raw_rgb = raw_rgb.reshape(rgb_resp.height, rgb_resp.width, 3)[:, :, ::-1]  # BGR -> RGB
        rgb_chw = np.transpose(raw_rgb.astype(np.float32) / 255.0, (2, 0, 1))
        if rgb_resp.height != self.img_height or rgb_resp.width != self.img_width:
            rgb_chw = _resize_bilinear_np(rgb_chw, self.img_height, self.img_width)

        # Decode float32 depth -> [1, H, W] clipped to [0, max_depth]
        raw_depth = np.asarray(depth_resp.image_data_float, dtype=np.float32).reshape(
            depth_resp.height, depth_resp.width
        )
        raw_depth = np.clip(np.nan_to_num(raw_depth, nan=self.max_depth, posinf=self.max_depth), 0.0, self.max_depth)
        if depth_resp.height != self.img_height or depth_resp.width != self.img_width:
            raw_depth = _resize_bilinear_np(raw_depth, self.img_height, self.img_width)
        depth_chw = raw_depth[None, :, :]

        # Optional segmentation mask
        seg_mask: Optional[np.ndarray] = None
        if self.target_segmentation_id is not None and len(responses) > 2:
            seg_resp = responses[2]
            seg_img = np.frombuffer(seg_resp.image_data_uint8, dtype=np.uint8).reshape(
                seg_resp.height, seg_resp.width, 3
            )
            # Match red channel or grayscale ID against configured segmentation ID
            mask_2d = (seg_img[:, :, 0] == self.target_segmentation_id).astype(np.float32)
            if seg_resp.height != self.img_height or seg_resp.width != self.img_width:
                mask_2d = (_resize_bilinear_np(mask_2d, self.img_height, self.img_width) > 0.5).astype(np.float32)
            seg_mask = mask_2d[None, :, :]

        # Drone kinematics
        state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
        kin = state.kinematics_estimated
        p_obs = ned_to_enu_pos(np.array([kin.position.x_val, kin.position.y_val, kin.position.z_val]))
        v_obs = ned_to_enu_pos(np.array([kin.linear_velocity.x_val, kin.linear_velocity.y_val, kin.linear_velocity.z_val]))

        cam_pos_ned = np.array(
            [rgb_resp.camera_position.x_val, rgb_resp.camera_position.y_val, rgb_resp.camera_position.z_val],
            dtype=np.float32,
        )
        cam_quat = (
            float(rgb_resp.camera_orientation.w_val),
            float(rgb_resp.camera_orientation.x_val),
            float(rgb_resp.camera_orientation.y_val),
            float(rgb_resp.camera_orientation.z_val),
        )
        T_WC = airsim_pose_to_T_WC(cam_pos_ned, cam_quat)

        # Target kinematics
        prev_tgt = self._p_tgt.copy() if self._p_tgt is not None else p_obs + np.array([3.0, 0.0, 0.0], dtype=np.float32)
        if self.target_vehicle_name:
            t_state = self.client.getMultirotorState(vehicle_name=self.target_vehicle_name).kinematics_estimated
            p_tgt = ned_to_enu_pos(np.array([t_state.position.x_val, t_state.position.y_val, t_state.position.z_val]))
            v_tgt = ned_to_enu_pos(np.array([t_state.linear_velocity.x_val, t_state.linear_velocity.y_val, t_state.linear_velocity.z_val]))
        else:
            t_pose = self.client.simGetObjectPose(self.target_object_name)
            if not math.isnan(t_pose.position.x_val):
                p_tgt = ned_to_enu_pos(np.array([t_pose.position.x_val, t_pose.position.y_val, t_pose.position.z_val]))
                v_tgt = (p_tgt - prev_tgt) / max(self.dt, 1e-3)
            elif self._scenario is not None:
                v_tgt = self._scenario.target_velocity_fn(self._step_idx, prev_tgt, self.dt)
                p_tgt = prev_tgt + v_tgt * self.dt
            else:
                p_tgt, v_tgt = prev_tgt, np.zeros(3, dtype=np.float32)

        coll_info = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
        collided = bool(coll_info.has_collided)
        return rgb_chw, depth_chw, T_WC, p_obs, v_obs, p_tgt, v_tgt, collided, seg_mask

    def _observe(self, collided: bool = False) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `_observe`.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv._observe` 功能逻辑。
        - 输入：`collided` (bool)。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
        """
        assert self._obstacles is not None and self._bufs is not None
        if self.mock_mode:
            assert self._p_obs is not None and self._v_obs is not None and self._p_tgt is not None and self._v_tgt is not None
            T_WC_np, yaw = look_at_camera_pose(self._p_obs, self._p_tgt)
            # Lightweight synthetic depth/RGB proxy in mock mode
            dist = float(np.linalg.norm(self._p_tgt - self._p_obs))
            depth_np = np.full((1, self.img_height, self.img_width), np.clip(dist, 0.5, self.max_depth), dtype=np.float32)
            rgb_np = np.repeat((1.0 - depth_np / self.max_depth).clip(0.0, 1.0), 3, axis=0)
            p_obs_np, v_obs_np = self._p_obs, self._v_obs
            p_tgt_np, v_tgt_np = self._p_tgt, self._v_tgt
            seg_mask = None
        else:
            rgb_np, depth_np, T_WC_np, p_obs_np, v_obs_np, p_tgt_np, v_tgt_np, live_coll, seg_mask = self._fetch_live_sensors()
            collided = collided or live_coll
            self._p_obs, self._v_obs = p_obs_np, v_obs_np
            self._p_tgt, self._v_tgt = p_tgt_np, v_tgt_np
            rel = p_tgt_np - p_obs_np
            yaw = float(math.atan2(rel[1], rel[0]))

        p_obs_t = torch.from_numpy(p_obs_np).unsqueeze(0).to(self.device)
        v_obs_t = torch.from_numpy(v_obs_np).unsqueeze(0).to(self.device)
        p_tgt_t = torch.from_numpy(p_tgt_np).unsqueeze(0).to(self.device)
        v_tgt_t = torch.from_numpy(v_tgt_np).unsqueeze(0).to(self.device)

        los_ctrl = torch.stack([p_obs_t, p_tgt_t], dim=1).unsqueeze(1)  # [1, 1, 2, 3]
        gt_m_val: Optional[float] = None
        if self._obstacles.box_valid.any() or self._obstacles.cyl_valid.any():
            gt_m, _ = compute_curve_min_clearance(los_ctrl, self._obstacles, num_samples=32)
            gt_m_val = float(gt_m.item())
            is_vis = bool(gt_m_val > self.occluded_threshold)
        else:
            # Fallback to segmentation mask or depth consistency when no obstacle map is loaded
            if seg_mask is not None:
                is_vis = bool(seg_mask.sum() > 8.0)
            else:
                is_vis = True

        if seg_mask is not None:
            mask_np = seg_mask
        elif is_vis:
            mask_np = project_target_dynamic_mask(p_tgt_np, T_WC_np, self.K_np, self.img_height, self.img_width)
        else:
            mask_np = np.zeros((1, self.img_height, self.img_width), dtype=np.float32)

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
        - 作用：重置 `AirSimTrackingEnv.` 环境/规划器状态并初始化首帧观测。
        - 输入：`seed` (Optional[int])、`scenario_type` (Optional[str])。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        seed_val = 0 if seed is None else int(seed)
        sc_name = scenario_type or self.scenario_types[seed_val % len(self.scenario_types)]
        self._scenario = build_scenario(sc_name, seed_val)
        self._step_idx = 0

        if self.obstacle_map_path is not None and Path(self.obstacle_map_path).exists():
            boxes, cyls = self._load_obstacles_from_json(self.obstacle_map_path)
        elif not self.mock_mode:
            boxes, cyls = self._extract_unreal_obstacles()
            if len(boxes) == 0 and len(cyls) == 0:
                boxes, cyls = self._scenario.boxes, self._scenario.cylinders
        else:
            boxes, cyls = self._scenario.boxes, self._scenario.cylinders

        self._obstacles = self._build_obstacle_primitives(boxes, cyls)
        self._p_obs = self._scenario.init_obs_pos.astype(np.float32).copy()
        self._v_obs = np.zeros(3, dtype=np.float32)
        self._p_tgt = self._scenario.init_tgt_pos.astype(np.float32).copy()
        self._v_tgt = self._scenario.target_velocity_fn(0, self._p_tgt, self.dt).astype(np.float32)

        if not self.mock_mode and self.client is not None and airsim is not None:
            self.client.reset()
            self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
            self.client.armDisarm(True, vehicle_name=self.vehicle_name)
            init_ned = enu_to_ned_pos(self._p_obs)
            self.client.simSetVehiclePose(
                airsim.Pose(
                    airsim.Vector3r(float(init_ned[0]), float(init_ned[1]), float(init_ned[2])),
                    airsim.to_quaternion(0.0, 0.0, 0.0),
                ),
                ignore_collision=True,
                vehicle_name=self.vehicle_name,
            )
            self.client.takeoffAsync(vehicle_name=self.vehicle_name).join()

        self._bufs = tuple(deque(maxlen=self.history_len) for _ in range(6))
        return self._observe(collided=False)

    def step(self, decision: StrategicDecision) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `step`.

        中文说明：
        - 作用：推进 `AirSimTrackingEnv.` 单步闭环交互/规划计算并返回新状态。
        - 输入：`decision` (StrategicDecision)。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        assert (
            self._p_obs is not None
            and self._scenario is not None
            and self._obstacles is not None
        )
        self._step_idx += 1

        proposed_next = decision.best_trajectory[0, 0].detach().cpu()
        p_cur_t = torch.from_numpy(self._p_obs).unsqueeze(0).to(self.device)
        p_next_t = proposed_next.unsqueeze(0).to(self.device)

        if self.use_safety_filter and (self._obstacles.box_valid.any() or self._obstacles.cyl_valid.any()):
            safe_next_t = self.safety_exec.filter_action(p_cur_t, p_next_t, self._obstacles)
        else:
            safe_next_t = p_next_t

        safe_next_np = safe_next_t[0].detach().cpu().numpy()
        vel_enu = (safe_next_np - self._p_obs) / max(self.dt, 1e-3)
        yaw_rad = float(decision.best_yaw[0, 0].item())

        if self.mock_mode:
            self._v_obs = vel_enu.astype(np.float32)
            self._p_obs = safe_next_np.astype(np.float32)
            assert self._p_tgt is not None
            v_tgt = self._scenario.target_velocity_fn(self._step_idx, self._p_tgt, self.dt)
            p_tgt = self._p_tgt + v_tgt * self.dt
            self._p_tgt = p_tgt.astype(np.float32)
            self._v_tgt = v_tgt.astype(np.float32)
            # Analytical collision check in mock mode
            seg = torch.stack([p_cur_t, safe_next_t], dim=1).unsqueeze(1)
            min_d, _ = compute_curve_min_clearance(seg, self._obstacles, num_samples=16)
            collided = bool(float(min_d.item()) < self.collision_radius)
        else:
            assert self.client is not None and airsim is not None
            vel_ned = enu_to_ned_pos(vel_enu)
            # AirSim yaw is clockwise from North in degrees; ENU yaw is CCW from East
            yaw_ned_deg = math.degrees(math.pi / 2.0 - yaw_rad)
            z_ned = float(-safe_next_np[2])
            self.client.moveByVelocityZAsync(
                vx=float(vel_ned[0]),
                vy=float(vel_ned[1]),
                z=z_ned,
                duration=float(self.dt),
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=yaw_ned_deg),
                vehicle_name=self.vehicle_name,
            ).join()
            # Optionally advance kinematic Unreal target actor if not using a second drone
            if self.target_vehicle_name is None:
                assert self._p_tgt is not None
                v_tgt_next = self._scenario.target_velocity_fn(self._step_idx, self._p_tgt, self.dt)
                p_tgt_next = self._p_tgt + v_tgt_next * self.dt
                t_ned = enu_to_ned_pos(p_tgt_next)
                try:
                    self.client.simSetObjectPose(
                        self.target_object_name,
                        airsim.Pose(
                            airsim.Vector3r(float(t_ned[0]), float(t_ned[1]), float(t_ned[2])),
                            airsim.to_quaternion(0.0, 0.0, 0.0),
                        ),
                        teleport=True,
                    )
                except Exception:
                    pass
            collided = False

        return self._observe(collided=collided)

    def close(self) -> None:
        """Execute `close`.

        中文说明：
        - 作用：实现 `AirSimTrackingEnv.close` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        if not self.mock_mode and self.client is not None:
            try:
                self.client.armDisarm(False, vehicle_name=self.vehicle_name)
                self.client.enableApiControl(False, vehicle_name=self.vehicle_name)
            except Exception:
                pass
