"""Lightweight ROS node interfacing TopoBelief with Elastic-Tracker deterministic safety executor.

Supports configurable topic remapping via ROS private parameters (~rgb_topic, ~depth_topic,
~camera_info_topic, ~odom_topic, ~target_topic, ~goal_topic, ~traj_topic), automatic CameraInfo
intrinsics updates, BGR8/RGB8 & 32FC1/16UC1 image decoding with NaN/Inf depth sanitization,
and dual PoseStamped + nav_msgs/Path strategic command publication.

20–30 Hz ROS1 在线跟踪节点，订阅传感器话题并向 Elastic-Tracker C++ 安全桥接发布策略轨迹。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
from topobelief.ros_bridge.msg_converter import (
    HistoryRingBuffer,
    odom_to_se3,
    quat_to_euler,
    strategic_goal_to_dict,
    strategic_traj_to_waypoints,
)

try:
    import rospy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry, Path as NavPath
    from sensor_msgs.msg import CameraInfo, Image

    HAS_ROSPY = True
except ImportError:  # pragma: no cover
    HAS_ROSPY = False


class TopoBeliefROSNode:
    """20-30 Hz ROS1 node bridging Python TopoBelief with C++ Elastic-Tracker.

    中文说明：
    - 作用：`TopoBeliefROSNode` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_cb_cam_info`、`_cb_rgb`、`_cb_depth`、`_cb_drone_odom`、`_cb_target_odom`、`_make_pose_stamped` 等。
    """

    def __init__(
        self,
        pipeline: Optional[TopoBeliefOnlinePipeline],
        cam_intrinsics: np.ndarray,
        history_len: int = 4,
        rate_hz: float = 25.0,
        max_depth: float = 20.0,
        dummy_follow_mode: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.rate_hz = rate_hz
        self.max_depth = max_depth
        self.dummy_follow_mode = dummy_follow_mode
        self.buffer = HistoryRingBuffer(history_len=history_len, cam_intrinsics=cam_intrinsics)

        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_depth: Optional[np.ndarray] = None
        self._latest_cam_pose: Optional[np.ndarray] = None
        self._latest_obs_state: Optional[np.ndarray] = None
        self._latest_target_state: np.ndarray = np.zeros(7, dtype=np.float32)
        self._latest_target_valid: bool = False

        if HAS_ROSPY:
            rospy.init_node("topobelief_strategic_node", anonymous=False)
            rgb_topic = rospy.get_param("~rgb_topic", "/camera/rgb/image_raw")
            depth_topic = rospy.get_param("~depth_topic", "/camera/depth/image_rect_raw")
            cam_info_topic = rospy.get_param("~camera_info_topic", "/camera/depth/camera_info")
            odom_topic = rospy.get_param("~odom_topic", "/drone/odom")
            target_topic = rospy.get_param("~target_topic", "/target/odom_or_det")
            goal_topic = rospy.get_param("~goal_topic", "/topobelief/strategic_goal")
            traj_topic = rospy.get_param("~traj_topic", "/topobelief/strategic_traj")

            self.pub_goal = rospy.Publisher(goal_topic, PoseStamped, queue_size=1)
            self.pub_traj = rospy.Publisher(traj_topic, NavPath, queue_size=1)
            rospy.Subscriber(rgb_topic, Image, self._cb_rgb, queue_size=1, buff_size=2**24)
            rospy.Subscriber(depth_topic, Image, self._cb_depth, queue_size=1, buff_size=2**24)
            rospy.Subscriber(cam_info_topic, CameraInfo, self._cb_cam_info, queue_size=1)
            rospy.Subscriber(odom_topic, Odometry, self._cb_drone_odom, queue_size=1)
            rospy.Subscriber(target_topic, Odometry, self._cb_target_odom, queue_size=1)

    def _cb_cam_info(self, msg) -> None:
        """Execute `_cb_cam_info`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._cb_cam_info` 功能逻辑。
        - 输入：`msg`。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        K = np.asarray(msg.K, dtype=np.float32).reshape(3, 3)
        if K[0, 0] > 0.0 and K[1, 1] > 0.0:
            self.buffer.cam_intrinsics = K

    def _cb_rgb(self, msg) -> None:
        """Execute `_cb_rgb`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._cb_rgb` 功能逻辑。
        - 输入：`msg`。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        enc = str(msg.encoding).lower()
        channels = 4 if enc in ("rgba8", "bgra8") else 3
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, channels)
        if enc in ("bgr8", "bgra8"):
            arr = arr[..., :3][..., ::-1].copy()
        else:
            arr = arr[..., :3]
        self._latest_rgb = np.transpose(arr.astype(np.float32) / 255.0, (2, 0, 1))

    def _cb_depth(self, msg) -> None:
        """Execute `_cb_depth`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._cb_depth` 功能逻辑。
        - 输入：`msg`。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        enc = str(msg.encoding).upper()
        if enc == "32FC1":
            arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        else:
            arr = (
                np.frombuffer(msg.data, dtype=np.uint16)
                .reshape(msg.height, msg.width)
                .astype(np.float32)
                * 1e-3
            )
        # Sanitize NaN/Inf/0 invalid depth pixels from RealSense or local_sensing GPU renderer
        invalid = (~np.isfinite(arr)) | (arr <= 0.01)
        arr[invalid] = self.max_depth
        self._latest_depth = np.clip(arr, 0.05, self.max_depth)[None, :, :]

    def _cb_drone_odom(self, msg) -> None:
        """Execute `_cb_drone_odom`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._cb_drone_odom` 功能逻辑。
        - 输入：`msg`。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        pos = np.array([p.x, p.y, p.z], dtype=np.float32)
        vel = np.array([v.x, v.y, v.z], dtype=np.float32)
        quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float32)
        euler = quat_to_euler(*quat)
        self._latest_cam_pose = odom_to_se3(pos, quat)
        self._latest_obs_state = np.concatenate([pos, vel, euler], axis=0)

    def _cb_target_odom(self, msg) -> None:
        """Execute `_cb_target_odom`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._cb_target_odom` 功能逻辑。
        - 输入：`msg`。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        yaw = quat_to_euler(q.x, q.y, q.z, q.w)[2]
        self._latest_target_state = np.array(
            [p.x, p.y, p.z, v.x, v.y, v.z, yaw], dtype=np.float32
        )
        self._latest_target_valid = True

    @staticmethod
    def _make_pose_stamped(x: float, y: float, z: float, yaw: float, stamp) -> "PoseStamped":
        """Execute `_make_pose_stamped`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._make_pose_stamped` 功能逻辑。
        - 输入：`x` (float)、`y` (float)、`z` (float)、`yaw` (float)、`stamp`。
        - 输出：`'PoseStamped'` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        msg = PoseStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        msg.pose.orientation.z = math.sin(0.5 * yaw)
        msg.pose.orientation.w = math.cos(0.5 * yaw)
        return msg

    def _publish_goal_and_traj(
        self,
        goal: Dict[str, float],
        waypoints: Optional[List[Dict[str, float]]] = None,
    ) -> None:
        """Execute `_publish_goal_and_traj`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode._publish_goal_and_traj` 功能逻辑。
        - 输入：`goal` (Dict[str, float])、`waypoints` (Optional[List[Dict[str, float]]])。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if not HAS_ROSPY:
            return
        stamp = rospy.Time.now()
        self.pub_goal.publish(self._make_pose_stamped(**goal, stamp=stamp))
        if waypoints:
            path_msg = NavPath()
            path_msg.header.stamp = stamp
            path_msg.header.frame_id = "world"
            path_msg.poses = [self._make_pose_stamped(**wp, stamp=stamp) for wp in waypoints]
            self.pub_traj.publish(path_msg)

    def spin_once(self) -> Optional[dict]:
        """Execute `spin_once`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode.spin_once` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[dict]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if (
            self._latest_rgb is None
            or self._latest_depth is None
            or self._latest_cam_pose is None
            or self._latest_obs_state is None
        ):
            return None

        self.buffer.push(
            rgb=self._latest_rgb,
            depth=self._latest_depth,
            cam_pose=self._latest_cam_pose,
            observer_state=self._latest_obs_state,
            target_state=self._latest_target_state,
            target_valid=self._latest_target_valid,
        )

        if self.dummy_follow_mode or self.pipeline is None:
            p_obs = self._latest_obs_state[:3]
            p_tgt = self._latest_target_state[:3]
            rel = p_tgt - p_obs
            goal = {
                "x": float(p_obs[0] + 0.5 * rel[0]),
                "y": float(p_obs[1] + 0.5 * rel[1]),
                "z": float(p_obs[2]),
                "yaw": float(math.atan2(rel[1], rel[0])),
            }
            self._publish_goal_and_traj(goal, [goal])
            return goal

        if not self.buffer.ready:
            return None

        history = self.buffer.to_observation_history()
        decision, _ = self.pipeline.step(history)
        goal = strategic_goal_to_dict(decision)
        waypoints = strategic_traj_to_waypoints(decision)
        self._publish_goal_and_traj(goal, waypoints)
        return goal

    def spin(self) -> None:
        """Execute `spin`.

        中文说明：
        - 作用：实现 `TopoBeliefROSNode.spin` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if not HAS_ROSPY:
            raise RuntimeError("rospy is required to run TopoBeliefROSNode.spin().")
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            self.spin_once()
            rate.sleep()


def main() -> None:  # pragma: no cover
    """CLI entry point for launching the 20-30 Hz TopoBelief ROS1 node.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    import argparse
    from pathlib import Path

    import torch
    from hydra import compose, initialize_config_dir

    import topobelief.models  # noqa: F401 - populate registries
    from topobelief.models.world_model import TopoBeliefWorldModel

    parser = argparse.ArgumentParser(description="TopoBelief 20-30 Hz ROS1 Strategic Node")
    parser.add_argument("--config-dir", type=str, default=str(Path(__file__).resolve().parents[2] / "configs"))
    parser.add_argument("--config-name", type=str, default="config")
    args, unknown = parser.parse_known_args()
    # Filter ROS remapping args (e.g. __name:=..., __log:=...) before Hydra compose
    hydra_overrides = [a for a in unknown if ":=" not in a and not a.startswith("__")]

    with initialize_config_dir(version_base=None, config_dir=str(Path(args.config_dir).resolve())):
        cfg = compose(config_name=args.config_name, overrides=hydra_overrides)

    world_model = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)
    stage2_path = rospy.get_param("~stage2_ckpt", cfg.checkpoints.stage2) if HAS_ROSPY else cfg.checkpoints.stage2
    stage3_path = rospy.get_param("~stage3_ckpt", cfg.checkpoints.stage3) if HAS_ROSPY else cfg.checkpoints.stage3
    if Path(stage2_path).exists():
        ckpt2 = torch.load(stage2_path, map_location="cpu", weights_only=True)
        world_model.jepa.load_state_dict(ckpt2["jepa"])
        world_model.flow.load_state_dict(ckpt2["flow"])
    if Path(stage3_path).exists():
        ckpt3 = torch.load(stage3_path, map_location="cpu", weights_only=True)
        world_model.probe.load_state_dict(ckpt3["probe"])
        calib = ckpt3.get("calibration")
        if calib and hasattr(world_model.planner, "apply_calibration"):
            world_model.planner.apply_calibration(calib["T_temp"], calib["rho_det"])

    pipeline = TopoBeliefOnlinePipeline(
        world_model=world_model,
        num_scenarios=int(cfg.online.num_scenarios),
        ode_steps=int(cfg.online.ode_steps),
        device=str(cfg.device),
    )
    H_img, W_img = int(cfg.data.img_height), int(cfg.data.img_width)
    K_default = np.array(
        [[float(W_img), 0.0, W_img / 2.0], [0.0, float(W_img), H_img / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rate_hz = float(rospy.get_param("~rate_hz", cfg.online.rate_hz)) if HAS_ROSPY else float(cfg.online.rate_hz)
    node = TopoBeliefROSNode(
        pipeline=pipeline,
        cam_intrinsics=K_default,
        history_len=int(cfg.data.history_len),
        rate_hz=rate_hz,
    )
    node.spin()


if __name__ == "__main__":
    main()
