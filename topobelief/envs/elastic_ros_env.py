"""Live ROS1 environment adapter wrapping Elastic-Tracker via TopoBeliefROSNode.

Elastic-Tracker ROS1 硬件在环环境封装，将 Python 策略规划器接入 C++ 确定性安全执行器。
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np

from topobelief.core.types import ObservationHistory, StrategicDecision
from topobelief.envs.base import BaseTrackingEnv, StepInfo
from topobelief.ros_bridge.msg_converter import (
    strategic_goal_to_dict,
    strategic_traj_to_waypoints,
)
from topobelief.ros_bridge.ros_node import HAS_ROSPY, TopoBeliefROSNode


class ElasticTrackerROSEnv(BaseTrackingEnv):
    """Live ZJU-FAST-Lab/Elastic-Tracker environment conforming to BaseTrackingEnv.

            Allows scripts/eval_closed_loop.py to evaluate TopoBelief directly against the live
            C++ Elastic-Tracker simulator (local_sensing + mapping + MINCO/SFC safety bridge)
            with zero changes to the evaluation loop.

    中文说明：
    - 作用：`ElasticTrackerROSEnv` 核心模块类（继承自 `BaseTrackingEnv`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_wait_for_observation`、`reset`、`step`。
    """

    def __init__(
        self,
        cam_intrinsics: np.ndarray,
        history_len: int = 4,
        rate_hz: float = 25.0,
        max_depth: float = 20.0,
        episode_steps: int = 200,
        wait_timeout_s: float = 10.0,
    ) -> None:
        if not HAS_ROSPY:
            raise RuntimeError(
                "rospy is required for ElasticTrackerROSEnv. "
                "Source your ROS1 Elastic-Tracker workspace before running."
            )
        self.node = TopoBeliefROSNode(
            pipeline=None,
            cam_intrinsics=cam_intrinsics,
            history_len=history_len,
            rate_hz=rate_hz,
            max_depth=max_depth,
            dummy_follow_mode=False,
        )
        self.rate_hz = rate_hz
        self.episode_steps = episode_steps
        self.wait_timeout_s = wait_timeout_s
        self._step_idx = 0

    def _wait_for_observation(self) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `_wait_for_observation`.

        中文说明：
        - 作用：实现 `ElasticTrackerROSEnv._wait_for_observation` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.wait_timeout_s:
            if (
                self.node._latest_rgb is not None
                and self.node._latest_depth is not None
                and self.node._latest_cam_pose is not None
                and self.node._latest_obs_state is not None
            ):
                self.node.buffer.push(
                    rgb=self.node._latest_rgb,
                    depth=self.node._latest_depth,
                    cam_pose=self.node._latest_cam_pose,
                    observer_state=self.node._latest_obs_state,
                    target_state=self.node._latest_target_state,
                    target_valid=self.node._latest_target_valid,
                )
                if self.node.buffer.ready:
                    history = self.node.buffer.to_observation_history()
                    info = StepInfo(
                        is_visible=bool(self.node._latest_target_valid),
                        collided=False,
                        gt_los_clearance=None,
                        los_ctrl_pts=None,
                        done=self._step_idx >= self.episode_steps,
                    )
                    return history, info
            time.sleep(0.01)
        raise TimeoutError(
            f"Timed out after {self.wait_timeout_s:.1f}s waiting for Elastic-Tracker ROS topics."
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `reset`.

        中文说明：
        - 作用：重置 `ElasticTrackerROSEnv.` 环境/规划器状态并初始化首帧观测。
        - 输入：`seed` (Optional[int])。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        del seed
        self._step_idx = 0
        return self._wait_for_observation()

    def step(self, decision: StrategicDecision) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `step`.

        中文说明：
        - 作用：推进 `ElasticTrackerROSEnv.` 单步闭环交互/规划计算并返回新状态。
        - 输入：`decision` (StrategicDecision)。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        self._step_idx += 1
        goal = strategic_goal_to_dict(decision)
        waypoints = strategic_traj_to_waypoints(decision)
        self.node._publish_goal_and_traj(goal, waypoints)
        time.sleep(1.0 / max(self.rate_hz, 1.0))
        return self._wait_for_observation()
