"""Unified Pure-RGB closed-loop tracking environments for real simulators (AirSim, Webots DAT, Elastic-Tracker ROS).

真实仿真闭环主动跟踪环境统一导出（AirSim、Webots DAT、Elastic-Tracker ROS 及官方基线 Gym 适配器）。
"""

from topobelief.envs.airsim_env import AirSimTrackingEnv
from topobelief.envs.base import BaseTrackingEnv, DeterministicSafetyExecutor, StepInfo
from topobelief.envs.elastic_ros_env import ElasticTrackerROSEnv
from topobelief.envs.gym_wrapper import TopoBeliefGymEnv
from topobelief.envs.webots_dat_env import (
    DATRewardConfig,
    WebotsDATTrackingEnv,
    compute_dat_tracking_reward,
)

__all__ = [
    "BaseTrackingEnv",
    "DeterministicSafetyExecutor",
    "StepInfo",
    "ElasticTrackerROSEnv",
    "AirSimTrackingEnv",
    "WebotsDATTrackingEnv",
    "TopoBeliefGymEnv",
    "DATRewardConfig",
    "compute_dat_tracking_reward",
]
