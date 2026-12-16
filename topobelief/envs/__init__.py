"""Unified closed-loop tracking environments for Synthetic, AirSim, Webots DAT, and Elastic-Tracker ROS.

统一主动跟踪仿真环境子包导出：四类合成场景、AirSim、Webots DAT 与 Elastic-Tracker ROS1。
"""

from topobelief.envs.airsim_env import AirSimTrackingEnv
from topobelief.envs.base import BaseTrackingEnv, DeterministicSafetyExecutor, StepInfo
from topobelief.envs.elastic_ros_env import ElasticTrackerROSEnv
from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
from topobelief.envs.webots_dat_env import DATRewardConfig, WebotsDATTrackingEnv, compute_dat_tracking_reward

__all__ = [
    "BaseTrackingEnv",
    "DeterministicSafetyExecutor",
    "StepInfo",
    "SyntheticBifurcationEnv",
    "ElasticTrackerROSEnv",
    "AirSimTrackingEnv",
    "WebotsDATTrackingEnv",
    "DATRewardConfig",
    "compute_dat_tracking_reward",
]
