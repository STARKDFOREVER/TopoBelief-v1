"""Pure-RGB, Occlusion-Safe Gymnasium Wrapper for Official SOTA Baselines.

Provides a standard Gymnasium `(obs, reward, terminated, truncated, info)` interface
around real simulator environments (`AirSimTrackingEnv`, `WebotsDATTrackingEnv`) so
official upstream implementations (TD-MPC2, Stable-Baselines3 PPO / GC-VAT, TrackVLA++)
can be trained and evaluated under identical Pure-RGB observations and strict occlusion
zero-leakage protocols.

面向官方原型基线（TD-MPC2 / PPO / GC-VAT / TrackVLA++）的纯 RGB、严格遮挡零泄漏 Gymnasium 封装。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from topobelief.core.types import ObservationHistory, StrategicDecision
from topobelief.envs.base import BaseTrackingEnv, StepInfo
from topobelief.envs.webots_dat_env import DATRewardConfig, compute_dat_tracking_reward

try:
    import gymnasium as gym
    from gymnasium import spaces

    HAS_GYMNASIUM = True
except ImportError:
    gym = None
    spaces = None
    HAS_GYMNASIUM = False


def extract_last_valid_target_state(
    history: ObservationHistory,
    fallback_state: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """Strictly filter `history.target_hist` using `history.target_valid` (zero occlusion leakage).

    When the current frame is occluded (`target_valid[0, -1] == False`), returns the most
    recent visible target state from the history window (or `fallback_state` from earlier
    in the episode) instead of reading zeroed-out occluded coordinates.

    Returns:
        last_tgt_state: float32 array of shape [7] -> (x, y, z, vx, vy, vz, yaw)
        is_currently_visible: bool indicating whether the latest frame is visible.
    """
    valid = history.target_valid[0].detach().cpu().numpy().astype(bool)  # [T]
    tgt_hist = history.target_hist[0].detach().cpu().numpy().astype(np.float32)  # [T, 7]
    is_cur_vis = bool(valid[-1])
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) > 0:
        return tgt_hist[int(valid_indices[-1])].copy(), is_cur_vis
    if fallback_state is not None:
        return fallback_state.astype(np.float32).copy(), False
    return np.zeros(7, dtype=np.float32), False


_BaseEnvCls = gym.Env if HAS_GYMNASIUM else object


class TopoBeliefGymEnv(_BaseEnvCls):  # type: ignore[misc]
    """Standard Pure-RGB Gymnasium environment wrapping any live `BaseTrackingEnv`.

    Observation space (Dict):
        - `rgb`: uint8 `[3, H, W]` in `[0, 255]` (Pure RGB, no depth channel)
        - `state`: float32 `[17]` containing:
            - `observer_state` [9]: `(p^O, v^O, euler)`
            - `rel_pos` [3]: `p^T_last_valid - p^O`
            - `tgt_vel` [3]: `v^T_last_valid`
            - `rel_dist` [1]: `||rel_pos||_2`
            - `is_visible` [1]: `1.0` if visible else `0.0`

    Action space (Box):
        - Continuous normalized 3D velocity `[vx, vy, vz]` in `[-1, 1]^3`, scaled by `max_speed`.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        env: BaseTrackingEnv,
        img_height: int = 224,
        img_width: int = 224,
        dt: float = 0.1,
        horizon: int = 12,
        max_speed: float = 3.0,
        reward_cfg: Optional[DATRewardConfig] = None,
    ) -> None:
        super().__init__()
        self.env = env
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.max_speed = float(max_speed)
        self.reward_cfg = reward_cfg or DATRewardConfig()

        self._last_history: Optional[ObservationHistory] = None
        self._last_valid_target: Optional[np.ndarray] = None

        if HAS_GYMNASIUM:
            self.observation_space = spaces.Dict(
                {
                    "rgb": spaces.Box(
                        low=0,
                        high=255,
                        shape=(3, self.img_height, self.img_width),
                        dtype=np.uint8,
                    ),
                    "state": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(17,),
                        dtype=np.float32,
                    ),
                }
            )
            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(3,),
                dtype=np.float32,
            )

    def _build_obs(self, history: ObservationHistory) -> Dict[str, np.ndarray]:
        rgb_f = history.rgb[0, -1].detach().cpu().numpy()  # [3, H, W] in [0, 1]
        rgb_u8 = np.clip(rgb_f * 255.0, 0.0, 255.0).astype(np.uint8)

        obs_state = history.observer_state[0].detach().cpu().numpy().astype(np.float32)  # [9]
        last_tgt, is_vis = extract_last_valid_target_state(history, self._last_valid_target)
        if is_vis or self._last_valid_target is None:
            self._last_valid_target = last_tgt.copy()

        rel_pos = last_tgt[:3] - obs_state[:3]
        tgt_vel = last_tgt[3:6]
        rel_dist = np.array([float(np.linalg.norm(rel_pos))], dtype=np.float32)
        vis_flag = np.array([1.0 if is_vis else 0.0], dtype=np.float32)
        state_vec = np.concatenate([obs_state, rel_pos, tgt_vel, rel_dist, vis_flag], axis=0)
        return {"rgb": rgb_u8, "state": state_vec.astype(np.float32)}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        self._last_valid_target = None
        scenario_type = options.get("scenario_type") if options else None
        if scenario_type is not None:
            history, info = self.env.reset(seed=seed, scenario_type=scenario_type)  # type: ignore[call-arg]
        else:
            history, info = self.env.reset(seed=seed)
        self._last_history = history
        obs = self._build_obs(history)
        return obs, {
            "is_visible": bool(info.is_visible),
            "collided": bool(info.collided),
            "gt_los_clearance": info.gt_los_clearance,
        }

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert self._last_history is not None, "Call reset() before step()."
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(3), -1.0, 1.0)
        vel_cmd = act * self.max_speed

        obs_state = self._last_history.observer_state[0].detach().cpu().numpy().astype(np.float32)
        p_cur = obs_state[:3]
        traj_np = np.stack(
            [p_cur + vel_cmd * (self.dt * (k + 1)) for k in range(self.horizon)],
            axis=0,
        ).astype(np.float32)

        # Face last-valid target position (zero occlusion leakage)
        if self._last_valid_target is not None:
            rel = self._last_valid_target[:3] - p_cur
            yaw = float(math.atan2(rel[1], rel[0]))
        else:
            yaw = float(obs_state[8])

        decision = StrategicDecision(
            best_idx=torch.tensor([0], dtype=torch.long),
            scores=torch.zeros(1, 1, dtype=torch.float32),
            best_trajectory=torch.from_numpy(traj_np).unsqueeze(0),
            best_yaw=torch.full((1, self.horizon), yaw, dtype=torch.float32),
        )
        history, info = self.env.step(decision)
        self._last_history = history
        obs = self._build_obs(history)

        # Compute unified DAT tracking reward
        p_obs_new = history.observer_state[0, :3].detach().cpu().numpy().astype(np.float32)
        p_tgt_ref = (
            self._last_valid_target[:3]
            if self._last_valid_target is not None
            else p_obs_new + np.array([3.0, 0.0, 0.0], dtype=np.float32)
        )
        reward = float(
            getattr(
                self.env,
                "last_dat_reward",
                compute_dat_tracking_reward(
                    p_obs_new, yaw, p_tgt_ref, bool(info.is_visible), bool(info.collided), self.reward_cfg
                ),
            )
        )
        terminated = bool(info.collided)
        truncated = bool(info.done) and not terminated
        return (
            obs,
            reward,
            terminated,
            truncated,
            {
                "is_visible": bool(info.is_visible),
                "collided": bool(info.collided),
                "gt_los_clearance": info.gt_los_clearance,
            },
        )

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()
