"""Analytical multi-archetype 3D tracking environment for offline data collection & closed-loop eval.

内置球体追踪（Sphere-Traced）RGB-D 合成仿真环境，零外部进程依赖且支持 CPU 快速验证。
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from topobelief.core.geometry import (
    compute_curve_min_clearance,
    render_depth_sphere_tracing,
    scene_sdf,
)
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


class SyntheticBifurcationEnv(BaseTrackingEnv):
    """Multi-archetype 3D tracking benchmark with sphere-traced RGB-D & deterministic safety filter.

            Supports all 4 topological occlusion archetypes from topobelief.envs.scenarios so both
            offline dataset generation and closed-loop evaluation share identical physics and geometry.

    中文说明：
    - 作用：`SyntheticBifurcationEnv` 核心模块类（继承自 `BaseTrackingEnv`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`current_scenario`、`current_obstacles`、`_observe`、`reset`、`step`。
    """

    def __init__(
        self,
        history_len: int = 4,
        img_height: int = 128,
        img_width: int = 128,
        dt: float = 0.05,
        episode_steps: int = 80,
        collision_radius: float = 0.35,
        occluded_threshold: float = 0.05,
        scenario_types: Sequence[str] = SCENARIO_TYPES,
        use_privileged_safety_filter: bool = True,
        device: str = "cpu",
    ) -> None:
        self.history_len = history_len
        self.img_height = img_height
        self.img_width = img_width
        self.dt = dt
        self.episode_steps = episode_steps
        self.collision_radius = collision_radius
        self.occluded_threshold = occluded_threshold
        self.scenario_types = tuple(scenario_types)
        self.device = torch.device(device)
        self.use_privileged_safety_filter = bool(use_privileged_safety_filter)
        self.safety_exec = DeterministicSafetyExecutor(safety_margin=collision_radius + 0.10)
        self.last_safety_intervened: bool = False
        self._last_yaw: float = 0.0
        self._cmd_yaw: Optional[float] = None

        self.K_np = np.array(
            [
                [float(img_width), 0.0, img_width / 2.0],
                [0.0, float(img_width), img_height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.K_t = torch.from_numpy(self.K_np).unsqueeze(0).to(self.device)

        self._step_idx = 0
        self._scenario: Optional[ScenarioSpec] = None
        self._obstacles: Optional[ObstaclePrimitives] = None
        self._p_obs: Optional[torch.Tensor] = None
        self._v_obs: Optional[torch.Tensor] = None
        self._p_tgt: Optional[torch.Tensor] = None
        self._v_tgt: Optional[torch.Tensor] = None
        self._bufs = None

    @property
    def current_scenario(self) -> Optional[ScenarioSpec]:
        """Execute `current_scenario`.

        中文说明：
        - 作用：实现 `SyntheticBifurcationEnv.current_scenario` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[ScenarioSpec]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        return self._scenario

    @property
    def current_obstacles(self) -> Optional[ObstaclePrimitives]:
        """Execute `current_obstacles`.

        中文说明：
        - 作用：实现 `SyntheticBifurcationEnv.current_obstacles` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Optional[ObstaclePrimitives]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        return self._obstacles

    def _observe(self) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `_observe`.

        中文说明：
        - 作用：实现 `SyntheticBifurcationEnv._observe` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
        """
        assert (
            self._p_obs is not None
            and self._v_obs is not None
            and self._p_tgt is not None
            and self._v_tgt is not None
            and self._obstacles is not None
            and self._bufs is not None
        )
        p_obs_np = self._p_obs[0].detach().cpu().numpy()
        p_tgt_np = self._p_tgt[0].detach().cpu().numpy()

        # Evaluate true geometric LOS visibility FIRST so occluded frames NEVER leak target bearing/position
        los_ctrl = torch.stack([self._p_obs, self._p_tgt], dim=1).unsqueeze(1)  # [1, 1, 2, 3]
        gt_m, _ = compute_curve_min_clearance(los_ctrl, self._obstacles, num_samples=32)
        gt_m_val = float(gt_m.item())
        is_vis = bool(gt_m_val > self.occluded_threshold)

        if is_vis:
            T_WC_np, yaw = look_at_camera_pose(p_obs_np, p_tgt_np)
            self._last_yaw = float(yaw)
        else:
            # Strict zero-leakage under occlusion: orient camera using commanded/last visible yaw only
            yaw = float(self._cmd_yaw if self._cmd_yaw is not None else self._last_yaw)
            look_pt = p_obs_np + np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32) * 3.0
            T_WC_np, yaw = look_at_camera_pose(p_obs_np, look_pt)
        T_WC = torch.from_numpy(T_WC_np).to(self.device)

        depth_frame = render_depth_sphere_tracing(
            T_WC.unsqueeze(0), self.K_t, self._obstacles, self.img_height, self.img_width
        )[0]
        # Shaded RGB proxy encoding depth + subtle horizontal/vertical edge gradient cues
        d_norm = (1.0 - depth_frame / 20.0).clamp(0.0, 1.0)
        gx = torch.zeros_like(d_norm)
        gx[:, :, 1:] = (d_norm[:, :, 1:] - d_norm[:, :, :-1]).abs() * 4.0
        gy = torch.zeros_like(d_norm)
        gy[:, 1:, :] = (d_norm[:, 1:, :] - d_norm[:, :-1, :]).abs() * 4.0
        rgb_frame = torch.cat(
            [d_norm, (0.85 * d_norm + 0.15 * gx).clamp(0.0, 1.0), (0.85 * d_norm + 0.15 * gy).clamp(0.0, 1.0)],
            dim=0,
        )

        mask_np = (
            project_target_dynamic_mask(
                p_tgt_np, T_WC_np, self.K_np, self.img_height, self.img_width
            )
            if is_vis
            else np.zeros((1, self.img_height, self.img_width), dtype=np.float32)
        )
        # Zero out target_hist on occluded frames so NO downstream module can leak occluded GT coords
        if is_vis:
            tgt_state = torch.cat(
                [self._p_tgt[0], self._v_tgt[0], torch.tensor([yaw], device=self.device)], dim=0
            )
        else:
            tgt_state = torch.zeros(7, device=self.device, dtype=self._p_tgt.dtype)

        entry = (
            rgb_frame,
            depth_frame,
            T_WC,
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
                [
                    self._p_obs,
                    self._v_obs,
                    torch.tensor([[0.0, 0.0, yaw]], device=self.device),
                ],
                dim=-1,
            ),
            target_hist=torch.stack(list(tgt_buf), dim=0).unsqueeze(0),
            target_valid=torch.stack(list(valid_buf), dim=0).unsqueeze(0),
            dynamic_mask=torch.stack(list(mask_buf), dim=0).unsqueeze(0),
        )
        collided = bool(
            float(scene_sdf(self._p_obs.unsqueeze(1), self._obstacles).item())
            < self.collision_radius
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
        self,
        seed: Optional[int] = None,
        scenario_type: Optional[str] = None,
    ) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `reset`.

        中文说明：
        - 作用：重置 `SyntheticBifurcationEnv.` 环境/规划器状态并初始化首帧观测。
        - 输入：`seed` (Optional[int])、`scenario_type` (Optional[str])。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        ep_seed = int(seed) if seed is not None else 0
        sc_type = scenario_type or self.scenario_types[ep_seed % len(self.scenario_types)]
        self._scenario = build_scenario(sc_type, seed=ep_seed)
        self._obstacles = self._scenario.to_obstacle_primitives(self.device)
        self._step_idx = 0
        self._p_obs = torch.from_numpy(self._scenario.init_obs_pos).unsqueeze(0).to(self.device)
        self._v_obs = torch.zeros(1, 3, device=self.device)
        self._p_tgt = torch.from_numpy(self._scenario.init_tgt_pos).unsqueeze(0).to(self.device)
        v0 = self._scenario.target_velocity_fn(0, self._scenario.init_tgt_pos, self.dt)
        self._v_tgt = torch.from_numpy(v0).unsqueeze(0).to(self.device)
        self._bufs = tuple(deque(maxlen=self.history_len) for _ in range(6))
        self._cmd_yaw = None
        self.last_safety_intervened = False
        return self._observe()

    def step(self, decision: StrategicDecision) -> Tuple[ObservationHistory, StepInfo]:
        """Execute `step`.

        中文说明：
        - 作用：推进 `SyntheticBifurcationEnv.` 单步闭环交互/规划计算并返回新状态。
        - 输入：`decision` (StrategicDecision)。
        - 输出：`Tuple[ObservationHistory, StepInfo]` 类型结果。
        - 计算方法：在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        assert (
            self._p_obs is not None
            and self._p_tgt is not None
            and self._obstacles is not None
            and self._scenario is not None
        )
        self._step_idx += 1

        p_tgt_np = self._p_tgt[0].detach().cpu().numpy()
        v_tgt_np = self._scenario.target_velocity_fn(self._step_idx, p_tgt_np, self.dt)
        self._v_tgt = torch.from_numpy(v_tgt_np).unsqueeze(0).to(self.device)
        self._p_tgt = self._p_tgt + self._v_tgt * self.dt

        # Track commanded yaw for leak-free camera orientation during occlusion
        if decision.best_yaw is not None and decision.best_yaw.numel() > 0:
            self._cmd_yaw = float(decision.best_yaw[0, 0].item())

        proposed_p = decision.best_trajectory[:, 0, :].to(self.device)
        if self.use_privileged_safety_filter:
            safe_p = self.safety_exec.filter_action(self._p_obs, proposed_p, self._obstacles)
            self.last_safety_intervened = bool(torch.linalg.norm(safe_p - proposed_p).item() > 1e-3)
        else:
            safe_p = proposed_p
            self.last_safety_intervened = False
        self._v_obs = (safe_p - self._p_obs) / self.dt
        self._p_obs = safe_p

        return self._observe()
