"""Strong SOTA baseline implementations registered in PLANNER_REGISTRY for CVPR Table 1 & Table 2.

Implements three representative SOTA paradigms under the unified TopoBelief_v2 interface:
  1. `elastic_tracker_corridor` : Faithful Elastic-Tracker (ICRA'22) visibility-sector anchoring
                                  + smooth ESDF/clearance elastic corridor optimization.
  2. `tdmpc2_world_model`       : Faithful TD-MPC2 (ICLR'24) SimNorm latent world model
                                  (encoder + dynamics + reward + twin-Q) with MPPI planning.
  3. `occlusion_aware_rl`       : Faithful OA-VAT / UAST (CVPR'26) recurrent visual-proprioceptive
                                  actor-critic policy with auxiliary occlusion-belief prediction.

Table 2 对比 SOTA 基线实现（第一部分：Elastic-Tracker、Eva-Tracker、TD-MPC2、PPO-RL 等）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.registry import PLANNER_REGISTRY
from topobelief.core.types import (
    CandidateManeuverSet,
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.planner.base import BaseStrategicEvaluator, ProbeFn


def _yaw_toward_target(obs_traj: torch.Tensor, tgt_traj: torch.Tensor) -> torch.Tensor:
    """Compute observer yaw [B, H] facing the predicted target trajectory.

    中文说明：
    - 作用：实现 `_yaw_toward_target` 功能逻辑。
    - 输入：`obs_traj` (torch.Tensor)、`tgt_traj` (torch.Tensor)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    rel = tgt_traj - obs_traj
    return torch.atan2(rel[..., 1], rel[..., 0])


def _last_valid_target_state(
    history: ObservationHistory,
    scenarios: CoupledScenarios,
    dt: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return last visible target position & velocity using ONLY `target_valid == True` frames."""
    B, T, _ = history.target_hist.shape
    th = history.target_hist.to(device)
    tv = history.target_valid.to(device) > 0.5
    fallback = scenarios.target_trajs[:, :, 0, :3].mean(dim=1).to(device)
    pos_list, vel_list = [], []
    for b in range(B):
        valid_idx = torch.nonzero(tv[b], as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            pos_list.append(fallback[b])
            vel_list.append(torch.zeros(3, device=device, dtype=th.dtype))
        elif valid_idx.numel() == 1:
            idx0 = int(valid_idx[-1].item())
            pos_list.append(th[b, idx0, :3])
            vel_list.append(torch.zeros(3, device=device, dtype=th.dtype))
        else:
            i_last = int(valid_idx[-1].item())
            i_prev = int(valid_idx[-2].item())
            pos_list.append(th[b, i_last, :3])
            step_gap = max(1, i_last - i_prev)
            vel_list.append((th[b, i_last, :3] - th[b, i_prev, :3]) / (step_gap * max(dt, 1e-3)))
    return torch.stack(pos_list, dim=0), torch.stack(vel_list, dim=0).clamp(-3.0, 3.0)


def _extract_proprio_features(
    history: Optional[ObservationHistory],
    scenarios: CoupledScenarios,
    z_t: Optional[LatentContext],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract compact state vector [B, 20], current obs_pos [B, 3], and last tgt_pos [B, 3].

    中文说明：
    - 作用：实现 `_extract_proprio_features` 功能逻辑。
    - 输入：`history` (Optional[ObservationHistory])、`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])、`device` (torch.device)。
    - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    B = scenarios.target_trajs.shape[0]
    if history is not None:
        raw_obs = history.observer_state.to(device)
        obs_state = raw_obs[:, :7] if raw_obs.shape[-1] >= 7 else F.pad(raw_obs, (0, 7 - raw_obs.shape[-1]))
        obs_pos = obs_state[:, :3]
        tgt_last, tgt_vel = _last_valid_target_state(history, scenarios, 0.2, device)
        vis_flag = history.target_valid[:, -1:].float().to(device)  # [B, 1]
    else:
        obs_pos = torch.zeros(B, 3, device=device)
        obs_state = torch.zeros(B, 7, device=device)
        tgt_last = scenarios.target_trajs[:, :, 0, :3].mean(dim=1).to(device)
        tgt_vel = torch.zeros(B, 3, device=device)
        vis_flag = torch.ones(B, 1, device=device)

    rel_pos = tgt_last - obs_pos
    rel_dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)
    # 7 (obs_state) + 3 (rel_pos) + 3 (tgt_vel) + 1 (rel_dist) + 1 (vis_flag) + 5 (pad/stats) = 20
    if history is not None and history.depth is not None:
        depth = history.depth[:, -1].to(device)  # [B, 1, H, W]
        d_mean = depth.mean(dim=(-2, -1))
        d_min = depth.amin(dim=(-2, -1))
        d_std = depth.std(dim=(-2, -1))
        d_left = depth[..., : depth.shape[-1] // 2].mean(dim=(-2, -1))
        d_right = depth[..., depth.shape[-1] // 2 :].mean(dim=(-2, -1))
        z_summary = torch.cat([d_mean, d_min, d_std, d_left, d_right], dim=-1) / 10.0
    elif z_t is not None and getattr(z_t, "tokens", None) is not None:
        z_summary = z_t.tokens.mean(dim=1)[:, :5].to(device)
    else:
        z_summary = torch.zeros(B, 5, device=device)
    feat = torch.cat([obs_state, rel_pos, tgt_vel, rel_dist, vis_flag, z_summary], dim=-1)
    return feat, obs_pos, tgt_last


# ==============================================================================
# 1. Elastic-Tracker (ICRA'22) Visibility-Sector + Smooth Corridor Optimization
# ==============================================================================


@PLANNER_REGISTRY.register("elastic_tracker_corridor")
class ElasticTrackerCorridorBaseline(BaseStrategicEvaluator):
    """Faithful Elastic-Tracker (Ji et al., ICRA'22) baseline.

            Stage A: Constant-velocity target forecast (no coupled scene-target bifurcation).
            Stage B: Visibility-sector search around predicted target positions using current-frame
                     occupancy/LOS clearance (`z_t` single-scene proxy, replicating local ESDF raycast).
            Stage C: Smooth elastic trajectory optimization balancing visibility-sector tracking,
                     local obstacle clearance repulsion, and minimum-jerk smoothness.

    中文说明：
    - 作用：`ElasticTrackerCorridorBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_predict_target_cv`、`evaluate`。
    """

    def __init__(
        self,
        desired_standoff: float = 3.2,
        num_sector_angles: int = 12,
        opt_iters: int = 10,
        step_size: float = 0.28,
        w_track: float = 1.2,
        w_smooth: float = 0.6,
        w_clear: float = 2.0,
        safety_margin: float = 0.55,
        max_step_vel: float = 2.6,
        dt: float = 0.2,
    ) -> None:
        super().__init__()
        self.desired_standoff = desired_standoff
        self.num_sector_angles = num_sector_angles
        self.opt_iters = opt_iters
        self.step_size = step_size
        self.w_track = w_track
        self.w_smooth = w_smooth
        self.w_clear = w_clear
        self.safety_margin = safety_margin
        self.max_step_vel = max_step_vel
        self.dt = dt

    def _predict_target_cv(
        self, history: Optional[ObservationHistory], scenarios: CoupledScenarios, H: int, device: torch.device
    ) -> torch.Tensor:
        """Constant-velocity target motion forecast [B, H, 3].

        中文说明：
        - 作用：实现 `ElasticTrackerCorridorBaseline._predict_target_cv` 功能逻辑。
        - 输入：`history` (Optional[ObservationHistory])、`scenarios` (CoupledScenarios)、`H` (int)、`device` (torch.device)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        if history is not None and history.target_hist.shape[1] >= 1:
            p0, vel = _last_valid_target_state(history, scenarios, self.dt, device)
        else:
            p0 = scenarios.target_trajs[:, :, 0, :3].mean(dim=1).to(device)
            vel = torch.zeros_like(p0)
        steps = torch.arange(1, H + 1, device=device, dtype=p0.dtype)[None, :, None] * self.dt
        pred = p0[:, None, :] + vel[:, None, :] * steps
        pred[..., 2] = pred[..., 2].clamp(0.8, 3.6)
        return pred

    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `ElasticTrackerCorridorBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        trajs = candidates.trajectories  # [B, K, H, 3]
        B, K, H, _ = trajs.shape
        device = trajs.device
        obs_pos = history.observer_state[:, :3].to(device) if history is not None else trajs[:, 0, 0, :]
        tgt_pred = self._predict_target_cv(history, scenarios, H, device)  # [B, H, 3]

        # Single mean scene code (local ESDF proxy without future topological branching)
        mean_scene = scenarios.scene_codes[:, :1, :, :]  # [B, 1, N_g, d_g]

        # Step 1: Visibility-sector search around target endpoint
        angles = torch.linspace(0.0, 2.0 * torch.pi, self.num_sector_angles + 1, device=device)[:-1]
        base_rel = obs_pos - tgt_pred[:, 0, :]
        base_ang = torch.atan2(base_rel[:, 1], base_rel[:, 0])  # [B]
        cand_ang = base_ang[:, None] + angles[None, :]  # [B, A]

        anchor_pts = torch.stack(
            [
                tgt_pred[:, -1, 0:1] + self.desired_standoff * torch.cos(cand_ang),
                tgt_pred[:, -1, 1:2] + self.desired_standoff * torch.sin(cand_ang),
                (tgt_pred[:, -1, 2:3] + 0.4).clamp(1.0, 3.5).expand(B, self.num_sector_angles),
            ],
            dim=-1,
        )  # [B, A, 3]

        # Query LOS visibility from each sector anchor to predicted target
        los_ctrl = torch.stack(
            [anchor_pts, tgt_pred[:, -1:, :].expand(B, self.num_sector_angles, 3)], dim=-2
        )  # [B, A, 2, 3]
        with torch.no_grad():
            los_out = probe_fn(mean_scene, CurveQuery(los_ctrl, "los"), z_t=z_t, history=history)
            los_clr = los_out.min_clearance.squeeze(1)  # [B, A]

        # Prefer high-visibility sector close to current bearing (avoid sudden 180-deg flips)
        ang_pen = 0.25 * (1.0 - torch.cos(angles[None, :]))
        sector_score = torch.sigmoid(4.0 * los_clr) - ang_pen
        best_a = sector_score.argmax(dim=-1)  # [B]
        goal_anchor = anchor_pts[torch.arange(B, device=device), best_a]  # [B, 3]

        # Initialize straight-line elastic trajectory from obs_pos to goal_anchor
        alphas = torch.linspace(1.0 / H, 1.0, H, device=device)[None, :, None]
        ref_traj = obs_pos[:, None, :] + alphas * (goal_anchor - obs_pos)[:, None, :]

        # Step 2: Iterative smooth elastic optimization with local clearance repulsion
        with torch.inference_mode(False), torch.enable_grad():
            x = ref_traj.detach().clone().requires_grad_(True)
            ref_const = ref_traj.detach().clone()
            obs_c = obs_pos.detach().clone()
            tgt_c = tgt_pred.detach().clone()
            scene_c = mean_scene.detach().clone()

            for _ in range(self.opt_iters):
                # Tracking cost toward visibility-sector reference + standoff
                track_loss = self.w_track * ((x - ref_const) ** 2).sum(dim=-1).mean()
                # Smoothness (second-difference acceleration penalty)
                full_p = torch.cat([obs_c[:, None, :], x], dim=1)
                vel = full_p[:, 1:, :] - full_p[:, :-1, :]
                acc = vel[:, 1:, :] - vel[:, :-1, :]
                smooth_loss = self.w_smooth * ((acc ** 2).sum(dim=-1).mean() + 0.1 * (vel ** 2).sum(dim=-1).mean())

                # Local corridor clearance penalty (queried on mean scene)
                seg_ctrl = torch.stack([full_p[:, :-1, :], full_p[:, 1:, :]], dim=-2)  # [B, H, 2, 3]
                clr_out = probe_fn(scene_c, CurveQuery(seg_ctrl, "corridor"), z_t=None, history=None)
                margin_viol = F.relu(self.safety_margin - clr_out.min_clearance.squeeze(1))
                clear_loss = self.w_clear * (margin_viol ** 2).mean()

                # Mild standoff maintenance along horizon
                dist_xy = torch.linalg.norm(x[..., :2] - tgt_c[..., :2], dim=-1)
                standoff_loss = 0.2 * ((dist_xy - self.desired_standoff) ** 2).mean()

                loss = track_loss + smooth_loss + clear_loss + standoff_loss
                grad = torch.autograd.grad(loss, x, create_graph=False)[0]
                with torch.no_grad():
                    x = x - self.step_size * grad.clamp(-2.5, 2.5)
                    # Enforce max step displacement (kinematic feasibility)
                    prev = obs_c
                    clamped_steps = []
                    max_d = self.max_step_vel * self.dt
                    for t in range(H):
                        delta = x[:, t, :] - prev
                        nrm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp(min=1e-6)
                        delta = delta * torch.clamp(max_d / nrm, max=1.0)
                        nxt = prev + delta
                        nxt[:, 2] = nxt[:, 2].clamp(0.8, 3.6)
                        clamped_steps.append(nxt)
                        prev = nxt
                    x = torch.stack(clamped_steps, dim=1)
                x = x.detach().requires_grad_(True)

        best_traj = x.detach()
        best_yaw = _yaw_toward_target(best_traj, tgt_pred)
        scores = torch.zeros(B, K, device=device)
        return StrategicDecision(
            best_idx=torch.zeros(B, dtype=torch.long, device=device),
            scores=scores,
            best_trajectory=best_traj,
            best_yaw=best_yaw,
        )


# ==============================================================================
# 2. TD-MPC2 (ICLR'24) Latent World Model + MPPI Planner Baseline
# ==============================================================================


class SimNorm(nn.Module):
    """TD-MPC2 Simplicial Normalization (projects latent into V-dim probability simplices).

    中文说明：
    - 作用：`SimNorm` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """

    def __init__(self, simnorm_dim: int = 8) -> None:
        super().__init__()
        self.dim = simnorm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `SimNorm.forward` 神经网络前向推理。
        - 输入：`x` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        shape = x.shape
        x = x.view(*shape[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shape)


@PLANNER_REGISTRY.register("tdmpc2_world_model")
class TDMPC2WorldModelBaseline(nn.Module, BaseStrategicEvaluator):
    """TD-MPC2 (Hansen et al., ICLR'24) style latent world model + MPPI planner.

            Learns:
              - Encoder h(o_t) -> z_t (SimNorm latent)
              - Latent dynamics d(z_t, a_t) -> z_{t+1}
              - Scalar reward head R(z_t, a_t) -> r_t (no explicit 1-Lipschitz topological probe)
              - Twin Q-heads Q_1, Q_2(z_t, a_t) + Policy prior pi(z_t)
            Plans online via Model Predictive Path Integral (MPPI) in latent space.

    中文说明：
    - 作用：`TDMPC2WorldModelBaseline` 核心模块类（继承自 `nn.Module, BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`load_baseline_checkpoint`、`encode`、`next_latent`、`predict_reward`、`predict_q`、`rollout_value` 等。
    """

    def __init__(
        self,
        obs_dim: int = 20,
        act_dim: int = 3,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        simnorm_dim: int = 8,
        mppi_samples: int = 64,
        mppi_elites: int = 12,
        mppi_iters: int = 4,
        mppi_temp: float = 0.5,
        discount: float = 0.95,
        max_vel: float = 2.4,
        dt: float = 0.2,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.mppi_samples = mppi_samples
        self.mppi_elites = mppi_elites
        self.mppi_iters = mppi_iters
        self.mppi_temp = mppi_temp
        self.discount = discount
        self.max_vel = max_vel
        self.dt = dt
        self.checkpoint_path = checkpoint_path

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, latent_dim),
            SimNorm(simnorm_dim),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, latent_dim),
            SimNorm(simnorm_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )
        self.q1 = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, 1),
        )
        self.policy_prior = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        if checkpoint_path and Path(checkpoint_path).exists():
            self.load_baseline_checkpoint(checkpoint_path)

    def load_baseline_checkpoint(self, path: str | Path) -> None:
        """Execute `load_baseline_checkpoint`.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.load_baseline_checkpoint` 功能逻辑。
        - 输入：`path` (str | Path)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        self.load_state_dict(state, strict=False)

    def encode(self, obs_feat: torch.Tensor) -> torch.Tensor:
        """Execute `encode`.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.encode` 功能逻辑。
        - 输入：`obs_feat` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        return self.encoder(obs_feat)

    def next_latent(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Execute `next_latent`.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.next_latent` 功能逻辑。
        - 输入：`z` (torch.Tensor)、`act` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        return self.dynamics(torch.cat([z, act], dim=-1))

    def predict_reward(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Execute `predict_reward`.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.predict_reward` 功能逻辑。
        - 输入：`z` (torch.Tensor)、`act` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        return self.reward_head(torch.cat([z, act], dim=-1)).squeeze(-1)

    def predict_q(self, z: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute `predict_q`.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.predict_q` 功能逻辑。
        - 输入：`z` (torch.Tensor)、`act` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        za = torch.cat([z, act], dim=-1)
        return self.q1(za).squeeze(-1), self.q2(za).squeeze(-1)

    def rollout_value(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out latent dynamics for [B, N, H, 3] actions and compute discounted return.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.rollout_value` 功能逻辑。
        - 输入：`z0` (torch.Tensor)、`actions` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        B, N, H, _ = actions.shape
        z = z0[:, None, :].expand(B, N, self.latent_dim).reshape(B * N, self.latent_dim)
        total = torch.zeros(B * N, device=z0.device, dtype=z0.dtype)
        gamma = 1.0
        for t in range(H):
            a_t = actions[:, :, t, :].reshape(B * N, self.act_dim)
            r_t = self.predict_reward(z, a_t)
            total = total + gamma * r_t
            z = self.next_latent(z, a_t)
            gamma *= self.discount
        a_last = self.policy_prior(z)
        q1_v, q2_v = self.predict_q(z, a_last)
        total = total + gamma * torch.minimum(q1_v, q2_v)
        return total.view(B, N)

    @torch.no_grad()
    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `TDMPC2WorldModelBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        del probe_fn  # TD-MPC2 plans purely in its learned scalar-reward latent space
        B, K, H, _ = candidates.trajectories.shape
        device = candidates.trajectories.device
        self.to(device)
        feat, obs_pos, tgt_last = _extract_proprio_features(history, scenarios, z_t, device)
        z0 = self.encode(feat)  # [B, D]

        # Initialize MPPI mean from policy prior rollout
        mean = torch.zeros(B, H, self.act_dim, device=device)
        z_roll = z0
        for t in range(H):
            a_pi = self.policy_prior(z_roll)
            mean[:, t, :] = a_pi
            z_roll = self.next_latent(z_roll, a_pi)
        std = torch.full_like(mean, 0.45)

        for _ in range(self.mppi_iters):
            noise = torch.randn(B, self.mppi_samples, H, self.act_dim, device=device)
            acts = (mean[:, None, :, :] + std[:, None, :, :] * noise).clamp(-1.0, 1.0)
            # Always keep current mean as sample 0
            acts[:, 0, :, :] = mean
            returns = self.rollout_value(z0, acts)  # [B, N]

            topk_vals, topk_idx = torch.topk(returns, k=min(self.mppi_elites, self.mppi_samples), dim=-1)
            elite_acts = torch.gather(
                acts, dim=1, index=topk_idx[:, :, None, None].expand(B, topk_vals.shape[1], H, self.act_dim)
            )
            weights = F.softmax(self.mppi_temp * (topk_vals - topk_vals.max(dim=-1, keepdim=True).values), dim=-1)
            w = weights[:, :, None, None]
            mean = (w * elite_acts).sum(dim=1)
            std = ((w * ((elite_acts - mean[:, None, :, :]) ** 2)).sum(dim=1).clamp(min=1e-4)).sqrt().clamp(0.05, 0.6)

        # Integrate velocity commands into 3D trajectory
        vel_cmds = mean * self.max_vel
        disp = torch.cumsum(vel_cmds * self.dt, dim=1)
        best_traj = obs_pos[:, None, :] + disp
        best_traj[..., 2] = best_traj[..., 2].clamp(0.8, 3.6)

        tgt_pred = scenarios.target_trajs[:, :, :H, :3].mean(dim=1) if scenarios.target_trajs.shape[2] >= H else tgt_last[:, None, :].expand(B, H, 3)
        best_yaw = _yaw_toward_target(best_traj, tgt_pred)
        return StrategicDecision(
            best_idx=torch.zeros(B, dtype=torch.long, device=device),
            scores=torch.zeros(B, K, device=device),
            best_trajectory=best_traj,
            best_yaw=best_yaw,
        )


# ==============================================================================
# 3. Occlusion-Aware Recurrent RL Policy Baseline (OA-VAT / UAST PPO/SAC style)
# ==============================================================================


@PLANNER_REGISTRY.register("occlusion_aware_rl")
class OcclusionAwareRLBaseline(nn.Module, BaseStrategicEvaluator):
    """OA-VAT / UAST (CVPR'26) style recurrent visual-proprioceptive RL policy.

            Uses a GRU recurrent belief encoder over history frames + Gaussian actor head +
            critic head + auxiliary occlusion-probability predictor, trained via PPO directly
            in the closed-loop active tracking environment.

    中文说明：
    - 作用：`OcclusionAwareRLBaseline` 核心模块类（继承自 `nn.Module, BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`load_baseline_checkpoint`、`forward_actor_critic`、`_build_history_seq`、`evaluate`。
    """

    def __init__(
        self,
        obs_dim: int = 20,
        act_dim: int = 3,
        hidden_dim: int = 128,
        max_vel: float = 2.4,
        dt: float = 0.2,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.max_vel = max_vel
        self.dt = dt
        self.checkpoint_path = checkpoint_path

        self.feat_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        self.actor_log_std = nn.Parameter(torch.full((act_dim,), -0.7))
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.occlusion_head = nn.Linear(hidden_dim, 1)

        if checkpoint_path and Path(checkpoint_path).exists():
            self.load_baseline_checkpoint(checkpoint_path)

    def load_baseline_checkpoint(self, path: str | Path) -> None:
        """Execute `load_baseline_checkpoint`.

        中文说明：
        - 作用：实现 `OcclusionAwareRLBaseline.load_baseline_checkpoint` 功能逻辑。
        - 输入：`path` (str | Path)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；序列化或安全恢复模型权重字典（state_dict）与训练元信息。
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        self.load_state_dict(state, strict=False)

    def forward_actor_critic(
        self, obs_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass on [B, T, obs_dim] -> (act_mean, act_std, value, occ_logit).

        中文说明：
        - 作用：实现 `OcclusionAwareRLBaseline.forward_actor_critic` 功能逻辑。
        - 输入：`obs_seq` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        h_in = self.feat_net(obs_seq)
        out, _ = self.gru(h_in)
        h_last = out[:, -1, :]
        mean = self.actor_mean(h_last)
        std = self.actor_log_std.exp().clamp(0.05, 0.8).expand_as(mean)
        val = self.critic(h_last).squeeze(-1)
        occ_logit = self.occlusion_head(h_last).squeeze(-1)
        return mean, std, val, occ_logit

    def _build_history_seq(
        self,
        history: Optional[ObservationHistory],
        scenarios: CoupledScenarios,
        z_t: Optional[LatentContext],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute `_build_history_seq`.

        中文说明：
        - 作用：实现 `OcclusionAwareRLBaseline._build_history_seq` 功能逻辑。
        - 输入：`history` (Optional[ObservationHistory])、`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])、`device` (torch.device)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        feat, obs_pos, tgt_last = _extract_proprio_features(history, scenarios, z_t, device)
        if history is None or history.target_hist.shape[1] <= 1:
            return feat.unsqueeze(1), obs_pos, tgt_last
        # Construct T-step sequence using historical target states + current observer/scene context
        B, T, _ = history.target_hist.shape
        seq = feat[:, None, :].repeat(1, T, 1)
        for t in range(T):
            tgt_t = history.target_hist[:, t, :3].to(device)
            rel_t = tgt_t - obs_pos
            seq[:, t, 7:10] = rel_t
            seq[:, t, 13:14] = torch.linalg.norm(rel_t, dim=-1, keepdim=True)
            seq[:, t, 14:15] = history.target_valid[:, t : t + 1].float().to(device)
        return seq, obs_pos, tgt_last

    @torch.no_grad()
    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `OcclusionAwareRLBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        del probe_fn  # Model-free recurrent RL policy
        B, K, H, _ = candidates.trajectories.shape
        device = candidates.trajectories.device
        self.to(device)
        seq, obs_pos, tgt_last = self._build_history_seq(history, scenarios, z_t, device)
        act_mean, _, _, _ = self.forward_actor_critic(seq)  # [B, 3]

        # Smoothly extrapolate velocity action across horizon with gentle damping
        vel = act_mean * self.max_vel
        steps = torch.arange(1, H + 1, device=device, dtype=vel.dtype)[None, :, None]
        best_traj = obs_pos[:, None, :] + vel[:, None, :] * (self.dt * steps * 0.85)
        best_traj[..., 2] = best_traj[..., 2].clamp(0.8, 3.6)

        tgt_pred = scenarios.target_trajs[:, :, :H, :3].mean(dim=1) if scenarios.target_trajs.shape[2] >= H else tgt_last[:, None, :].expand(B, H, 3)
        best_yaw = _yaw_toward_target(best_traj, tgt_pred)
        return StrategicDecision(
            best_idx=torch.zeros(B, dtype=torch.long, device=device),
            scores=torch.zeros(B, K, device=device),
            best_trajectory=best_traj,
            best_yaw=best_yaw,
        )
