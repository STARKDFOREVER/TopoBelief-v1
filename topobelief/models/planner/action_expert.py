"""Lightweight 2-step OT-CFM Action Expert Proposal Generator & Pure Action Expert Ablation.

Instead of blindly executing an unconstrained end-to-end policy (which violates non-anticipative
POMDP reasoning and hard safety bounds), Topo-Action Expert serves as a world-model-conditioned
continuous strategic proposal generator:
    (Z_t, omega^{(1:S)}, x_t^O) -> K_neural continuous C^1 Hermite maneuver proposals
unioned with K_anchor conservative safety primitives, then rigorously scored by the
Non-Anticipative Observation-Branch Evaluator (preserving Proposition 5).

基于 OT-CFM 的连续流动作专家（Action Expert），生成多模态平滑跟踪候选轨迹。
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topobelief.core.registry import ACTION_EXPERT_REGISTRY, PLANNER_REGISTRY
from topobelief.core.types import (
    CandidateManeuverSet,
    CoupledScenarios,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.planner.base import BaseStrategicEvaluator, ProbeFn
from topobelief.models.planner.candidate_gen import CandidateManeuverGenerator


@ACTION_EXPERT_REGISTRY.register("flow_action_expert")
class FlowMatchingActionExpert(nn.Module):
    """2-step OT-CFM continuous strategic maneuver proposal generator.

            Predicts a compact 6D maneuver endpoint parameterization in the target-centric LOS frame:
                u = [delta_fwd, delta_lat, delta_up, v_end_fwd, v_end_lat, v_end_up]
            conditioned on observer kinematics, pooled JEPA static context Z_t, and multimodal
            STC-Flow target/scene scenario statistics (mean + spread across S coupled scenarios).

    中文说明：
    - 作用：`FlowMatchingActionExpert` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_encode_condition`、`forward_velocity`、`compute_ot_cfm_loss`、`sample_los_proposals`。
    """

    def __init__(
        self,
        context_dim: int = 128,
        hidden_dim: int = 128,
        num_proposals: int = 8,
        ode_steps: int = 2,
        noise_scale: float = 0.45,
        max_offset_xy: float = 4.5,
        max_offset_z: float = 2.5,
        max_speed: float = 5.0,
    ) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.num_proposals = num_proposals
        self.ode_steps = max(int(ode_steps), 1)
        self.noise_scale = noise_scale
        self.max_offset_xy = max_offset_xy
        self.max_offset_z = max_offset_z
        self.max_speed = max_speed

        # Raw conditioning vector:
        # observer rel pos/vel (6) + target mean/std displacement (6) + target spread (3) = 15
        self.state_proj = nn.Sequential(
            nn.Linear(15, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        # Cross-attention conditioning over BOTH obstacle scene_codes (mean+std) AND ego-canonical JEPA tokens
        self.scene_kv = nn.Linear(context_dim * 2, hidden_dim)
        self.jepa_kv = nn.Linear(context_dim + 3, hidden_dim)
        self.context_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=4, batch_first=True
        )
        self.context_norm = nn.LayerNorm(hidden_dim)

        # Cross-attention velocity field MLP with time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.vel_net = nn.Sequential(
            nn.Linear(6 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 6),
        )
        # Initialize output near zero so untrained proposals start centered around nominal standoff
        nn.init.zeros_(self.vel_net[-1].weight)
        nn.init.zeros_(self.vel_net[-1].bias)

    def _encode_condition(
        self,
        observer_state: torch.Tensor,
        scenarios: CoupledScenarios,
        z_t: Optional[LatentContext] = None,
    ) -> torch.Tensor:
        """Encode observer state, multimodal scenario spread, and JEPA context into [B, hidden_dim].

        中文说明：
        - 作用：实现 `FlowMatchingActionExpert._encode_condition` 功能逻辑。
        - 输入：`observer_state` (torch.Tensor)、`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        p0 = observer_state[:, :3]
        v0 = observer_state[:, 3:6]
        tgt_pos = scenarios.target_trajs[:, :, :, :3]  # [B, S, H, 3]
        tgt_start = tgt_pos[:, :, 0, :].mean(dim=1)    # [B, 3]
        tgt_end_mean = tgt_pos[:, :, -1, :].mean(dim=1)  # [B, 3]
        tgt_end_std = tgt_pos[:, :, -1, :].std(dim=1, unbiased=False)  # [B, 3]

        rel_start = (tgt_start - p0) / 5.0
        rel_end = (tgt_end_mean - p0) / 5.0
        tgt_disp = (tgt_end_mean - tgt_start) / 5.0
        raw_cond = torch.cat([rel_start, v0 / 5.0, rel_end, tgt_disp, tgt_end_std / 2.0], dim=-1)
        h = self.state_proj(raw_cond)

        kv_list = []
        if scenarios.scene_codes is not None:
            # Preserve both mean AND cross-scenario bifurcation spread across S imagined scenes
            sc_mean = scenarios.scene_codes.mean(dim=1)
            sc_std = scenarios.scene_codes.std(dim=1, unbiased=False)
            if sc_mean.shape[-1] != self.context_dim:
                sc_mean = F.adaptive_avg_pool1d(sc_mean, self.context_dim)
                sc_std = F.adaptive_avg_pool1d(sc_std, self.context_dim)
            kv_list.append(self.scene_kv(torch.cat([sc_mean, sc_std], dim=-1)))
        if z_t is not None and z_t.tokens is not None:
            z_tok = z_t.tokens
            if z_tok.shape[-1] != self.context_dim:
                z_tok = F.adaptive_avg_pool1d(z_tok, self.context_dim)
            if getattr(z_t, "spatial_coords", None) is not None:
                # Observer-relative canonicalization for strict global translation invariance
                z_coords = (
                    z_t.spatial_coords.to(device=z_tok.device, dtype=z_tok.dtype)
                    - p0[:, None, :].to(device=z_tok.device, dtype=z_tok.dtype)
                )
            else:
                z_coords = torch.zeros(*z_tok.shape[:-1], 3, device=z_tok.device, dtype=z_tok.dtype)
            kv_list.append(self.jepa_kv(torch.cat([z_tok, z_coords], dim=-1)))
        if kv_list:
            kv = torch.cat(kv_list, dim=1)  # [B, N_g + N_jepa, hidden_dim]
            attn_out, _ = self.context_attn(h.unsqueeze(1), kv, kv, need_weights=False)
            h = self.context_norm(h + attn_out.squeeze(1))
        return h

    def forward_velocity(
        self,
        u_s: torch.Tensor,
        s: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity v_theta(u_s, s | cond).

                        Args:
                            u_s: [B, K, 6]
                            s: [B, K, 1] in [0, 1]
                            cond: [B, K, hidden_dim]

        中文说明：
        - 作用：实现 `FlowMatchingActionExpert.forward_velocity` 功能逻辑。
        - 输入：`u_s` (torch.Tensor)、`s` (torch.Tensor)、`cond` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        t_emb = self.time_mlp(s)
        inp = torch.cat([u_s, cond + t_emb], dim=-1)
        return self.vel_net(inp)

    def compute_ot_cfm_loss(
        self,
        observer_state: torch.Tensor,
        scenarios: CoupledScenarios,
        target_action_u: torch.Tensor,
        z_t: Optional[LatentContext] = None,
    ) -> torch.Tensor:
        """Rectified / OT-CFM training loss for distilling oracle or demonstration maneuvers.

                        Args:
                            target_action_u: [B, 6] target endpoint parameters in LOS frame

        中文说明：
        - 作用：实现 `FlowMatchingActionExpert.compute_ot_cfm_loss` 功能逻辑。
        - 输入：`observer_state` (torch.Tensor)、`scenarios` (CoupledScenarios)、`target_action_u` (torch.Tensor)、`z_t` (Optional[LatentContext])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
        """
        B = target_action_u.shape[0]
        cond = self._encode_condition(observer_state, scenarios, z_t).unsqueeze(1)  # [B, 1, D]
        u1 = target_action_u.unsqueeze(1)  # [B, 1, 6]
        u0 = torch.randn_like(u1) * self.noise_scale
        s = torch.sigmoid(torch.randn(B, 1, 1, device=u1.device, dtype=u1.dtype)).clamp(1e-4, 1.0 - 1e-4)
        u_s = (1.0 - s) * u0 + s * u1
        v_pred = self.forward_velocity(u_s, s, cond)
        return F.mse_loss(v_pred, u1 - u0)

    def sample_los_proposals(
        self,
        observer_state: torch.Tensor,
        scenarios: CoupledScenarios,
        z_t: Optional[LatentContext] = None,
        num_proposals: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample K_neural continuous proposals via 2-step Heun/Midpoint ODE integration.

                        Returns:
                            u: [B, K_neural, 6] bounded LOS-frame offsets and terminal velocities

        中文说明：
        - 作用：实现 `FlowMatchingActionExpert.sample_los_proposals` 功能逻辑。
        - 输入：`observer_state` (torch.Tensor)、`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])、`num_proposals` (Optional[int])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
        """
        K = int(num_proposals if num_proposals is not None else self.num_proposals)
        B = observer_state.shape[0]
        device, dtype = observer_state.device, observer_state.dtype

        cond = self._encode_condition(observer_state, scenarios, z_t)  # [B, D]
        cond_k = cond[:, None, :].expand(B, K, self.hidden_dim)

        # Stratified structured noise bank ensures multimodal lateral/altitude exploration even pre-distillation
        angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(K, 1)), K, device=device, dtype=dtype)
        prior_ring = torch.zeros(1, K, 6, device=device, dtype=dtype)
        prior_ring[0, :, 0] = 0.35 * torch.cos(angles)
        prior_ring[0, :, 1] = 0.75 * torch.sin(angles)
        prior_ring[0, :, 2] = 0.25 * (1.0 + torch.cos(2.0 * angles))
        u = prior_ring.expand(B, K, 6) + torch.randn(B, K, 6, device=device, dtype=dtype) * self.noise_scale

        dt = 1.0 / float(self.ode_steps)
        for step in range(self.ode_steps):
            s0 = torch.full((B, K, 1), step * dt, device=device, dtype=dtype)
            v1 = self.forward_velocity(u, s0, cond_k)
            u_mid = u + 0.5 * dt * v1
            s_mid = torch.full((B, K, 1), (step + 0.5) * dt, device=device, dtype=dtype)
            v2 = self.forward_velocity(u_mid, s_mid, cond_k)
            u = u + dt * v2

        # Smoothly bound offsets to physical maneuver envelope
        d_fwd = torch.tanh(u[..., 0]) * self.max_offset_xy
        d_lat = torch.tanh(u[..., 1]) * self.max_offset_xy
        d_up = torch.tanh(u[..., 2]) * self.max_offset_z
        v_end = torch.tanh(u[..., 3:6]) * (0.6 * self.max_speed)
        return torch.cat([d_fwd.unsqueeze(-1), d_lat.unsqueeze(-1), d_up.unsqueeze(-1), v_end], dim=-1)


class HybridProposalGenerator(CandidateManeuverGenerator):
    """Unions FlowMatchingActionExpert continuous proposals with conservative safety anchor primitives.

            Guarantees both continuous 3D scene adaptability (solving discretization bottlenecks in narrow
            canyons) and guaranteed coverage of safe fallback behaviors (standoff brake, climb, wide flanks).

    中文说明：
    - 作用：`HybridProposalGenerator` 核心模块类（继承自 `CandidateManeuverGenerator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`generate`。
    """

    def __init__(
        self,
        action_expert: Optional[FlowMatchingActionExpert] = None,
        anchor_lateral_peeks: Tuple[float, ...] = (-3.0, 0.0, 3.0),
        anchor_alt_shifts: Tuple[float, ...] = (0.0, 1.4),
        anchor_orbit_angles_deg: Tuple[float, ...] = (-35.0, 35.0),
        **kwargs,
    ) -> None:
        super().__init__(
            lateral_peeks=anchor_lateral_peeks,
            orbit_angles_deg=anchor_orbit_angles_deg,
            alt_shifts=anchor_alt_shifts,
            **kwargs,
        )
        self.action_expert = action_expert

    def generate(
        self,
        observer_state: torch.Tensor,
        scenarios: CoupledScenarios,
        z_t: Optional[LatentContext] = None,
    ) -> CandidateManeuverSet:
        """Execute `generate`.

        中文说明：
        - 作用：实现 `HybridProposalGenerator.generate` 功能逻辑。
        - 输入：`observer_state` (torch.Tensor)、`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])。
        - 输出：`CandidateManeuverSet` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        base_set = super().generate(observer_state, scenarios)
        if self.action_expert is None:
            return base_set

        B = observer_state.shape[0]
        H = min(self.horizon, scenarios.target_trajs.shape[2])
        T_total = H * self.dt
        device, dtype = observer_state.device, observer_state.dtype

        p0 = observer_state[:, :3]
        v0 = observer_state[:, 3:6]
        mean_tgt_traj = scenarios.target_trajs[:, :, :H, :3].mean(dim=1)
        p_tgt_end = mean_tgt_traj[:, -1, :]
        v_tgt_end = (mean_tgt_end := mean_tgt_traj[:, -1, :]) - mean_tgt_traj[:, max(H - 2, 0), :]
        v_tgt_end = v_tgt_end / self.dt

        rel0 = p_tgt_end - p0
        fwd = rel0 / rel0.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 3).expand(B, 3)
        lat = torch.linalg.cross(up, fwd, dim=-1)
        lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        u_prop = self.action_expert.sample_los_proposals(observer_state, scenarios, z_t=z_t)
        K_n = u_prop.shape[1]

        standoff_pt = (p_tgt_end - self.desired_dist * fwd)[:, None, :]  # [B, 1, 3]
        p_goal = (
            standoff_pt
            + u_prop[..., 0:1] * fwd[:, None, :]
            + u_prop[..., 1:2] * lat[:, None, :]
            + u_prop[..., 2:3] * up[:, None, :]
        )
        disp = p_goal - p0[:, None, :]
        dist = disp.norm(dim=-1, keepdim=True).clamp(min=1e-5)
        scale = (self.max_speed * T_total / dist).clamp(max=1.0)
        p1_n = p0[:, None, :] + disp * scale

        v1_n = (
            0.4 * v_tgt_end[:, None, :]
            + u_prop[..., 3:4] * fwd[:, None, :]
            + u_prop[..., 4:5] * lat[:, None, :]
            + u_prop[..., 5:6] * up[:, None, :]
        )

        trajs_n, vels_n = self._cubic_hermite_rollout(
            p0[:, None, :].expand(B, K_n, 3),
            v0[:, None, :].expand(B, K_n, 3),
            p1_n,
            v1_n,
            T_total,
            H,
        )
        rel_n = mean_tgt_traj[:, None, :, :] - trajs_n
        yaws_n = torch.atan2(rel_n[..., 1], rel_n[..., 0])

        acc_n = (vels_n[:, :, 1:, :] - vels_n[:, :, :-1, :]) / self.dt
        smooth_n = acc_n.norm(dim=-1).mean(dim=-1)
        end_dist_n = rel_n[:, :, -1, :].norm(dim=-1)
        effort_n = 0.08 * smooth_n + 0.05 * (end_dist_n - self.desired_dist).abs()

        # Union: [neural continuous proposals | anchor safety primitives]
        trajectories = torch.cat([trajs_n, base_set.trajectories], dim=1)
        velocities = torch.cat([vels_n, base_set.velocities], dim=1)
        yaws = torch.cat([yaws_n, base_set.yaws], dim=1)
        effort_costs = torch.cat([effort_n, base_set.effort_costs], dim=1)

        sp = min(self.split_step - 1, H - 1)
        v_sp = velocities[:, :, sp, :]
        transition_cost = 0.05 * torch.cdist(v_sp, v_sp)

        # Build multi-homotopy corridors for the unioned candidate set
        p_obs_sp = trajectories[:, :, sp, :]
        p_tgt_s = scenarios.target_trajs[:, :, H - 1, :3]
        rel_cor = p_tgt_s[:, None, :, :] - p_obs_sp[:, :, None, :]
        fwd_c = rel_cor / rel_cor.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        up_c = up[:, None, None, :].expand_as(fwd_c)
        lat_c = torch.linalg.cross(up_c, fwd_c, dim=-1)
        lat_c = lat_c / lat_c.norm(dim=-1, keepdim=True).clamp(min=1e-4)

        s_lin = torch.linspace(0.0, 1.0, self.corridor_pts, device=device, dtype=dtype)
        arch = torch.sin(math.pi * s_lin).view(1, 1, 1, 1, self.corridor_pts, 1)
        s_view = s_lin.view(1, 1, 1, 1, self.corridor_pts, 1)
        offsets = torch.tensor(self.corridor_lateral_offsets, device=device, dtype=dtype).view(
            1, 1, 1, -1, 1, 1
        )
        base_line = (
            (1.0 - s_view) * p_obs_sp[:, :, None, None, None, :]
            + s_view * p_tgt_s[:, None, :, None, None, :]
        )
        corridor_ctrl = base_line + arch * offsets * lat_c[:, :, :, None, None, :]

        return CandidateManeuverSet(
            trajectories=trajectories,
            velocities=velocities,
            yaws=yaws,
            effort_costs=effort_costs,
            corridor_ctrl=corridor_ctrl,
            transition_cost=transition_cost,
        )


@PLANNER_REGISTRY.register("pure_action_expert")
class PureActionExpertBaseline(BaseStrategicEvaluator):
    """Ablation baseline: executes top-1 Action Expert proposal directly without V_cont screening.

    中文说明：
    - 作用：`PureActionExpertBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(self, proposal_idx: int = 0) -> None:
        self.proposal_idx = int(proposal_idx)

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
        - 作用：实现 `PureActionExpertBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B, K = candidates.trajectories.shape[:2]
        device = candidates.trajectories.device
        idx = min(self.proposal_idx, K - 1)
        best_idx = torch.full((B,), idx, dtype=torch.long, device=device)
        scores = torch.zeros(B, K, device=device, dtype=candidates.trajectories.dtype)
        scores[:, idx] = 1.0
        batch_idx = torch.arange(B, device=device)
        return StrategicDecision(
            best_idx=best_idx,
            scores=scores,
            best_trajectory=candidates.trajectories[batch_idx, best_idx],
            best_yaw=candidates.yaws[batch_idx, best_idx],
            diagnostics={"mode": torch.tensor([1.0], device=device)},
        )
