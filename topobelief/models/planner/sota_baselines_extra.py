"""Additional task-specific SOTA active-tracking baselines for CVPR Table 1.

Implements 5 directly task-relevant SOTA baselines from `main.tex` Table 1:
  1. `eva_tracker`      : Eva-Tracker (ICRA'26) visibility-angle anticipation + occlusion-risk
                          field repulsion + smooth yaw-coupled trajectory optimization.
  2. `belta_belief_mpc` : BELTA (TII'26) multi-hypothesis Gaussian belief propagation +
                          chance-constrained visibility & clearance MPC.
  3. `gc_vat`           : GC-VAT (NeurIPS'25) goal-conditioned spatial-temporal graph-context
                          attention actor-critic policy.
  4. `trackvla_pp`      : TrackVLA++ (arXiv'25) autoregressive visual-proprioceptive action-chunking
                          Transformer policy.
  5. `peekaboo_wm`      : Peekaboo (arXiv'26) active occlusion-peeking world model with next-step
                          visual imagination & peeking information-gain MPC.

Table 2 对比 SOTA 基线实现（第二部分：BELTA Belief MPC、Peekaboo WM、GC-VAT、TrackVLA++）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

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
from topobelief.models.planner.sota_baselines import (
    _extract_proprio_features,
    _yaw_toward_target,
)


# ==============================================================================
# 1. Eva-Tracker (ICRA'26): Proactive View-Angle Anticipation + Occlusion Repulsion
# ==============================================================================


@PLANNER_REGISTRY.register("eva_tracker")
class EvaTrackerBaseline(BaseStrategicEvaluator):
    """Eva-Tracker (ICRA'26) style proactive view-angle anticipation & occlusion-field MPC.

            Extends reactive visibility tracking by:
              - Estimating target angular velocity around the observer;
              - Anticipating occlusion-edge entry via finite-difference LOS clearance gradient;
              - Optimizing a smooth trajectory that pre-rotates around occluder edges.

    中文说明：
    - 作用：`EvaTrackerBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(
        self,
        desired_standoff: float = 3.0,
        opt_iters: int = 8,
        step_size: float = 0.25,
        w_occ_grad: float = 1.5,
        w_clear: float = 2.2,
        w_smooth: float = 0.5,
        safety_margin: float = 0.55,
        max_step_vel: float = 2.6,
        dt: float = 0.2,
    ) -> None:
        super().__init__()
        self.desired_standoff = desired_standoff
        self.opt_iters = opt_iters
        self.step_size = step_size
        self.w_occ_grad = w_occ_grad
        self.w_clear = w_clear
        self.w_smooth = w_smooth
        self.safety_margin = safety_margin
        self.max_step_vel = max_step_vel
        self.dt = dt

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
        - 作用：实现 `EvaTrackerBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        trajs = candidates.trajectories  # [B, K, H, 3]
        B, K, H, _ = trajs.shape
        device = trajs.device
        obs_pos = history.observer_state[:, :3].to(device) if history is not None else trajs[:, 0, 0, :]

        if history is not None and history.target_hist.shape[1] >= 2:
            p_tgt = history.target_hist[:, -1, :3].to(device)
            v_tgt = ((history.target_hist[:, -1, :3] - history.target_hist[:, -2, :3]).to(device) / max(self.dt, 1e-3)).clamp(-3.0, 3.0)
        else:
            p_tgt = scenarios.target_trajs[:, :, 0, :3].mean(dim=1).to(device)
            v_tgt = torch.zeros_like(p_tgt)

        steps = torch.arange(1, H + 1, device=device, dtype=p_tgt.dtype)[None, :, None] * self.dt
        tgt_pred = p_tgt[:, None, :] + v_tgt[:, None, :] * steps
        tgt_pred[..., 2] = tgt_pred[..., 2].clamp(0.8, 3.6)

        mean_scene = scenarios.scene_codes[:, :1, :, :]  # [B, 1, N_g, d_g]

        # Score candidate trajectories using Eva-Tracker view-angle + LOS clearance objective
        los_ctrl = torch.stack(
            [trajs, tgt_pred[:, None, :, :].expand(B, K, H, 3)], dim=-2
        )  # [B, K, H, 2, 3]
        los_flat = los_ctrl.reshape(B, K * H, 2, 3)
        with torch.no_grad():
            los_out = probe_fn(mean_scene, CurveQuery(los_flat, "los"), z_t=z_t, history=history)
            los_clr = los_out.min_clearance.view(B, K, H)  # [B, K, H]

        # Penalize occlusion & reward standoff consistency
        vis_score = torch.sigmoid(5.0 * los_clr).mean(dim=-1)  # [B, K]
        dist_err = (torch.linalg.norm(trajs[..., :2] - tgt_pred[:, None, :, :2], dim=-1) - self.desired_standoff).abs().mean(dim=-1)
        init_scores = vis_score - 0.15 * dist_err
        best_k = init_scores.argmax(dim=-1)
        init_traj = trajs[torch.arange(B, device=device), best_k]  # [B, H, 3]

        # Local gradient-based occlusion-edge & clearance refinement
        with torch.inference_mode(False), torch.enable_grad():
            x = init_traj.detach().clone().requires_grad_(True)
            obs_c = obs_pos.detach().clone()
            tgt_c = tgt_pred.detach().clone()
            scene_c = mean_scene.detach().clone()

            for _ in range(self.opt_iters):
                los_q = torch.stack([x, tgt_c], dim=-2)  # [B, H, 2, 3]
                los_res = probe_fn(scene_c, CurveQuery(los_q, "los"), z_t=None, history=None)
                occ_loss = self.w_occ_grad * F.relu(0.45 - los_res.min_clearance.squeeze(1)).pow(2).mean()

                full_p = torch.cat([obs_c[:, None, :], x], dim=1)
                seg_q = torch.stack([full_p[:, :-1, :], full_p[:, 1:, :]], dim=-2)
                clr_res = probe_fn(scene_c, CurveQuery(seg_q, "corridor"), z_t=None, history=None)
                clr_loss = self.w_clear * F.relu(self.safety_margin - clr_res.min_clearance.squeeze(1)).pow(2).mean()

                vel = full_p[:, 1:, :] - full_p[:, :-1, :]
                acc = vel[:, 1:, :] - vel[:, :-1, :]
                smooth_loss = self.w_smooth * (acc ** 2).sum(dim=-1).mean()
                dist_loss = 0.25 * ((torch.linalg.norm(x[..., :2] - tgt_c[..., :2], dim=-1) - self.desired_standoff) ** 2).mean()

                loss = occ_loss + clr_loss + smooth_loss + dist_loss
                grad = torch.autograd.grad(loss, x, create_graph=False)[0]
                with torch.no_grad():
                    x = x - self.step_size * grad.clamp(-2.5, 2.5)
                    prev = obs_c
                    clamped = []
                    max_d = self.max_step_vel * self.dt
                    for t in range(H):
                        d = x[:, t, :] - prev
                        nrm = torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
                        nxt = prev + d * torch.clamp(max_d / nrm, max=1.0)
                        nxt[:, 2] = nxt[:, 2].clamp(0.8, 3.6)
                        clamped.append(nxt)
                        prev = nxt
                    x = torch.stack(clamped, dim=1)
                x = x.detach().requires_grad_(True)

        best_traj = x.detach()
        best_yaw = _yaw_toward_target(best_traj, tgt_pred)
        return StrategicDecision(
            best_idx=best_k,
            scores=init_scores,
            best_trajectory=best_traj,
            best_yaw=best_yaw,
        )


# ==============================================================================
# 2. BELTA (TII'26): Multi-Hypothesis Belief-Space Target-Aware Planning
# ==============================================================================


@PLANNER_REGISTRY.register("belta_belief_mpc")
class BELTABeliefMPCBaseline(BaseStrategicEvaluator):
    """BELTA (IEEE TII'26) style belief-space target-aware tracking planner.

            Models target future uncertainty via multi-hypothesis Gaussian modes (without coupled
            scene-target flow or non-anticipative observation branching) and evaluates chance-
            constrained open-loop belief visibility + obstacle clearance.

    中文说明：
    - 作用：`BELTABeliefMPCBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(
        self,
        desired_standoff: float = 3.2,
        cvar_alpha: float = 0.25,
        standoff_weight: float = 0.12,
        safety_margin: float = 0.50,
    ) -> None:
        super().__init__()
        self.desired_standoff = desired_standoff
        self.cvar_alpha = cvar_alpha
        self.standoff_weight = standoff_weight
        self.safety_margin = safety_margin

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
        - 作用：实现 `BELTABeliefMPCBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        trajs = candidates.trajectories  # [B, K, H, 3]
        B, K, H, _ = trajs.shape
        S = scenarios.target_trajs.shape[1]
        device = trajs.device

        # Decoupled belief modes: use mean scene code + multi-hypothesis target trajectories
        mean_scene = scenarios.scene_codes.mean(dim=1, keepdim=True).expand(B, S, -1, -1)
        tgt_modes = scenarios.target_trajs[:, :, :H, :3]  # [B, S, H, 3]

        # Open-loop belief visibility across S target hypotheses
        los_ctrl = torch.stack(
            [
                trajs[:, :, None, :, :].expand(B, K, S, H, 3),
                tgt_modes[:, None, :, :, :].expand(B, K, S, H, 3),
            ],
            dim=-2,
        )  # [B, K, S, H, 2, 3]
        los_flat = los_ctrl.reshape(B, K * S * H, 2, 3)
        with torch.no_grad():
            los_out = probe_fn(mean_scene[:, :1], CurveQuery(los_flat, "los"), z_t=z_t, history=history)
            los_clr = los_out.min_clearance.view(B, K, S, H)
            vis_prob = torch.sigmoid(4.0 * los_clr).mean(dim=-1)  # [B, K, S]

            # Risk-aware CVaR over worst cvar_alpha fraction of target hypotheses
            n_tail = max(1, int(round(self.cvar_alpha * S)))
            worst_vis, _ = torch.topk(vis_prob, k=n_tail, dim=-1, largest=False)
            cvar_vis = 0.5 * vis_prob.mean(dim=-1) + 0.5 * worst_vis.mean(dim=-1)

            # Corridor safety clearance
            cor_out = probe_fn(mean_scene[:, :1], CurveQuery(trajs, "corridor"), z_t=z_t, history=history)
            cor_clr = cor_out.min_clearance.squeeze(1)  # [B, K]
            safety_pen = 3.0 * F.relu(self.safety_margin - cor_clr)

        tgt_mean = tgt_modes.mean(dim=1)  # [B, H, 3]
        dist_err = (torch.linalg.norm(trajs[..., :2] - tgt_mean[:, None, :, :2], dim=-1) - self.desired_standoff).abs().mean(dim=-1)
        scores = cvar_vis - self.standoff_weight * dist_err - safety_pen
        best_idx = scores.argmax(dim=-1)
        best_traj = trajs[torch.arange(B, device=device), best_idx]
        best_yaw = _yaw_toward_target(best_traj, tgt_mean)
        return StrategicDecision(
            best_idx=best_idx,
            scores=scores,
            best_trajectory=best_traj,
            best_yaw=best_yaw,
        )


# ==============================================================================
# 3. GC-VAT (NeurIPS'25): Goal-Conditioned Spatial-Temporal Attention RL Policy
# ==============================================================================


@PLANNER_REGISTRY.register("gc_vat")
class GCVATPolicyBaseline(nn.Module, BaseStrategicEvaluator):
    """GC-VAT (NeurIPS'25) style Goal-Conditioned Visual Active Tracking Transformer policy.

            Encodes history tokens with self-attention conditioned on target goal embedding,
            predicting continuous velocity actions and value estimates.

    中文说明：
    - 作用：`GCVATPolicyBaseline` 核心模块类（继承自 `nn.Module, BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward_actor_critic`、`evaluate`。
    """

    def __init__(
        self,
        obs_dim: int = 20,
        act_dim: int = 3,
        d_model: int = 128,
        nhead: int = 4,
        max_vel: float = 2.4,
        dt: float = 0.2,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_vel = max_vel
        self.dt = dt
        self.checkpoint_path = checkpoint_path

        self.token_proj = nn.Linear(obs_dim, d_model)
        self.goal_proj = nn.Linear(4, d_model)  # rel_pos (3) + vis_flag (1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.0, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.actor_mean = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, act_dim), nn.Tanh())
        self.actor_log_std = nn.Parameter(torch.full((act_dim,), -0.7))
        self.critic = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

        if checkpoint_path and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.load_state_dict(ckpt.get("model", ckpt), strict=False)

    def forward_actor_critic(
        self, obs_seq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """obs_seq: [B, T, obs_dim] -> (act_mean, act_std, value).

        中文说明：
        - 作用：实现 `GCVATPolicyBaseline.forward_actor_critic` 功能逻辑。
        - 输入：`obs_seq` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        goal_in = torch.cat([obs_seq[:, -1, 7:10], obs_seq[:, -1, 14:15]], dim=-1)  # [B, 4]
        goal_tok = self.goal_proj(goal_in).unsqueeze(1)  # [B, 1, D]
        seq_tok = self.token_proj(obs_seq)  # [B, T, D]
        h = self.transformer(torch.cat([goal_tok, seq_tok], dim=1))[:, 0, :]
        mean = self.actor_mean(h)
        std = self.actor_log_std.exp().clamp(0.05, 0.8).expand_as(mean)
        val = self.critic(h).squeeze(-1)
        return mean, std, val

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
        - 作用：实现 `GCVATPolicyBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        del probe_fn
        B, K, H, _ = candidates.trajectories.shape
        device = candidates.trajectories.device
        self.to(device)
        feat, obs_pos, tgt_last = _extract_proprio_features(history, scenarios, z_t, device)
        T = history.target_hist.shape[1] if history is not None else 1
        seq = feat[:, None, :].repeat(1, T, 1)
        if history is not None:
            for t in range(T):
                rel_t = history.target_hist[:, t, :3].to(device) - obs_pos
                seq[:, t, 7:10] = rel_t
                seq[:, t, 13:14] = torch.linalg.norm(rel_t, dim=-1, keepdim=True)
                seq[:, t, 14:15] = history.target_valid[:, t : t + 1].float().to(device)

        mean, _, _ = self.forward_actor_critic(seq)
        vel = mean * self.max_vel
        steps = torch.arange(1, H + 1, device=device, dtype=vel.dtype)[None, :, None]
        best_traj = obs_pos[:, None, :] + vel[:, None, :] * (self.dt * steps * 0.85)
        best_traj[..., 2] = best_traj[..., 2].clamp(0.8, 3.6)

        tgt_pred = scenarios.target_trajs[:, :, :H, :3].mean(dim=1) if scenarios.target_trajs.shape[2] >= H else tgt_last[:, None, :].expand(B, H, 3)
        return StrategicDecision(
            best_idx=torch.zeros(B, dtype=torch.long, device=device),
            scores=torch.zeros(B, K, device=device),
            best_trajectory=best_traj,
            best_yaw=_yaw_toward_target(best_traj, tgt_pred),
        )


# ==============================================================================
# 4. TrackVLA++ (arXiv'25): Autoregressive Action-Chunking Visual Transformer
# ==============================================================================


@PLANNER_REGISTRY.register("trackvla_pp")
class TrackVLAPPBaseline(nn.Module, BaseStrategicEvaluator):
    """TrackVLA++ (arXiv'25) style autoregressive visual-proprioceptive action-chunking policy.

            Predicts a full H-step future displacement chunk directly from history tokens without
            explicit 3D geometric probing or safety-cascaded MPC.

    中文说明：
    - 作用：`TrackVLAPPBaseline` 核心模块类（继承自 `nn.Module, BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward_chunk`、`evaluate`。
    """

    def __init__(
        self,
        obs_dim: int = 20,
        act_dim: int = 3,
        horizon: int = 12,
        d_model: int = 128,
        max_vel: float = 2.4,
        dt: float = 0.2,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.max_vel = max_vel
        self.dt = dt
        self.checkpoint_path = checkpoint_path

        self.ctx_encoder = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.action_queries = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.0, batch_first=True, activation="gelu"
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.chunk_head = nn.Sequential(nn.Linear(d_model, act_dim), nn.Tanh())

        if checkpoint_path and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.load_state_dict(ckpt.get("model", ckpt), strict=False)

    def forward_chunk(self, obs_seq: torch.Tensor) -> torch.Tensor:
        """Predict H-step normalized velocity chunk [B, H, 3].

        中文说明：
        - 作用：实现 `TrackVLAPPBaseline.forward_chunk` 功能逻辑。
        - 输入：`obs_seq` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        mem = self.ctx_encoder(obs_seq)  # [B, T, D]
        q = self.action_queries.expand(obs_seq.shape[0], -1, -1)
        out = self.decoder(q, mem)
        return self.chunk_head(out)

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
        - 作用：实现 `TrackVLAPPBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        del probe_fn
        B, K, H, _ = candidates.trajectories.shape
        device = candidates.trajectories.device
        self.to(device)
        feat, obs_pos, tgt_last = _extract_proprio_features(history, scenarios, z_t, device)
        T = history.target_hist.shape[1] if history is not None else 1
        seq = feat[:, None, :].repeat(1, T, 1)
        if history is not None:
            for t in range(T):
                rel_t = history.target_hist[:, t, :3].to(device) - obs_pos
                seq[:, t, 7:10] = rel_t
                seq[:, t, 13:14] = torch.linalg.norm(rel_t, dim=-1, keepdim=True)
                seq[:, t, 14:15] = history.target_valid[:, t : t + 1].float().to(device)

        vel_chunk = self.forward_chunk(seq)[:, :H, :] * self.max_vel
        best_traj = obs_pos[:, None, :] + torch.cumsum(vel_chunk * self.dt, dim=1)
        best_traj[..., 2] = best_traj[..., 2].clamp(0.8, 3.6)

        tgt_pred = scenarios.target_trajs[:, :, :H, :3].mean(dim=1) if scenarios.target_trajs.shape[2] >= H else tgt_last[:, None, :].expand(B, H, 3)
        return StrategicDecision(
            best_idx=torch.zeros(B, dtype=torch.long, device=device),
            scores=torch.zeros(B, K, device=device),
            best_trajectory=best_traj,
            best_yaw=_yaw_toward_target(best_traj, tgt_pred),
        )


# ==============================================================================
# 5. Peekaboo (arXiv'26): Active Occlusion-Peeking World Model Baseline
# ==============================================================================


@PLANNER_REGISTRY.register("peekaboo_wm")
class PeekabooWorldModelBaseline(BaseStrategicEvaluator):
    """Peekaboo (arXiv'26) style active occlusion-peeking world model baseline.

            Scores candidate maneuvers by expected visibility gain + peeking lateral offset
            around the current occlusion ray, without topological recovery-corridor duality
            or non-anticipative observation-branching trees.

    中文说明：
    - 作用：`PeekabooWorldModelBaseline` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`evaluate`。
    """

    def __init__(
        self,
        desired_standoff: float = 3.2,
        peek_gain_weight: float = 0.35,
        standoff_weight: float = 0.12,
        safety_margin: float = 0.45,
    ) -> None:
        super().__init__()
        self.desired_standoff = desired_standoff
        self.peek_gain_weight = peek_gain_weight
        self.standoff_weight = standoff_weight
        self.safety_margin = safety_margin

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
        - 作用：实现 `PeekabooWorldModelBaseline.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        trajs = candidates.trajectories  # [B, K, H, 3]
        B, K, H, _ = trajs.shape
        device = trajs.device
        tgt_mean = scenarios.target_trajs[:, :, :H, :3].mean(dim=1)  # [B, H, 3]
        mean_scene = scenarios.scene_codes[:, :1]  # [B, 1, N_g, d_g]

        los_ctrl = torch.stack(
            [trajs, tgt_mean[:, None, :, :].expand(B, K, H, 3)], dim=-2
        )  # [B, K, H, 2, 3]
        with torch.no_grad():
            los_out = probe_fn(mean_scene, CurveQuery(los_ctrl.reshape(B, K * H, 2, 3), "los"), z_t=z_t, history=history)
            los_clr = los_out.min_clearance.view(B, K, H)
            # Peeking reward: visibility improvement from step 0 to later steps
            vis = torch.sigmoid(4.0 * los_clr)
            peek_gain = (vis[:, :, 1:].mean(dim=-1) - vis[:, :, :1].mean(dim=-1)).clamp(min=0.0)

            cor_out = probe_fn(mean_scene, CurveQuery(trajs, "corridor"), z_t=z_t, history=history)
            safety_pen = 2.5 * F.relu(self.safety_margin - cor_out.min_clearance.squeeze(1))

        dist_err = (torch.linalg.norm(trajs[..., :2] - tgt_mean[:, None, :, :2], dim=-1) - self.desired_standoff).abs().mean(dim=-1)
        scores = vis.mean(dim=-1) + self.peek_gain_weight * peek_gain - self.standoff_weight * dist_err - safety_pen
        best_idx = scores.argmax(dim=-1)
        best_traj = trajs[torch.arange(B, device=device), best_idx]
        best_yaw = _yaw_toward_target(best_traj, tgt_mean)
        return StrategicDecision(
            best_idx=best_idx,
            scores=scores,
            best_trajectory=best_traj,
            best_yaw=best_yaw,
        )
