"""OT-CFM + Logit-Normal Timing + Shortcut / Self-Consistency Flow wrapper with target-anchored residual trajectories.

§4.2 目标条件化场景-轨迹耦合流（STC-Flow）：集成平移不变锚点、Logit-Normal 时间采样、
torchcfm OT/SB/I-CFM、Shortcut 自洽流蒸馏（1–2 步快速采样）与运动学一致性约束。
"""

from __future__ import annotations

import inspect
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from topobelief.core.registry import FLOW_MODEL_REGISTRY
from topobelief.core.types import CoupledScenarios, LatentContext
from topobelief.models.flow.base import BaseCoupledFlow, BaseCoupledVelocityField

try:
    from torchcfm.conditional_flow_matching import (
        ConditionalFlowMatcher,
        ExactOptimalTransportConditionalFlowMatcher,
        SchrodingerBridgeConditionalFlowMatcher,
    )
except ImportError:  # pragma: no cover
    ConditionalFlowMatcher = None
    ExactOptimalTransportConditionalFlowMatcher = None
    SchrodingerBridgeConditionalFlowMatcher = None


@FLOW_MODEL_REGISTRY.register("ot_cfm_coupled_flow")
class OTCFMCoupledFlow(BaseCoupledFlow):
    """Wraps `torchcfm` flow matchers with logit-normal time sampling, Shortcut self-consistency distillation,
    and RK2 midpoint / Heun / Shortcut ODE solvers.

    中文说明：
    - 作用：`OTCFMCoupledFlow` 封装耦合场景-轨迹 OT-CFM、Logit-Normal 时间采样、Shortcut 自洽流蒸馏与多步/少步 ODE 采样。
    - 核心方法：`compute_loss`、`sample`。
    """

    def __init__(
        self,
        velocity_field: BaseCoupledVelocityField,
        num_scene_tokens: int = 32,
        scene_dim: int = 128,
        horizon: int = 12,
        traj_dim: int = 6,
        sigma: float = 0.0,
        matcher_type: str = "ot_cfm",
        scene_loss_weight: float = 1.0,
        traj_loss_weight: float = 1.0,
        solver: str = "midpoint",
        time_sampling: str = "logit_normal",
        shortcut_weight: float = 0.25,
        shortcut_min_dt: float = 0.125,
        kinematic_weight: float = 0.1,
        traj_dt: float = 0.15,
    ) -> None:
        super().__init__()
        self.velocity_field = velocity_field
        self.num_scene_tokens = num_scene_tokens
        self.scene_dim = scene_dim
        self.horizon = horizon
        self.traj_dim = traj_dim
        self.sigma = sigma
        self.scene_loss_weight = scene_loss_weight
        self.traj_loss_weight = traj_loss_weight
        self.solver = solver
        self.time_sampling = time_sampling
        self.shortcut_weight = float(shortcut_weight)
        self.shortcut_min_dt = float(shortcut_min_dt)
        self.kinematic_weight = float(kinematic_weight)
        self.traj_dt = float(traj_dt)

        sig = inspect.signature(velocity_field.forward)
        self._supports_step_size = "step_size" in sig.parameters

        self.cfm = None
        if matcher_type == "ot_cfm" and ExactOptimalTransportConditionalFlowMatcher is not None:
            self.cfm = ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
        elif matcher_type == "sb_cfm" and SchrodingerBridgeConditionalFlowMatcher is not None:
            self.cfm = SchrodingerBridgeConditionalFlowMatcher(sigma=max(sigma, 1e-2))
        elif ConditionalFlowMatcher is not None:
            self.cfm = ConditionalFlowMatcher(sigma=sigma)

    def _call_vf(
        self,
        scene_s: torch.Tensor,
        traj_s: torch.Tensor,
        s: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor],
        target_valid: Optional[torch.Tensor],
        step_size: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._supports_step_size:
            return self.velocity_field(
                scene_s, traj_s, s, z_t, target_hist, target_valid, step_size=step_size
            )
        return self.velocity_field(scene_s, traj_s, s, z_t, target_hist, target_valid)

    def _pack(self, scene: torch.Tensor, traj: torch.Tensor) -> torch.Tensor:
        B = scene.shape[0]
        return torch.cat([scene.reshape(B, -1), traj.reshape(B, -1)], dim=-1)

    def _unpack(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = u.shape[0]
        s_size = self.num_scene_tokens * self.scene_dim
        scene = u[:, :s_size].reshape(B, self.num_scene_tokens, self.scene_dim)
        traj = u[:, s_size:].reshape(B, self.horizon, self.traj_dim)
        return scene, traj

    @staticmethod
    def _anchor_origin(
        target_hist: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        B: int,
        target_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if target_hist is None:
            return torch.zeros(B, 1, 3, device=device, dtype=dtype)
        if target_valid is None:
            return target_hist[:, -1:, :3]
        T = target_hist.shape[1]
        valid_bool = target_valid.to(dtype=torch.bool)
        t_idx = torch.arange(T, device=target_hist.device).view(1, T).expand(B, T)
        masked_idx = torch.where(valid_bool, t_idx, torch.full_like(t_idx, -1))
        last_valid_idx = masked_idx.max(dim=1).values
        any_valid = last_valid_idx >= 0
        safe_idx = torch.where(any_valid, last_valid_idx, torch.full_like(last_valid_idx, T - 1))
        gather_idx = safe_idx.view(B, 1, 1).expand(B, 1, 3)
        return torch.gather(target_hist[..., :3], dim=1, index=gather_idx)

    @staticmethod
    def _index_context(z_t: LatentContext, idx: torch.Tensor) -> LatentContext:
        return LatentContext(
            tokens=z_t.tokens[idx],
            spatial_coords=z_t.spatial_coords[idx],
            feature_map=z_t.feature_map[idx] if z_t.feature_map is not None else None,
            static_token_mask=(
                z_t.static_token_mask[idx] if z_t.static_token_mask is not None else None
            ),
        )

    def _sample_time(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.time_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(B, device=device, dtype=dtype)).clamp(1e-4, 1.0 - 1e-4)
        return torch.rand(B, device=device, dtype=dtype)

    def _sample_conditional_flow(
        self,
        u0: torch.Tensor,
        u1: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor],
        target_valid: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, LatentContext, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B = u1.shape[0]
        device = u1.device

        if self.cfm is not None and B > 1:
            batch_idx = torch.arange(B, device=device, dtype=torch.long)
            if hasattr(self.cfm, "guided_sample_location_and_conditional_flow"):
                t, ut, target_v, _, y1_idx = self.cfm.guided_sample_location_and_conditional_flow(
                    u0, u1, y0=None, y1=batch_idx
                )
                j = y1_idx.long().to(device)
                return (
                    t,
                    ut,
                    target_v,
                    self._index_context(z_t, j),
                    target_hist[j] if target_hist is not None else None,
                    target_valid[j] if target_valid is not None else None,
                )

            if hasattr(self.cfm, "ot_sampler"):
                pi = self.cfm.ot_sampler.get_map(u0, u1)
                i_idx, j_idx = self.cfm.ot_sampler.sample_map(pi, B, replace=False)
                i_t = torch.as_tensor(i_idx, device=device, dtype=torch.long)
                j_t = torch.as_tensor(j_idx, device=device, dtype=torch.long)
                u0_p, u1_p = u0[i_t], u1[j_t]
                t = self._sample_time(B, device, u1.dtype)
                mu_t = self.cfm.compute_mu_t(u0_p, u1_p, t)
                sigma_t = self.cfm.compute_sigma_t(t)
                ut = mu_t + (sigma_t * torch.randn_like(u1_p) if self.sigma > 0.0 else 0.0)
                target_v = self.cfm.compute_conditional_flow(u0_p, u1_p, t, ut)
                return (
                    t,
                    ut,
                    target_v,
                    self._index_context(z_t, j_t),
                    target_hist[j_t] if target_hist is not None else None,
                    target_valid[j_t] if target_valid is not None else None,
                )

            t, ut, target_v = self.cfm.sample_location_and_conditional_flow(u0, u1)
            return t, ut, target_v, z_t, target_hist, target_valid

        t = self._sample_time(B, device, u1.dtype)
        ut = (1.0 - t.unsqueeze(-1)) * u0 + t.unsqueeze(-1) * u1
        return t, ut, u1 - u0, z_t, target_hist, target_valid

    def compute_loss(
        self,
        gt_scene_codes: torch.Tensor,
        gt_target_trajs: torch.Tensor,
        z_t: LatentContext,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = gt_scene_codes.shape[0]
        device, dtype = gt_scene_codes.device, gt_scene_codes.dtype
        anchor = self._anchor_origin(
            target_hist, gt_target_trajs.device, gt_target_trajs.dtype, B, target_valid=target_valid
        )
        rel_trajs = gt_target_trajs.clone()
        rel_trajs[..., :3] = rel_trajs[..., :3] - anchor

        u1 = self._pack(gt_scene_codes, rel_trajs)
        u0 = torch.randn_like(u1)
        t, ut, target_v, z_a, th_a, tv_a = self._sample_conditional_flow(
            u0, u1, z_t, target_hist, target_valid
        )

        scene_s, traj_s = self._unpack(ut)
        gt_v_scene, gt_v_traj = self._unpack(target_v)
        zero_step = torch.zeros_like(t)
        pred_v_scene, pred_v_traj = self._call_vf(
            scene_s, traj_s, t, z_a, th_a, tv_a, step_size=zero_step
        )

        loss_scene = F.mse_loss(pred_v_scene, gt_v_scene)
        loss_traj = F.mse_loss(pred_v_traj, gt_v_traj)
        total = self.scene_loss_weight * loss_scene + self.traj_loss_weight * loss_traj
        metrics: Dict[str, torch.Tensor] = {
            "flow/scene_mse": loss_scene.detach(),
            "flow/traj_mse": loss_traj.detach(),
        }

        if self.kinematic_weight > 0.0 and self.horizon >= 2 and self.traj_dim >= 6:
            rem_t = (1.0 - t).view(B, 1, 1)
            traj_x1_hat = traj_s + rem_t * pred_v_traj
            pos_hat = traj_x1_hat[..., :3]
            vel_hat = traj_x1_hat[..., 3:6]
            fd_vel = (pos_hat[:, 1:] - pos_hat[:, :-1]) / max(self.traj_dt, 1e-3)
            mid_vel = 0.5 * (vel_hat[:, 1:] + vel_hat[:, :-1])
            loss_kin = F.smooth_l1_loss(fd_vel, mid_vel)
            total = total + self.kinematic_weight * loss_kin
            metrics["flow/kinematic"] = loss_kin.detach()

        if self.shortcut_weight > 0.0 and self._supports_step_size:
            cand_d = torch.tensor(
                [self.shortcut_min_dt, min(2.0 * self.shortcut_min_dt, 0.5), 0.5],
                device=device,
                dtype=dtype,
            )
            d_idx = torch.randint(0, cand_d.numel(), (B,), device=device)
            d_step = cand_d[d_idx]
            d_double = (2.0 * d_step).clamp(max=1.0)
            d_half = 0.5 * d_double
            max_s = (1.0 - d_double).clamp(min=0.0)
            s_sc = torch.rand(B, device=device, dtype=dtype) * max_s
            u_sc = (1.0 - s_sc.unsqueeze(-1)) * u0 + s_sc.unsqueeze(-1) * u1
            sc_scene, sc_traj = self._unpack(u_sc)

            with torch.no_grad():
                v1_s, v1_t = self._call_vf(
                    sc_scene, sc_traj, s_sc, z_t, target_hist, target_valid, step_size=d_half
                )
                dh_s = d_half.view(B, 1, 1)
                mid_scene = sc_scene + dh_s * v1_s
                mid_traj = sc_traj + dh_s * v1_t
                v2_s, v2_t = self._call_vf(
                    mid_scene,
                    mid_traj,
                    (s_sc + d_half).clamp(max=1.0),
                    z_t,
                    target_hist,
                    target_valid,
                    step_size=d_half,
                )
                target_sc_s = 0.5 * (v1_s + v2_s)
                target_sc_t = 0.5 * (v1_t + v2_t)

            pred_sc_s, pred_sc_t = self._call_vf(
                sc_scene, sc_traj, s_sc, z_t, target_hist, target_valid, step_size=d_double
            )
            loss_sc = F.mse_loss(pred_sc_s, target_sc_s) + F.mse_loss(pred_sc_t, target_sc_t)
            total = total + self.shortcut_weight * loss_sc
            metrics["flow/shortcut_sc"] = loss_sc.detach()

        metrics["flow/total"] = total.detach()
        return total, metrics

    @torch.no_grad()
    def sample(
        self,
        z_t: LatentContext,
        num_scenarios: int = 16,
        ode_steps: int = 4,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> CoupledScenarios:
        B = z_t.tokens.shape[0]
        device = z_t.tokens.device
        dtype = z_t.tokens.dtype
        BS = B * num_scenarios

        tokens_exp = (
            z_t.tokens[:, None].expand(B, num_scenarios, -1, -1).reshape(BS, *z_t.tokens.shape[1:])
        )
        coords_exp = (
            z_t.spatial_coords[:, None]
            .expand(B, num_scenarios, -1, -1)
            .reshape(BS, *z_t.spatial_coords.shape[1:])
        )
        z_exp = LatentContext(tokens=tokens_exp, spatial_coords=coords_exp)
        th_exp = (
            target_hist[:, None].expand(B, num_scenarios, -1, -1).reshape(BS, *target_hist.shape[1:])
            if target_hist is not None
            else None
        )
        tv_exp = (
            target_valid[:, None].expand(B, num_scenarios, -1).reshape(BS, *target_valid.shape[1:])
            if target_valid is not None
            else None
        )

        scene = torch.randn(BS, self.num_scene_tokens, self.scene_dim, device=device, dtype=dtype)
        traj = torch.randn(BS, self.horizon, self.traj_dim, device=device, dtype=dtype)

        n_steps = max(int(ode_steps), 1)
        dt = 1.0 / float(n_steps)
        dt_tensor = torch.full((BS,), dt, device=device, dtype=dtype)
        zero_step = torch.zeros((BS,), device=device, dtype=dtype)

        for step in range(n_steps):
            s_cur = torch.full((BS,), step * dt, device=device, dtype=dtype)
            if self.solver == "shortcut" and self._supports_step_size:
                vs1, vt1 = self._call_vf(scene, traj, s_cur, z_exp, th_exp, tv_exp, step_size=dt_tensor)
                scene = scene + dt * vs1
                traj = traj + dt * vt1
            elif self.solver == "midpoint":
                vs1, vt1 = self._call_vf(scene, traj, s_cur, z_exp, th_exp, tv_exp, step_size=zero_step)
                s_mid = torch.full((BS,), (step + 0.5) * dt, device=device, dtype=dtype)
                vs_mid, vt_mid = self._call_vf(
                    scene + 0.5 * dt * vs1,
                    traj + 0.5 * dt * vt1,
                    s_mid,
                    z_exp,
                    th_exp,
                    tv_exp,
                    step_size=zero_step,
                )
                scene = scene + dt * vs_mid
                traj = traj + dt * vt_mid
            elif self.solver == "heun":
                vs1, vt1 = self._call_vf(scene, traj, s_cur, z_exp, th_exp, tv_exp, step_size=zero_step)
                s_next = torch.full((BS,), min((step + 1) * dt, 1.0), device=device, dtype=dtype)
                vs2, vt2 = self._call_vf(
                    scene + dt * vs1,
                    traj + dt * vt1,
                    s_next,
                    z_exp,
                    th_exp,
                    tv_exp,
                    step_size=zero_step,
                )
                scene = scene + 0.5 * dt * (vs1 + vs2)
                traj = traj + 0.5 * dt * (vt1 + vt2)
            else:
                vs1, vt1 = self._call_vf(scene, traj, s_cur, z_exp, th_exp, tv_exp, step_size=zero_step)
                scene = scene + dt * vs1
                traj = traj + dt * vt1

        anchor = self._anchor_origin(target_hist, device, dtype, B, target_valid=target_valid)
        traj_world = traj.reshape(B, num_scenarios, self.horizon, self.traj_dim)
        traj_world[..., :3] = traj_world[..., :3] + anchor.unsqueeze(1)

        return CoupledScenarios(
            scene_codes=scene.reshape(B, num_scenarios, self.num_scene_tokens, self.scene_dim),
            target_trajs=traj_world,
        )
