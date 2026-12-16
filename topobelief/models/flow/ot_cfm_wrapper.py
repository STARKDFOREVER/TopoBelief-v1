"""OT-CFM wrapper faithfully calling torchcfm matchers with target-anchored residual trajectories.

§4.2 目标条件化场景-轨迹耦合流（STC-Flow），集成平移不变锚点与 torchcfm OT/SB/I-CFM 求解器。
"""

from __future__ import annotations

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
    """Wraps `torchcfm` flow matchers (OT-CFM / I-CFM / SB-CFM) and models future target
            trajectories as residuals anchored at the last valid observed target position p^T_{last_valid}.

    中文说明：
    - 作用：`OTCFMCoupledFlow` 核心模块类（继承自 `BaseCoupledFlow`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_pack`、`_unpack`、`_anchor_origin`、`_index_context`、`_sample_conditional_flow`、`compute_loss` 等。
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

        self.cfm = None
        if matcher_type == "ot_cfm" and ExactOptimalTransportConditionalFlowMatcher is not None:
            self.cfm = ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
        elif matcher_type == "sb_cfm" and SchrodingerBridgeConditionalFlowMatcher is not None:
            self.cfm = SchrodingerBridgeConditionalFlowMatcher(sigma=max(sigma, 1e-2))
        elif ConditionalFlowMatcher is not None:
            self.cfm = ConditionalFlowMatcher(sigma=sigma)

    def _pack(self, scene: torch.Tensor, traj: torch.Tensor) -> torch.Tensor:
        """Execute `_pack`.

        中文说明：
        - 作用：实现 `OTCFMCoupledFlow._pack` 功能逻辑。
        - 输入：`scene` (torch.Tensor)、`traj` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        B = scene.shape[0]
        return torch.cat([scene.reshape(B, -1), traj.reshape(B, -1)], dim=-1)

    def _unpack(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute `_unpack`.

        中文说明：
        - 作用：实现 `OTCFMCoupledFlow._unpack` 功能逻辑。
        - 输入：`u` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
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
        """Return last valid observed target 3D position [B, 1, 3] for target-anchored residual modeling.

        中文说明：
        - 作用：实现 `OTCFMCoupledFlow._anchor_origin` 功能逻辑。
        - 输入：`target_hist` (Optional[torch.Tensor])、`device` (torch.device)、`dtype` (torch.dtype)、`B` (int)、`target_valid` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if target_hist is None:
            return torch.zeros(B, 1, 3, device=device, dtype=dtype)
        if target_valid is None:
            return target_hist[:, -1:, :3]
        T = target_hist.shape[1]
        valid_bool = target_valid.to(dtype=torch.bool)
        t_idx = torch.arange(T, device=target_hist.device).view(1, T).expand(B, T)
        masked_idx = torch.where(valid_bool, t_idx, torch.full_like(t_idx, -1))
        last_valid_idx = masked_idx.max(dim=1).values  # [B], -1 if all frames occluded
        any_valid = last_valid_idx >= 0
        safe_idx = torch.where(any_valid, last_valid_idx, torch.full_like(last_valid_idx, T - 1))
        gather_idx = safe_idx.view(B, 1, 1).expand(B, 1, 3)
        return torch.gather(target_hist[..., :3], dim=1, index=gather_idx)

    @staticmethod
    def _index_context(z_t: LatentContext, idx: torch.Tensor) -> LatentContext:
        """Execute `_index_context`.

        中文说明：
        - 作用：实现 `OTCFMCoupledFlow._index_context` 功能逻辑。
        - 输入：`z_t` (LatentContext)、`idx` (torch.Tensor)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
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
        """Execute `_sample_conditional_flow`.

        中文说明：
        - 作用：实现 `OTCFMCoupledFlow._sample_conditional_flow` 功能逻辑。
        - 输入：`u0` (torch.Tensor)、`u1` (torch.Tensor)、`z_t` (LatentContext)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor, LatentContext, Optional[torch.Tensor], Optional[torch.Tensor]]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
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
        """Execute `compute_loss`.

        中文说明：
        - 作用：实现 `OTCFMCoupledFlow.compute_loss` 功能逻辑。
        - 输入：`gt_scene_codes` (torch.Tensor)、`gt_target_trajs` (torch.Tensor)、`z_t` (LatentContext)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, Dict[str, torch.Tensor]]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；按配置权重加权聚合各子项损失并返回标量总损失及分项指标字典。
        """
        B = gt_scene_codes.shape[0]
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
        pred_v_scene, pred_v_traj = self.velocity_field(scene_s, traj_s, t, z_a, th_a, tv_a)

        loss_scene = F.mse_loss(pred_v_scene, gt_v_scene)
        loss_traj = F.mse_loss(pred_v_traj, gt_v_traj)
        total = self.scene_loss_weight * loss_scene + self.traj_loss_weight * loss_traj
        return total, {
            "flow/total": total.detach(),
            "flow/scene_mse": loss_scene.detach(),
            "flow/traj_mse": loss_traj.detach(),
        }

    @torch.no_grad()
    def sample(
        self,
        z_t: LatentContext,
        num_scenarios: int = 16,
        ode_steps: int = 4,
        target_hist: Optional[torch.Tensor] = None,
        target_valid: Optional[torch.Tensor] = None,
    ) -> CoupledScenarios:
        """Execute `sample`.

        中文说明：
        - 作用：执行 `OTCFMCoupledFlow.sample` 条件多模态采样。
        - 输入：`z_t` (LatentContext)、`num_scenarios` (int)、`ode_steps` (int)、`target_hist` (Optional[torch.Tensor])、`target_valid` (Optional[torch.Tensor])。
        - 输出：`CoupledScenarios` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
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

        dt = 1.0 / float(max(ode_steps, 1))
        for step in range(ode_steps):
            s_cur = torch.full((BS,), step * dt, device=device, dtype=dtype)
            vs1, vt1 = self.velocity_field(scene, traj, s_cur, z_exp, th_exp, tv_exp)
            if self.solver == "midpoint":
                s_mid = torch.full((BS,), (step + 0.5) * dt, device=device, dtype=dtype)
                vs_mid, vt_mid = self.velocity_field(
                    scene + 0.5 * dt * vs1, traj + 0.5 * dt * vt1, s_mid, z_exp, th_exp, tv_exp
                )
                scene = scene + dt * vs_mid
                traj = traj + dt * vt_mid
            elif self.solver == "heun":
                s_next = torch.full((BS,), min((step + 1) * dt, 1.0), device=device, dtype=dtype)
                vs2, vt2 = self.velocity_field(
                    scene + dt * vs1, traj + dt * vt1, s_next, z_exp, th_exp, tv_exp
                )
                scene = scene + 0.5 * dt * (vs1 + vs2)
                traj = traj + 0.5 * dt * (vt1 + vt2)
            else:
                scene = scene + dt * vs1
                traj = traj + dt * vt1

        # Add last valid observed target anchor back to obtain world-frame future target trajectories
        anchor = self._anchor_origin(target_hist, device, dtype, B, target_valid=target_valid)  # [B, 1, 3]
        traj_world = traj.reshape(B, num_scenarios, self.horizon, self.traj_dim)
        traj_world[..., :3] = traj_world[..., :3] + anchor.unsqueeze(1)

        return CoupledScenarios(
            scene_codes=scene.reshape(B, num_scenarios, self.num_scene_tokens, self.scene_dim),
            target_trajs=traj_world,
        )
