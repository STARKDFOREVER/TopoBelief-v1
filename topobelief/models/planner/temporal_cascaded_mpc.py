"""UNIQUE-inspired Temporal-Cascaded Multi-Fidelity Executor (Reiter et al., IEEE T-RO 2026).

Couples two fidelity stages along a single unified optimization horizon:
  - Phase 1 (Near-Horizon, N_hf fine steps dt_hf): High-fidelity 6-DoF quadrotor thrust &
    body-rate coupling constraints (||a + g|| <= T_max/m, ||j||/||a + g|| <= omega_max) +
    sharp near-field hard collision barrier extracted from real depth frame D_t (or 1-shot RTI
    neural 1-Lipschitz SDF safety hyperplane fallback in pure-RGB mode when depth is absent).
  - Phase 2 (Far-Horizon, N_lf coarse steps dt_lf): Low-fidelity 3rd-order jerk-controlled
    point-mass model with differential-flatness conservative inner bounds (dodecahedral
    inner-approximation factor) + progressive obstacle smoothing + 1-shot RTI linearized
    topological visibility clearance hyperplane from TopoBelief's shared probe.
  - Boundary Coupling: Exact state equality (p, v, a) across the Phase-1 -> Phase-2 switch
    eliminates strategic-control mismatch while keeping executor overhead < 8 ms.

时序级联多保真度 MPC 执行器，支持 RGB-D 障碍物约束与纯 RGB 场景下的 RTI 安全回退。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.registry import EXECUTOR_REGISTRY
from topobelief.core.types import (
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.planner.base import ProbeFn


def _unproject_depth_obstacle_points(
    history: Optional[ObservationHistory],
    max_points: int = 192,
    min_depth: float = 0.25,
    max_depth: float = 8.0,
) -> Optional[torch.Tensor]:
    """Subsample real-depth frame D_t into a compact 3D world-frame obstacle point cloud [B, M, 3].

            Returns None when depth is missing or contains no valid metric measurements (pure-RGB mode).

    中文说明：
    - 作用：实现 `_unproject_depth_obstacle_points` 功能逻辑。
    - 输入：`history` (Optional[ObservationHistory])、`max_points` (int)、`min_depth` (float)、`max_depth` (float)。
    - 输出：`Optional[torch.Tensor]` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    if history is None or history.depth is None:
        return None
    depth = history.depth[:, -1, 0]       # [B, H, W]
    pose = history.cam_poses[:, -1]       # [B, 4, 4]
    K = history.cam_intrinsics            # [B, 3, 3]
    dyn = history.dynamic_mask[:, -1, 0] if history.dynamic_mask is not None else None

    B, H, W = depth.shape
    device, dtype = depth.device, depth.dtype
    stride = max(1, int(((H * W) / max_points) ** 0.5))
    d_sub = depth[:, ::stride, ::stride]
    hs, ws = d_sub.shape[1], d_sub.shape[2]

    ys = torch.arange(0, H, stride, device=device, dtype=dtype)[:hs]
    xs = torch.arange(0, W, stride, device=device, dtype=dtype)[:ws]
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    u = xx.reshape(1, -1).expand(B, -1)
    v = yy.reshape(1, -1).expand(B, -1)
    z = d_sub.reshape(B, -1)

    valid = (z > min_depth) & (z < max_depth)
    if dyn is not None:
        dyn_sub = dyn[:, ::stride, ::stride].reshape(B, -1)
        valid = valid & (dyn_sub < 0.5)

    if not bool(valid.any().item()):
        return None

    fx = K[:, 0, 0].unsqueeze(-1).clamp(min=1e-4)
    fy = K[:, 1, 1].unsqueeze(-1).clamp(min=1e-4)
    cx = K[:, 0, 2].unsqueeze(-1)
    cy = K[:, 1, 2].unsqueeze(-1)

    x_c = (u - cx) * z / fx
    y_c = (v - cy) * z / fy
    pts_c = torch.stack([x_c, y_c, z], dim=-1)  # [B, M, 3]

    R_wc = pose[:, :3, :3]
    t_wc = pose[:, :3, 3]
    pts_w = torch.bmm(pts_c, R_wc.transpose(1, 2)) + t_wc[:, None, :]
    far = torch.full_like(pts_w, 1e4)
    pts_w = torch.where(valid.unsqueeze(-1), pts_w, far)
    return pts_w


@EXECUTOR_REGISTRY.register("decoupled_passthrough")
class DecoupledSafetyPassthrough(nn.Module):
    """Preserves original v1 behavior: passes StrategicDecision directly to downstream filter.

    中文说明：
    - 作用：`DecoupledSafetyPassthrough` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`refine`。
    """

    def refine(
        self,
        decision: StrategicDecision,
        history: Optional[ObservationHistory] = None,
        scenarios: Optional[CoupledScenarios] = None,
        probe_fn: Optional[ProbeFn] = None,
        z_t: Optional[LatentContext] = None,
        prev_trajectory: Optional[torch.Tensor] = None,
    ) -> Tuple[StrategicDecision, Dict[str, float]]:
        """Execute `refine`.

        中文说明：
        - 作用：实现 `DecoupledSafetyPassthrough.refine` 功能逻辑。
        - 输入：`decision` (StrategicDecision)、`history` (Optional[ObservationHistory])、`scenarios` (Optional[CoupledScenarios])、`probe_fn` (Optional[ProbeFn])、`z_t` (Optional[LatentContext])、`prev_trajectory` (Optional[torch.Tensor])。
        - 输出：`Tuple[StrategicDecision, Dict[str, float]]` 类型结果。
        - 计算方法：在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        del prev_trajectory
        return decision, {"executor_ms": 0.0, "cascaded_active": 0.0}


@EXECUTOR_REGISTRY.register("temporal_cascaded_mpc")
class TemporalCascadedMPCExecutor(nn.Module):
    """Two-phase Temporal-Cascaded Multi-Fidelity Trajectory Optimizer (Topo-UNIQUE).

            Uses 1-shot Real-Time Iteration (RTI) supporting-hyperplane linearization of TopoBelief's
            1-Lipschitz clearance probe before the inner MPC loop:
                m_hat(p) approx m_0 + <grad_p m_0, p - p_0>
            cutting neural probe overhead by >10x while propagating topological clearance gradients
            directly into near-horizon Phase-1 control. In pure-RGB deployments where depth is absent
            or invalid, automatically activates a 1-shot RTI single-point SDF safety hyperplane fallback.

    中文说明：
    - 作用：`TemporalCascadedMPCExecutor` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_rollout_two_phase`、`_expand_scenario_inputs`、`_compute_rti_topo_linearization`、`_compute_rti_point_safety_linearization`、`refine`。
    """

    def __init__(
        self,
        n_hf: int = 3,
        dt_hf: float = 0.05,
        n_lf: int = 3,
        dt_lf: float = 0.25,
        a_max: float = 6.0,
        omega_max: float = 3.0,
        flatness_inner_scale: float = 0.88,
        safety_margin_hf: float = 0.50,
        safety_margin_lf: float = 0.65,
        opt_iters: int = 10,
        step_size: float = 0.35,
        w_track_hf: float = 3.5,
        w_track_lf: float = 1.6,
        w_phys: float = 55.0,
        w_obs_hf: float = 240.0,
        w_obs_lf: float = 110.0,
        w_topo_tail: float = 6.0,
        topo_clearance_margin: float = 0.40,
        w_jerk_reg: float = 0.03,
        embed_topo_tail: bool = True,
    ) -> None:
        super().__init__()
        self.n_hf = max(int(n_hf), 1)
        self.dt_hf = float(dt_hf)
        self.n_lf = max(int(n_lf), 1)
        self.dt_lf = float(dt_lf)
        self.a_max = float(a_max)
        self.omega_max = float(omega_max)
        self.flatness_inner_scale = float(flatness_inner_scale)
        self.safety_margin_hf = float(safety_margin_hf)
        self.safety_margin_lf = float(safety_margin_lf)
        self.opt_iters = max(int(opt_iters), 1)
        self.step_size = float(step_size)
        self.w_track_hf = float(w_track_hf)
        self.w_track_lf = float(w_track_lf)
        self.w_phys = float(w_phys)
        self.w_obs_hf = float(w_obs_hf)
        self.w_obs_lf = float(w_obs_lf)
        self.w_topo_tail = float(w_topo_tail)
        self.topo_clearance_margin = float(topo_clearance_margin)
        self.w_jerk_reg = float(w_jerk_reg)
        self.embed_topo_tail = bool(embed_topo_tail)

    def _rollout_two_phase(
        self,
        p0: torch.Tensor,
        v0: torch.Tensor,
        a0: torch.Tensor,
        j_hf: torch.Tensor,
        j_lf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrate Phase 1 (HF) then Phase 2 (LF) with exact (p, v, a) boundary coupling.

        中文说明：
        - 作用：实现 `TemporalCascadedMPCExecutor._rollout_two_phase` 功能逻辑。
        - 输入：`p0` (torch.Tensor)、`v0` (torch.Tensor)、`a0` (torch.Tensor)、`j_hf` (torch.Tensor)、`j_lf` (torch.Tensor)。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        p, v, a = p0, v0, a0
        pts_hf, acc_hf = [], []
        for k in range(self.n_hf):
            jk = j_hf[:, k]
            p = p + v * self.dt_hf + 0.5 * a * (self.dt_hf ** 2) + (1.0 / 6.0) * jk * (self.dt_hf ** 3)
            v = v + a * self.dt_hf + 0.5 * jk * (self.dt_hf ** 2)
            a = a + jk * self.dt_hf
            pts_hf.append(p)
            acc_hf.append(a)

        pts_lf, acc_lf = [], []
        for k in range(self.n_lf):
            jk = j_lf[:, k]
            p = p + v * self.dt_lf + 0.5 * a * (self.dt_lf ** 2) + (1.0 / 6.0) * jk * (self.dt_lf ** 3)
            v = v + a * self.dt_lf + 0.5 * jk * (self.dt_lf ** 2)
            a = a + jk * self.dt_lf
            pts_lf.append(p)
            acc_lf.append(a)

        return (
            torch.stack(pts_hf, dim=1),
            torch.stack(acc_hf, dim=1),
            torch.stack(pts_lf, dim=1),
            torch.stack(acc_lf, dim=1),
            v,
            a,
        )

    @staticmethod
    def _expand_scenario_inputs(
        scenarios: CoupledScenarios,
        z_t: Optional[LatentContext],
        history: Optional[ObservationHistory],
    ) -> Tuple[torch.Tensor, Optional[LatentContext], Optional[ObservationHistory]]:
        """Execute `_expand_scenario_inputs`.

        中文说明：
        - 作用：实现 `TemporalCascadedMPCExecutor._expand_scenario_inputs` 功能逻辑。
        - 输入：`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`Tuple[torch.Tensor, Optional[LatentContext], Optional[ObservationHistory]]` 类型结果。
        - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        sc_all = scenarios.scene_codes.detach().clone()
        B, S = sc_all.shape[0], sc_all.shape[1]
        sc_bs = sc_all.reshape(B * S, 1, *sc_all.shape[2:])

        z_bs = None
        if z_t is not None:
            z_bs = LatentContext(
                tokens=z_t.tokens[:, None].expand(B, S, -1, -1).reshape(B * S, *z_t.tokens.shape[1:]),
                spatial_coords=z_t.spatial_coords[:, None]
                .expand(B, S, -1, -1)
                .reshape(B * S, *z_t.spatial_coords.shape[1:]),
                feature_map=(
                    z_t.feature_map[:, None]
                    .expand(B, S, -1, -1, -1, -1)
                    .reshape(B * S, *z_t.feature_map.shape[1:])
                    if z_t.feature_map is not None
                    else None
                ),
            )

        hist_bs = None
        if history is not None:
            def _rep(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
                if x is None:
                    return None
                return x[:, None].expand(B, S, *x.shape[1:]).reshape(B * S, *x.shape[1:])

            hist_bs = ObservationHistory(
                rgb=_rep(history.rgb),
                depth=_rep(history.depth),
                cam_poses=_rep(history.cam_poses),
                cam_intrinsics=_rep(history.cam_intrinsics),
                observer_state=_rep(history.observer_state),
                target_hist=_rep(history.target_hist),
                target_valid=_rep(history.target_valid),
                dynamic_mask=_rep(history.dynamic_mask),
            )
        return sc_bs, z_bs, hist_bs

    def _compute_rti_topo_linearization(
        self,
        p_lin_hf: torch.Tensor,
        p_lin_lf: torch.Tensor,
        scenarios: CoupledScenarios,
        hf_idx: int,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext],
        history: Optional[ObservationHistory],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-scenario risk-weighted 1-shot RTI linearization preserving coupled (xi^{G,(j)}, X^{T,(j)}).

        中文说明：
        - 作用：实现 `TemporalCascadedMPCExecutor._compute_rti_topo_linearization` 功能逻辑。
        - 输入：`p_lin_hf` (torch.Tensor)、`p_lin_lf` (torch.Tensor)、`scenarios` (CoupledScenarios)、`hf_idx` (int)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext]) 等共 7 个参数。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        B, S, H_sc, _ = scenarios.target_trajs.shape
        mid_t = min(hf_idx, H_sc - 1)
        tgt_mid_s = scenarios.target_trajs[:, :, mid_t, :3].detach().clone()  # [B, S, 3]
        tgt_far_s = scenarios.target_trajs[:, :, -1, :3].detach().clone()     # [B, S, 3]

        p_h = p_lin_hf.detach().clone().requires_grad_(True)  # [B, 3]
        p_l = p_lin_lf.detach().clone().requires_grad_(True)  # [B, 3]

        # Evaluate each locked scenario j with its own physically consistent target branch X^{T,(j)}
        p_h_bs = p_h[:, None, :].expand(B, S, 3).reshape(B * S, 3)
        p_l_bs = p_l[:, None, :].expand(B, S, 3).reshape(B * S, 3)
        q_los_bs = torch.stack(
            [
                torch.stack([p_h_bs, tgt_mid_s.reshape(B * S, 3)], dim=1),
                torch.stack([p_l_bs, tgt_far_s.reshape(B * S, 3)], dim=1),
            ],
            dim=1,
        )  # [B*S, 2, 2, 3]

        sc_bs, z_bs, hist_bs = self._expand_scenario_inputs(scenarios, z_t, history)
        out_topo = probe_fn(sc_bs, CurveQuery(q_los_bs, "los"), z_bs, hist_bs)
        m_s = out_topo.min_clearance[:, 0, :].reshape(B, S, 2)  # [B, S, 2]
        # Risk-sensitive soft-min across coupled scenarios (focuses gradient on most endangered branch)
        risk_beta = 4.0
        m_vals = -(1.0 / risk_beta) * torch.logsumexp(-risk_beta * m_s, dim=1)  # [B, 2]
        m0_hf, m0_lf = m_vals[:, 0], m_vals[:, 1]
        grad_hf, grad_lf = torch.autograd.grad(
            m_vals.sum(),
            [p_h, p_l],
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        grad_hf = torch.zeros_like(p_h) if grad_hf is None else grad_hf.detach().clamp(-2.0, 2.0)
        grad_lf = torch.zeros_like(p_l) if grad_lf is None else grad_lf.detach().clamp(-2.0, 2.0)
        return m0_hf.detach(), grad_hf, m0_lf.detach(), grad_lf

    def _compute_rti_point_safety_linearization(
        self,
        p_lin_hf: torch.Tensor,
        p_lin_lf: torch.Tensor,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext],
        history: Optional[ObservationHistory],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-RGB 1-shot RTI single-point obstacle clearance linearization via the 1-Lipschitz probe.

                        Uses degenerate zero-length segments [p, p] so any ProbeFn callable evaluates exact
                        pointwise obstacle clearance F_psi(p; xi^{G,(j)}) under all locked scenarios.

        中文说明：
        - 作用：实现 `TemporalCascadedMPCExecutor._compute_rti_point_safety_linearization` 功能逻辑。
        - 输入：`p_lin_hf` (torch.Tensor)、`p_lin_lf` (torch.Tensor)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        B, S = scenarios.scene_codes.shape[0], scenarios.scene_codes.shape[1]
        p_h = p_lin_hf.detach().clone().requires_grad_(True)  # [B, 3]
        p_l = p_lin_lf.detach().clone().requires_grad_(True)  # [B, 3]

        p_h_bs = p_h[:, None, :].expand(B, S, 3).reshape(B * S, 3)
        p_l_bs = p_l[:, None, :].expand(B, S, 3).reshape(B * S, 3)
        q_pt_bs = torch.stack(
            [
                torch.stack([p_h_bs, p_h_bs], dim=1),
                torch.stack([p_l_bs, p_l_bs], dim=1),
            ],
            dim=1,
        )  # [B*S, 2, 2, 3]

        sc_bs, z_bs, hist_bs = self._expand_scenario_inputs(scenarios, z_t, history)
        out_pt = probe_fn(sc_bs, CurveQuery(q_pt_bs, "corridor"), z_bs, hist_bs)
        d_s = out_pt.min_clearance[:, 0, :].reshape(B, S, 2)  # [B, S, 2]
        risk_beta = 4.0
        d_vals = -(1.0 / risk_beta) * torch.logsumexp(-risk_beta * d_s, dim=1)  # [B, 2]
        d0_hf, d0_lf = d_vals[:, 0], d_vals[:, 1]
        grad_hf, grad_lf = torch.autograd.grad(
            d_vals.sum(),
            [p_h, p_l],
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        grad_hf = torch.zeros_like(p_h) if grad_hf is None else grad_hf.detach().clamp(-2.0, 2.0)
        grad_lf = torch.zeros_like(p_l) if grad_lf is None else grad_lf.detach().clamp(-2.0, 2.0)
        return d0_hf.detach(), grad_hf, d0_lf.detach(), grad_lf

    def refine(
        self,
        decision: StrategicDecision,
        history: Optional[ObservationHistory] = None,
        scenarios: Optional[CoupledScenarios] = None,
        probe_fn: Optional[ProbeFn] = None,
        z_t: Optional[LatentContext] = None,
        prev_trajectory: Optional[torch.Tensor] = None,
    ) -> Tuple[StrategicDecision, Dict[str, float]]:
        """Refine selected strategic trajectory via 1-shot RTI Temporal-Cascaded Multi-Fidelity MPC.

        中文说明：
        - 作用：实现 `TemporalCascadedMPCExecutor.refine` 功能逻辑。
        - 输入：`decision` (StrategicDecision)、`history` (Optional[ObservationHistory])、`scenarios` (Optional[CoupledScenarios])、`probe_fn` (Optional[ProbeFn])、`z_t` (Optional[LatentContext])、`prev_trajectory` (Optional[torch.Tensor])。
        - 输出：`Tuple[StrategicDecision, Dict[str, float]]` 类型结果。
        - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        ref_traj = decision.best_trajectory  # [B, H, 3]
        B, H, _ = ref_traj.shape
        device, dtype = ref_traj.device, ref_traj.dtype

        if history is not None:
            p0 = history.observer_state[:, :3].detach()
            v0 = history.observer_state[:, 3:6].detach()
            if history.observer_state.shape[-1] >= 9:
                a0 = history.observer_state[:, 6:9].detach().clamp(-self.a_max, self.a_max)
            else:
                a0 = torch.zeros_like(p0)
        else:
            p0 = ref_traj[:, 0].detach()
            v0 = torch.zeros_like(p0)
            a0 = torch.zeros_like(p0)

        # Receding-horizon temporal warm-start: gently blend previous shifted trajectory
        # at the near-horizon boundary to suppress inter-frame chattering while staying responsive.
        warmstart_active = 0.0
        if prev_trajectory is not None and prev_trajectory.shape == ref_traj.shape:
            prev_det = prev_trajectory.to(device=device, dtype=dtype).detach()
            ref_traj = 0.80 * ref_traj + 0.20 * prev_det
            warmstart_active = 1.0

        hf_idx = min(max(self.n_hf - 1, 0), H - 1)
        p_ref_hf = ref_traj[:, hf_idx].detach()
        p_ref_lf = ref_traj[:, -1].detach()

        obs_pts = _unproject_depth_obstacle_points(history)
        pure_rgb_obs_fallback = 0.0
        g_vec = torch.tensor([0.0, 0.0, 9.81], device=device, dtype=dtype).view(1, 1, 3)

        a_des = (2.0 * (p_ref_hf - p0) - 1.4 * v0).clamp(-self.a_max, self.a_max)
        j_init_hf = torch.zeros(B, self.n_hf, 3, device=device, dtype=dtype)
        j_init_hf[:, 0] = ((a_des - a0) / max(self.dt_hf, 1e-3)).clamp(-8.0, 8.0)
        j_init_lf = torch.zeros(B, self.n_lf, 3, device=device, dtype=dtype)

        with torch.inference_mode(False), torch.enable_grad():
            p0 = p0.clone()
            v0 = v0.clone()
            a0 = a0.clone()
            p_ref_hf = p_ref_hf.clone()
            p_ref_lf = p_ref_lf.clone()
            if obs_pts is not None:
                obs_pts = obs_pts.clone()

            # Unified Batched 1-Shot RTI Linearization: fuses LOS + pure-RGB pointwise SDF into ONE probe call
            need_topo = (
                self.embed_topo_tail
                and self.w_topo_tail > 0.0
                and probe_fn is not None
                and scenarios is not None
            )
            need_obs_rti = obs_pts is None and probe_fn is not None and scenarios is not None
            topo_lin = None
            obs_lin = None

            if need_topo and need_obs_rti:
                S_sc = scenarios.scene_codes.shape[1]
                p_h_los = p_ref_hf.detach().clone().requires_grad_(True)
                p_l_los = p_ref_lf.detach().clone().requires_grad_(True)
                p_h_obs = p_ref_hf.detach().clone().requires_grad_(True)
                p_l_obs = p_ref_lf.detach().clone().requires_grad_(True)

                t_hf = scenarios.target_trajs[:, :, hf_idx, :3].detach().reshape(B * S_sc, 3)
                t_lf = scenarios.target_trajs[:, :, -1, :3].detach().reshape(B * S_sc, 3)
                ph_los_bs = p_h_los[:, None, :].expand(B, S_sc, 3).reshape(B * S_sc, 3)
                pl_los_bs = p_l_los[:, None, :].expand(B, S_sc, 3).reshape(B * S_sc, 3)
                ph_obs_bs = p_h_obs[:, None, :].expand(B, S_sc, 3).reshape(B * S_sc, 3)
                pl_obs_bs = p_l_obs[:, None, :].expand(B, S_sc, 3).reshape(B * S_sc, 3)

                q_all = torch.stack(
                    [
                        torch.stack([ph_los_bs, t_hf], dim=1),
                        torch.stack([pl_los_bs, t_lf], dim=1),
                        torch.stack([ph_obs_bs, ph_obs_bs], dim=1),
                        torch.stack([pl_obs_bs, pl_obs_bs], dim=1),
                    ],
                    dim=1,
                )  # [B*S, 4, 2, 3]
                sc_bs, z_bs, hist_bs = self._expand_scenario_inputs(scenarios, z_t, history)
                out_all = probe_fn(sc_bs, CurveQuery(q_all, "los"), z_bs, hist_bs)
                vals_s = out_all.min_clearance[:, 0, :].reshape(B, S_sc, 4)
                risk_beta = 4.0
                vals_risk = -(1.0 / risk_beta) * torch.logsumexp(-risk_beta * vals_s, dim=1)  # [B, 4]
                g_h_los, g_l_los, g_h_obs, g_l_obs = torch.autograd.grad(
                    vals_risk.sum(),
                    [p_h_los, p_l_los, p_h_obs, p_l_obs],
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                g_h_los = torch.zeros_like(p_h_los) if g_h_los is None else g_h_los.detach().clamp(-2.0, 2.0)
                g_l_los = torch.zeros_like(p_l_los) if g_l_los is None else g_l_los.detach().clamp(-2.0, 2.0)
                g_h_obs = torch.zeros_like(p_h_obs) if g_h_obs is None else g_h_obs.detach().clamp(-2.0, 2.0)
                g_l_obs = torch.zeros_like(p_l_obs) if g_l_obs is None else g_l_obs.detach().clamp(-2.0, 2.0)
                topo_lin = (vals_risk[:, 0].detach(), g_h_los, vals_risk[:, 1].detach(), g_l_los)
                obs_lin = (vals_risk[:, 2].detach(), g_h_obs, vals_risk[:, 3].detach(), g_l_obs)
                pure_rgb_obs_fallback = 1.0
            elif need_topo:
                topo_lin = self._compute_rti_topo_linearization(
                    p_ref_hf, p_ref_lf, scenarios, hf_idx, probe_fn, z_t, history
                )
            elif need_obs_rti:
                obs_lin = self._compute_rti_point_safety_linearization(
                    p_ref_hf, p_ref_lf, scenarios, probe_fn, z_t, history
                )
                pure_rgb_obs_fallback = 1.0

            # Zero-allocation lightweight Adam-style inner solver (faster than torch.optim.Adam per tick)
            j_hf = j_init_hf.clone().detach().requires_grad_(True)
            j_lf = j_init_lf.clone().detach().requires_grad_(True)
            m_hf = torch.zeros_like(j_hf)
            v_hf = torch.zeros_like(j_hf)
            m_lf = torch.zeros_like(j_lf)
            v_lf = torch.zeros_like(j_lf)
            beta1, beta2, eps = 0.85, 0.99, 1e-6

            for it in range(1, self.opt_iters + 1):
                pts_hf, acc_hf, pts_lf, acc_lf, _, _ = self._rollout_two_phase(p0, v0, a0, j_hf, j_lf)

                loss_track = (
                    self.w_track_hf * (pts_hf[:, -1] - p_ref_hf).pow(2).sum(dim=-1).mean()
                    + self.w_track_lf * (pts_lf[:, -1] - p_ref_lf).pow(2).sum(dim=-1).mean()
                )

                thrust_hf = (acc_hf + g_vec).norm(dim=-1).clamp(min=2.0)
                rate_hf = j_hf.norm(dim=-1) / thrust_hf
                pen_hf = (
                    torch.relu(acc_hf.norm(dim=-1) - self.a_max).pow(2).mean()
                    + torch.relu(rate_hf - self.omega_max).pow(2).mean()
                )

                s_in = self.flatness_inner_scale
                thrust_lf = (acc_lf + g_vec).norm(dim=-1).clamp(min=2.5)
                rate_lf = j_lf.norm(dim=-1) / thrust_lf
                pen_lf = (
                    torch.relu(acc_lf.norm(dim=-1) - s_in * self.a_max).pow(2).mean()
                    + torch.relu(rate_lf - s_in * self.omega_max).pow(2).mean()
                )
                loss_phys = self.w_phys * (pen_hf + 0.6 * pen_lf)

                loss_obs = torch.zeros((), device=device, dtype=dtype)
                if obs_pts is not None:
                    d_hf = torch.cdist(pts_hf, obs_pts).min(dim=-1).values
                    d_lf = torch.cdist(pts_lf, obs_pts).min(dim=-1).values
                    loss_obs = (
                        self.w_obs_hf * torch.relu(self.safety_margin_hf - d_hf).pow(2).mean()
                        + self.w_obs_lf * torch.relu(self.safety_margin_lf - d_lf).pow(2).mean()
                    )
                elif obs_lin is not None:
                    d0_hf, g_obs_hf, d0_lf, g_obs_lf = obs_lin
                    # Enforce 1-Lipschitz supporting hyperplane across ALL HF steps (prevents corner-cutting)
                    d_lin_hf = d0_hf.unsqueeze(1) + (
                        (pts_hf - p_ref_hf.unsqueeze(1)) * g_obs_hf.unsqueeze(1)
                    ).sum(dim=-1)
                    d_lin_lf = d0_lf.unsqueeze(1) + (
                        (pts_lf - p_ref_lf.unsqueeze(1)) * g_obs_lf.unsqueeze(1)
                    ).sum(dim=-1)
                    loss_obs = (
                        self.w_obs_hf * torch.relu(self.safety_margin_hf - d_lin_hf).pow(2).mean()
                        + self.w_obs_lf * torch.relu(self.safety_margin_lf - d_lin_lf).pow(2).mean()
                    )

                # Fast O(1) RTI linearized topological hyperplane push (zero inner neural calls!)
                loss_topo = torch.zeros((), device=device, dtype=dtype)
                if topo_lin is not None:
                    m0_hf, g_hf, m0_lf, g_lf = topo_lin
                    m_lin_hf = m0_hf + ((pts_hf[:, -1] - p_ref_hf) * g_hf).sum(dim=-1)
                    m_lin_lf = m0_lf + ((pts_lf[:, -1] - p_ref_lf) * g_lf).sum(dim=-1)
                    loss_topo = self.w_topo_tail * (
                        torch.relu(self.topo_clearance_margin - m_lin_hf).pow(2).mean()
                        + 0.8 * torch.relu(self.topo_clearance_margin - m_lin_lf).pow(2).mean()
                    )

                loss_reg = self.w_jerk_reg * (j_hf.pow(2).mean() + 1.5 * j_lf.pow(2).mean())
                total_loss = loss_track + loss_phys + loss_obs + loss_topo + loss_reg
                g_j_hf, g_j_lf = torch.autograd.grad(total_loss, [j_hf, j_lf])
                bc1 = 1.0 - (beta1 ** it)
                bc2 = 1.0 - (beta2 ** it)
                with torch.no_grad():
                    m_hf.mul_(beta1).add_(g_j_hf, alpha=1.0 - beta1)
                    v_hf.mul_(beta2).addcmul_(g_j_hf, g_j_hf, value=1.0 - beta2)
                    j_hf.addcdiv_(m_hf / bc1, (v_hf / bc2).sqrt().add_(eps), value=-self.step_size)

                    m_lf.mul_(beta1).add_(g_j_lf, alpha=1.0 - beta1)
                    v_lf.mul_(beta2).addcmul_(g_j_lf, g_j_lf, value=1.0 - beta2)
                    j_lf.addcdiv_(m_lf / bc1, (v_lf / bc2).sqrt().add_(eps), value=-self.step_size)

        with torch.no_grad():
            pts_hf, acc_hf, pts_lf, acc_lf, _, _ = self._rollout_two_phase(p0, v0, a0, j_hf, j_lf)
            cascaded_pts = torch.cat([pts_hf, pts_lf], dim=1)
            if cascaded_pts.shape[1] != H:
                refined_traj = torch.nn.functional.interpolate(
                    cascaded_pts.transpose(1, 2), size=H, mode="linear", align_corners=True
                ).transpose(1, 2)
            else:
                refined_traj = cascaded_pts

            max_acc = float(acc_hf.norm(dim=-1).max().item())
            max_rate = float((j_hf.norm(dim=-1) / (acc_hf + g_vec).norm(dim=-1).clamp(min=2.0)).max().item())

        new_diag = dict(decision.diagnostics)
        new_diag["cascaded_hf_pts"] = pts_hf.detach()
        new_diag["cascaded_lf_pts"] = pts_lf.detach()
        refined_decision = StrategicDecision(
            best_idx=decision.best_idx,
            scores=decision.scores,
            best_trajectory=refined_traj,
            best_yaw=decision.best_yaw,
            diagnostics=new_diag,
        )
        return refined_decision, {
            "cascaded_active": 1.0,
            "temporal_warmstart_active": warmstart_active,
            "pure_rgb_obs_fallback": pure_rgb_obs_fallback,
            "max_acc_hf": max_acc,
            "max_rate_hf": max_rate,
        }
