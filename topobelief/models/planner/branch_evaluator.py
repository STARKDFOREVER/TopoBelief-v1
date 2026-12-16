"""Section 4.4: Vectorized non-anticipative observation-branch strategic evaluator (Eqs. 20-21).

§4.4 非预知分支策略评估器（Proposition 4），支持在线 JEPA 相对位姿预测与 los_eval_stride 提速。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from topobelief.core.geometry import relative_pose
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


def _expand_context_for_scenarios(
    z_t: Optional[LatentContext],
    S: int,
) -> Optional[LatentContext]:
    """Execute `_expand_context_for_scenarios`.

    中文说明：
    - 作用：实现 `_expand_context_for_scenarios` 功能逻辑。
    - 输入：`z_t` (Optional[LatentContext])、`S` (int)。
    - 输出：`Optional[LatentContext]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if z_t is None:
        return None
    B = z_t.tokens.shape[0]
    BS = B * S
    tokens = z_t.tokens[:, None].expand(B, S, -1, -1).reshape(BS, *z_t.tokens.shape[1:])
    coords = z_t.spatial_coords[:, None].expand(B, S, -1, -1).reshape(BS, *z_t.spatial_coords.shape[1:])
    fmap = (
        z_t.feature_map[:, None].expand(B, S, -1, -1, -1, -1).reshape(BS, *z_t.feature_map.shape[1:])
        if z_t.feature_map is not None
        else None
    )
    return LatentContext(tokens=tokens, spatial_coords=coords, feature_map=fmap)


def _expand_history_for_scenarios(
    history: Optional[ObservationHistory],
    S: int,
) -> Optional[ObservationHistory]:
    """Execute `_expand_history_for_scenarios`.

    中文说明：
    - 作用：实现 `_expand_history_for_scenarios` 功能逻辑。
    - 输入：`history` (Optional[ObservationHistory])、`S` (int)。
    - 输出：`Optional[ObservationHistory]` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    if history is None:
        return None
    B = history.rgb.shape[0]
    BS = B * S

    def _rep(x: torch.Tensor) -> torch.Tensor:
        return x[:, None].expand(B, S, *x.shape[1:]).reshape(BS, *x.shape[1:])

    return ObservationHistory(
        rgb=_rep(history.rgb),
        depth=_rep(history.depth),
        cam_poses=_rep(history.cam_poses),
        cam_intrinsics=_rep(history.cam_intrinsics),
        observer_state=_rep(history.observer_state),
        target_hist=_rep(history.target_hist),
        target_valid=_rep(history.target_valid),
        dynamic_mask=_rep(history.dynamic_mask),
    )


def _compute_stage_utilities(
    candidates: CandidateManeuverSet,
    scenarios: CoupledScenarios,
    probe_fn: ProbeFn,
    z_t: Optional[LatentContext],
    history: Optional[ObservationHistory],
    split_step: int,
    delta_safe: float,
    visibility_temp: float,
    corridor_weight: float,
    effort_weight: float,
    los_eval_stride: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fully vectorized single-pass batch evaluation of LOS & multi-homotopy corridors under locked xi^{G,(j)}.

            Returns:
                los_clear: [B, S, K, H] signed LOS clearance m_hat_j(tau)
                stage1_util: [B, K, S] immediate visibility utility over [0, split_step)
                stage2_util: [B, K, S] recourse/continuation utility over [split_step, H)

    中文说明：
    - 作用：实现 `_compute_stage_utilities` 功能逻辑。
    - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])、`split_step` (int) 等共 11 个参数。
    - 输出：`Tuple[torch.Tensor, torch.Tensor, torch.Tensor]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    B, K, H, _ = candidates.trajectories.shape
    S = scenarios.scene_codes.shape[1]
    BS = B * S

    # Pack (B, S) into batch dimension BS so every scenario j is evaluated under its locked xi^{G,(j)}
    sc_flat = scenarios.scene_codes.reshape(BS, 1, *scenarios.scene_codes.shape[2:])
    z_bs = _expand_context_for_scenarios(z_t, S)
    hist_bs = _expand_history_for_scenarios(history, S)

    stride = max(int(los_eval_stride), 1)
    if stride > 1 and H > 2:
        step_idx = min(split_step - 1, H - 1)
        idx_set = sorted(set(list(range(0, H, stride)) + [step_idx, H - 1]))
        h_idx = torch.tensor(idx_set, device=candidates.trajectories.device, dtype=torch.long)
        H_sub = len(idx_set)
        obs_sub = candidates.trajectories[:, :, h_idx, :][:, None].expand(B, S, K, H_sub, 3)
        tgt_sub = scenarios.target_trajs[:, :, None, :H, :3][:, :, :, h_idx, :].expand(B, S, K, H_sub, 3)
        los_ctrl = torch.stack([obs_sub, tgt_sub], dim=-2).reshape(BS, K * H_sub, 2, 3)
        out_los = probe_fn(sc_flat, CurveQuery(los_ctrl, "los"), z_bs, hist_bs)
        los_sub = out_los.min_clearance.reshape(B, S, K, H_sub)
        # Exact piecewise-linear temporal interpolation between strided probe evaluations
        left_idx, right_idx, alpha_w = [], [], []
        for t in range(H):
            hi = 0
            while hi < H_sub - 1 and idx_set[hi] < t:
                hi += 1
            lo = max(hi - 1, 0)
            if idx_set[hi] == t or idx_set[hi] == idx_set[lo]:
                left_idx.append(hi)
                right_idx.append(hi)
                alpha_w.append(0.0)
            else:
                left_idx.append(lo)
                right_idx.append(hi)
                alpha_w.append(float(t - idx_set[lo]) / float(idx_set[hi] - idx_set[lo]))
        l_t = torch.tensor(left_idx, device=los_sub.device, dtype=torch.long)
        r_t = torch.tensor(right_idx, device=los_sub.device, dtype=torch.long)
        a_t = torch.tensor(alpha_w, device=los_sub.device, dtype=los_sub.dtype)
        los_clear = (1.0 - a_t) * los_sub[..., l_t] + a_t * los_sub[..., r_t]
    else:
        obs_exp = candidates.trajectories[:, None].expand(B, S, K, H, 3)
        tgt_exp = scenarios.target_trajs[:, :, None, :H, :3].expand(B, S, K, H, 3)
        los_ctrl = torch.stack([obs_exp, tgt_exp], dim=-2).reshape(BS, K * H, 2, 3)
        out_los = probe_fn(sc_flat, CurveQuery(los_ctrl, "los"), z_bs, hist_bs)
        los_clear = out_los.min_clearance.reshape(B, S, K, H)

    vis_prob = torch.sigmoid(visibility_temp * los_clear)
    u_s1 = vis_prob[..., :split_step].mean(dim=-1).transpose(1, 2)  # [B, K, S]
    u_s2 = vis_prob[..., split_step:].mean(dim=-1).transpose(1, 2)  # [B, K, S]

    # Vectorized multi-homotopy recovery corridor evaluation with delta_safe filter
    if candidates.corridor_ctrl is not None and corridor_weight > 0.0:
        # corridor_ctrl: [B, K, S, M_cor, P_cor, 3] -> [B, S, K*M_cor, P_cor, 3]
        _, _, _, M_cor, P_cor, _ = candidates.corridor_ctrl.shape
        cor_bs = (
            candidates.corridor_ctrl.permute(0, 2, 1, 3, 4, 5)
            .contiguous()
            .reshape(BS, K * M_cor, P_cor, 3)
        )
        out_cor = probe_fn(sc_flat, CurveQuery(cor_bs, "corridor"), z_bs, hist_bs)
        m_cor = out_cor.min_clearance.reshape(B, S, K, M_cor)
        if getattr(out_cor, "cover_radius", None) is not None:
            # Proposition 2-3 certified lower bound: d_cert = min_clearance - cover_radius
            m_cor = m_cor - out_cor.cover_radius.reshape(B, S, K, M_cor)
        conf = (
            out_cor.confidence.reshape(B, S, K, M_cor)
            if out_cor.confidence is not None
            else torch.ones_like(m_cor)
        )
        safe_mask = (conf >= delta_safe).to(m_cor.dtype)
        # Take best safe homotopy recovery corridor per (k, j)
        cor_score = (safe_mask * torch.sigmoid(visibility_temp * m_cor)).max(dim=-1).values  # [B, S, K]
        u_s2 = u_s2 + corridor_weight * cor_score.transpose(1, 2)

    u_s1 = u_s1 - effort_weight * candidates.effort_costs.unsqueeze(-1)
    return los_clear, u_s1, u_s2


def _kmeans_1d_or_nd(points: torch.Tensor, num_clusters: int, iters: int = 5) -> torch.Tensor:
    """Deterministic batched Lloyd k-means over [B, S, D] returning cluster centers [B, C, D].

    中文说明：
    - 作用：实现 `_kmeans_1d_or_nd` 功能逻辑。
    - 输入：`points` (torch.Tensor)、`num_clusters` (int)、`iters` (int)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    B, S, D = points.shape
    C = min(num_clusters, max(S, 1))
    # Deterministic spread initialization using quantile indices along first coordinate
    order = points[..., 0].argsort(dim=-1)  # [B, S]
    pick = torch.linspace(0, S - 1, C, device=points.device).long()
    init_idx = order[:, pick]  # [B, C]
    centers = torch.gather(points, 1, init_idx.unsqueeze(-1).expand(B, C, D))

    for _ in range(iters):
        dists = torch.cdist(points, centers)  # [B, S, C]
        assign = dists.argmin(dim=-1)  # [B, S]
        one_hot = F.one_hot(assign, num_classes=C).to(points.dtype)  # [B, S, C]
        counts = one_hot.sum(dim=1).clamp(min=1.0)  # [B, C]
        new_centers = torch.bmm(one_hot.transpose(1, 2), points) / counts.unsqueeze(-1)
        empty = one_hot.sum(dim=1) < 0.5
        centers = torch.where(empty.unsqueeze(-1), centers, new_centers)

    if C < num_clusters:
        pad = centers[:, -1:, :].expand(B, num_clusters - C, D)
        centers = torch.cat([centers, pad], dim=1)
    return centers


@PLANNER_REGISTRY.register("non_anticipative")
class NonAnticipativeBranchEvaluator(BaseStrategicEvaluator):
    """Non-anticipative observation-branch strategic evaluator (Eqs. 20-21).

    中文说明：
    - 作用：`NonAnticipativeBranchEvaluator` 核心模块类（继承自 `BaseStrategicEvaluator`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`apply_calibration`、`compute_branch_values_from_utilities`、`_build_candidate_optical_poses`、`_predict_viewpoint_reliability`、`_build_observation_likelihoods`、`evaluate`。
    """

    supports_jepa_predictor: bool = True

    def __init__(
        self,
        num_obs_branches: int = 4,
        split_step: int = 4,
        delta_safe: float = 0.5,
        obs_temp: float = 1.0,
        rho_det: float = 0.9,
        visibility_temp: float = 6.0,
        corridor_weight: float = 0.25,
        effort_weight: float = 0.1,
        switch_weight: float = 1.0,
        discount_gamma: float = 0.95,
        jepa_pred_top_m: int = 4,
        los_eval_stride: int = 1,
        cvar_alpha: float = 0.25,
        cvar_weight: float = 0.25,
        info_gain_weight: float = 0.05,
    ) -> None:
        self.num_obs_branches = max(int(num_obs_branches), 2)
        self.split_step = split_step
        self.delta_safe = delta_safe
        self.obs_temp = obs_temp
        self.rho_det = rho_det
        self.visibility_temp = visibility_temp
        self.corridor_weight = corridor_weight
        self.effort_weight = effort_weight
        self.switch_weight = switch_weight
        self.discount_gamma = discount_gamma
        self.jepa_pred_top_m = max(int(jepa_pred_top_m), 1)
        self.los_eval_stride = max(int(los_eval_stride), 1)
        self.cvar_alpha = float(min(max(cvar_alpha, 1e-2), 1.0))
        self.cvar_weight = float(min(max(cvar_weight, 0.0), 1.0))
        self.info_gain_weight = float(max(info_gain_weight, 0.0))

    def apply_calibration(self, T_temp: float, rho_det: float) -> None:
        """Load Stage 3 post-hoc calibrated temperature T_temp and detection reliability rho_det.

        中文说明：
        - 作用：实现 `NonAnticipativeBranchEvaluator.apply_calibration` 功能逻辑。
        - 输入：`T_temp` (float)、`rho_det` (float)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        self.obs_temp = float(T_temp)
        self.rho_det = float(rho_det)

    def compute_branch_values_from_utilities(
        self,
        stage1_util: torch.Tensor,
        stage2_util: torch.Tensor,
        obs_likelihoods: torch.Tensor,
        prior_weights: Optional[torch.Tensor] = None,
        transition_cost: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Eq. (20)-(21) non-anticipative evaluation (unit-tested for Proposition 4).

                        Args:
                            stage1_util: [B, K, S] immediate utility of first-stage maneuver A
                            stage2_util: [B, K, S] continuation utility of recourse maneuver A'
                            obs_likelihoods: [B, K, S, B_obs] P(o | A, omega^{(j)})
                            prior_weights: optional [B, S] scenario weights w_j
                            transition_cost: optional [B, K, K] kinematic switching cost C(A -> A')

        中文说明：
        - 作用：实现 `NonAnticipativeBranchEvaluator.compute_branch_values_from_utilities` 功能逻辑。
        - 输入：`stage1_util` (torch.Tensor)、`stage2_util` (torch.Tensor)、`obs_likelihoods` (torch.Tensor)、`prior_weights` (Optional[torch.Tensor])、`transition_cost` (Optional[torch.Tensor])。
        - 输出：`Tuple[torch.Tensor, torch.Tensor]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        B, K, S = stage1_util.shape
        if prior_weights is None:
            w_prior = torch.full(
                (B, S), 1.0 / float(S), device=stage1_util.device, dtype=stage1_util.dtype
            )
        else:
            w_prior = prior_weights / prior_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        v_s1_mean = (stage1_util * w_prior[:, None, :]).sum(dim=-1)  # [B, K]
        if self.cvar_weight > 0.0 and S > 1:
            v_s1_cvar = self._weighted_cvar(
                stage1_util, w_prior[:, None, :].expand(B, K, S), self.cvar_alpha
            )
            v_stage1 = (1.0 - self.cvar_weight) * v_s1_mean + self.cvar_weight * v_s1_cvar
        else:
            v_stage1 = v_s1_mean

        # Joint P(o, omega^{(j)} | A) = w_j * P(o | A, omega^{(j)})
        joint = w_prior[:, None, :, None] * obs_likelihoods  # [B, K, S, B_obs]
        p_branch = joint.sum(dim=2).clamp(min=1e-8)  # [B, K, B_obs]
        # Posterior Bayesian weights w_j^o (Eq. 20)
        w_post = joint / p_branch.unsqueeze(2)  # [B, K, S, B_obs]

        # Risk-sensitive recourse utility for every (A, A', o): [B, K, K', B_obs]
        # Since CVaR_alpha(U) <= E[U] for every coherent risk measure, Proposition 4 (V_cont <= V_clair)
        # is strictly preserved while protecting against worst-case occlusion tail scenarios.
        recourse_mean = torch.einsum("bksn,bjs->bkjn", w_post, stage2_util)
        if self.cvar_weight > 0.0 and S > 1:
            # Vectorized weighted CVaR over scenario dimension S for every (b, k, j, n)
            # w_post: [B, K, S, B_obs] -> [B, K, 1, B_obs, S]; stage2_util: [B, 1, K', 1, S]
            B_obs = obs_likelihoods.shape[-1]
            u_exp = stage2_util[:, None, :, None, :].expand(B, K, K, B_obs, S)
            w_exp = w_post.permute(0, 1, 3, 2).unsqueeze(2).expand(B, K, K, B_obs, S)
            recourse_cvar = self._weighted_cvar(u_exp, w_exp, self.cvar_alpha)
            recourse_vals = (1.0 - self.cvar_weight) * recourse_mean + self.cvar_weight * recourse_cvar
        else:
            recourse_vals = recourse_mean

        if transition_cost is not None and self.switch_weight > 0.0:
            recourse_vals = recourse_vals - self.switch_weight * transition_cost.unsqueeze(-1)

        best_recourse_per_branch = recourse_vals.max(dim=2).values  # [B, K, B_obs]
        v_cont = (p_branch * best_recourse_per_branch).sum(dim=-1)  # [B, K]

        # Bifurcation mutual information I(O; Omega | A) = H(P(o|A)) - E_j[H(P(o|A, omega_j))]
        eps = 1e-8
        h_marginal = -(p_branch * torch.log(p_branch.clamp(min=eps))).sum(dim=-1)  # [B, K]
        h_cond = -(obs_likelihoods * torch.log(obs_likelihoods.clamp(min=eps))).sum(dim=-1)  # [B, K, S]
        info_gain = (h_marginal - (w_prior[:, None, :] * h_cond).sum(dim=-1)).clamp(min=0.0)  # [B, K]

        total_value = v_stage1 + self.discount_gamma * v_cont + self.info_gain_weight * info_gain
        self._last_info_gain = info_gain.detach()
        return total_value, v_cont

    @staticmethod
    def _weighted_cvar(
        values: torch.Tensor,
        weights: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        """Exact vectorized lower-tail CVaR_alpha over the last dimension [..., S].

        中文说明：
        - 作用：在最后一个维度（场景维 S）上计算带权重下尾条件风险价值 CVaR_alpha。
        - 输入：`values` (torch.Tensor)、`weights` (torch.Tensor)、`alpha` (float)。
        - 输出：`torch.Tensor`，形状 `[...]`。
        - 计算方法：按效用从小到大排序，截取累计概率质量前 alpha 部分求加权平均。
        """
        vals_sorted, order = torch.sort(values, dim=-1)
        w_sorted = torch.gather(weights, dim=-1, index=order)
        cdf = torch.cumsum(w_sorted, dim=-1)
        cdf_prev = cdf - w_sorted
        # Weight mass falling inside [0, alpha]
        tail_mass = (torch.clamp(cdf, max=alpha) - torch.clamp(cdf_prev, max=alpha)).clamp(min=0.0)
        denom = tail_mass.sum(dim=-1).clamp(min=1e-8)
        return (vals_sorted * tail_mass).sum(dim=-1) / denom

    @staticmethod
    def _build_candidate_optical_poses(
        positions: torch.Tensor,
        yaws: torch.Tensor,
    ) -> torch.Tensor:
        """Construct OpenCV optical-frame camera poses T_WC [B, M, 4, 4] from ENU positions and yaws.

                        Matches the simulator camera convention (+X right, +Y down, +Z forward in ENU world):
                            fwd = [cos(yaw), sin(yaw), 0]
                            right = [sin(yaw), -cos(yaw), 0]
                            down = [0, 0, -1]

        中文说明：
        - 作用：实现 `NonAnticipativeBranchEvaluator._build_candidate_optical_poses` 功能逻辑。
        - 输入：`positions` (torch.Tensor)、`yaws` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        B, M, _ = positions.shape
        device, dtype = positions.device, positions.dtype
        cos_y = torch.cos(yaws)
        sin_y = torch.sin(yaws)
        zeros = torch.zeros_like(cos_y)
        neg_ones = torch.full_like(cos_y, -1.0)

        right = torch.stack([sin_y, -cos_y, zeros], dim=-1)  # [B, M, 3]
        down = torch.stack([zeros, zeros, neg_ones], dim=-1)  # [B, M, 3]
        fwd = torch.stack([cos_y, sin_y, zeros], dim=-1)      # [B, M, 3]

        T_wc = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4).expand(B, M, 4, 4).clone()
        T_wc[..., :3, 0] = right
        T_wc[..., :3, 1] = down
        T_wc[..., :3, 2] = fwd
        T_wc[..., :3, 3] = positions
        return T_wc

    def _predict_viewpoint_reliability(
        self,
        candidates: CandidateManeuverSet,
        z_t: Optional[LatentContext],
        history: Optional[ObservationHistory],
        jepa_predictor,
        prescreen_scores: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Evaluate trained view-conditioned JEPA predictor ONLY on Top-M pre-screened candidates [B, K, 1].

                        Computes exact camera-frame SE(3) relative pose T_{C_t}^{-1} @ T_{C_cand} (including yaw
                        rotation) and frame-step delta_t to match Stage 2 JEPA training distribution.

        中文说明：
        - 作用：实现 `NonAnticipativeBranchEvaluator._predict_viewpoint_reliability` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])、`jepa_predictor`、`prescreen_scores` (Optional[torch.Tensor])。
        - 输出：`Optional[torch.Tensor]` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        if jepa_predictor is None or z_t is None or history is None:
            return None
        B, K, H, _ = candidates.trajectories.shape
        step_idx = min(self.split_step - 1, H - 1)
        device, dtype = candidates.trajectories.device, candidates.trajectories.dtype
        M = min(self.jepa_pred_top_m, K)

        p_split = candidates.trajectories[:, :, step_idx, :]  # [B, K, 3]
        yaw_split = candidates.yaws[:, :, step_idx]           # [B, K]

        if prescreen_scores is not None and M < K:
            top_idx = prescreen_scores.topk(M, dim=-1).indices  # [B, M]
            p_split_sel = torch.gather(p_split, 1, top_idx.unsqueeze(-1).expand(B, M, 3))
            yaw_split_sel = torch.gather(yaw_split, 1, top_idx)
        else:
            top_idx = None
            p_split_sel = p_split
            yaw_split_sel = yaw_split
            M = K

        T_wc_cur = history.cam_poses[:, -1][:, None].expand(B, M, 4, 4)
        T_wc_cand = self._build_candidate_optical_poses(p_split_sel, yaw_split_sel)
        delta_pose = relative_pose(T_wc_cur, T_wc_cand)  # [B, M, 4, 4] in current camera optical frame
        delta_pose_flat = delta_pose.reshape(B * M, 4, 4)
        # Match Stage 2 dataset convention: delta_t is measured in discrete frame steps (jepa_stride)
        delta_t_flat = torch.full((B * M,), float(step_idx + 1), device=device, dtype=dtype)

        z_bm = _expand_context_for_scenarios(z_t, M)
        with torch.no_grad():
            pred_toks = jepa_predictor.predict(z_bm, delta_pose_flat, delta_t_flat)  # [B*M, N_tok, d]
            cos_sim = F.cosine_similarity(pred_toks, z_bm.tokens, dim=-1).mean(dim=-1)  # [B*M]
            rho_sel = (0.80 + 0.20 * torch.sigmoid(2.5 * cos_sim)).reshape(B, M)

        if top_idx is not None:
            rho_view = torch.full((B, K), 0.90, device=device, dtype=dtype)
            rho_view.scatter_(1, top_idx, rho_sel)
            return rho_view.unsqueeze(-1)
        return rho_sel.unsqueeze(-1)

    def _build_observation_likelihoods(
        self,
        los_clear: torch.Tensor,
        target_trajs: torch.Tensor,
        rho_view: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Partition observations at split_step via k-means into B_obs-1 detection branches + o_empty.

        中文说明：
        - 作用：实现 `NonAnticipativeBranchEvaluator._build_observation_likelihoods` 功能逻辑。
        - 输入：`los_clear` (torch.Tensor)、`target_trajs` (torch.Tensor)、`rho_view` (Optional[torch.Tensor])。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        B, S, K, H = los_clear.shape
        n_det = self.num_obs_branches - 1
        step_idx = min(self.split_step - 1, H - 1)

        m_step = los_clear[:, :, :, step_idx].transpose(1, 2)  # [B, K, S]
        eff_rho = self.rho_det * rho_view if rho_view is not None else self.rho_det
        p_vis = torch.sigmoid(m_step / max(self.obs_temp, 1e-3)) * eff_rho
        p_empty = (1.0 - p_vis).clamp(1e-6, 1.0)

        tgt_pos = target_trajs[:, :, step_idx, :3]  # [B, S, 3]
        centers = _kmeans_1d_or_nd(tgt_pos, num_clusters=n_det, iters=5)  # [B, n_det, 3]
        dists = torch.cdist(tgt_pos, centers)  # [B, S, n_det]
        cluster_probs = F.softmax(-dists / max(self.obs_temp, 1e-3), dim=-1)

        p_det_branches = p_vis.unsqueeze(-1) * cluster_probs[:, None, :, :]
        obs_likelihoods = torch.cat([p_det_branches, p_empty.unsqueeze(-1)], dim=-1)
        return obs_likelihoods / obs_likelihoods.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def evaluate(
        self,
        candidates: CandidateManeuverSet,
        scenarios: CoupledScenarios,
        probe_fn: ProbeFn,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
        jepa_predictor=None,
    ) -> StrategicDecision:
        """Execute `evaluate`.

        中文说明：
        - 作用：实现 `NonAnticipativeBranchEvaluator.evaluate` 功能逻辑。
        - 输入：`candidates` (CandidateManeuverSet)、`scenarios` (CoupledScenarios)、`probe_fn` (ProbeFn)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])、`jepa_predictor`。
        - 输出：`StrategicDecision` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        los_clear, u_s1, u_s2 = _compute_stage_utilities(
            candidates=candidates,
            scenarios=scenarios,
            probe_fn=probe_fn,
            z_t=z_t,
            history=history,
            split_step=self.split_step,
            delta_safe=self.delta_safe,
            visibility_temp=self.visibility_temp,
            corridor_weight=self.corridor_weight,
            effort_weight=self.effort_weight,
            los_eval_stride=self.los_eval_stride,
        )
        prescreen_scores = (u_s1 + self.discount_gamma * u_s2).mean(dim=-1)
        rho_view = self._predict_viewpoint_reliability(
            candidates, z_t, history, jepa_predictor, prescreen_scores=prescreen_scores
        )
        obs_likelihoods = self._build_observation_likelihoods(
            los_clear, scenarios.target_trajs, rho_view=rho_view
        )
        scores, v_cont = self.compute_branch_values_from_utilities(
            u_s1, u_s2, obs_likelihoods, transition_cost=candidates.transition_cost
        )
        best_idx = scores.argmax(dim=-1)
        batch_idx = torch.arange(scores.shape[0], device=scores.device)

        diag = {
            "v_cont": v_cont.detach(),
            "obs_likelihoods": obs_likelihoods.detach(),
            "info_gain": getattr(self, "_last_info_gain", torch.zeros_like(scores)),
            "jepa_predictor_active": torch.tensor(1.0 if rho_view is not None else 0.0, device=scores.device),
        }
        return StrategicDecision(
            best_idx=best_idx,
            scores=scores,
            best_trajectory=candidates.trajectories[batch_idx, best_idx],
            best_yaw=candidates.yaws[batch_idx, best_idx],
            diagnostics=diag,
        )
