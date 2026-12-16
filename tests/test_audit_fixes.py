"""Unit tests verifying all 6 audited architectural, mathematical, and performance fixes.

针对全部代码审计与 README 缺陷修复的回归单元测试集。
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from topobelief.core.geometry import compute_cover_radius, evaluate_curve
from topobelief.core.types import (
    CandidateManeuverSet,
    ClearanceOutput,
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.flow.coupled_transformer import CoupledFlowTransformer, TargetHistoryEncoder
from topobelief.models.flow.ot_cfm_wrapper import OTCFMCoupledFlow
from topobelief.models.planner.branch_evaluator import NonAnticipativeBranchEvaluator
from topobelief.models.planner.temporal_cascaded_mpc import TemporalCascadedMPCExecutor
from topobelief.models.probe.anchor_selector import UniformAnchorSelector
from topobelief.models.probe.lipschitz_probe import LipschitzCurveProbe
from topobelief.models.probe.tristate_evidence import TriStateEvidenceAggregator


def _make_optical_pose(pos: list[float], yaw: float) -> torch.Tensor:
    """Execute `_make_optical_pose`.

    中文说明：
    - 作用：实现 `_make_optical_pose` 功能逻辑。
    - 输入：`pos` (list[float])、`yaw` (float)。
    - 输出：`torch.Tensor` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    T = torch.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:3, 0] = torch.tensor([s, -c, 0.0])     # right
    T[:3, 1] = torch.tensor([0.0, 0.0, -1.0]) # down
    T[:3, 2] = torch.tensor([c, s, 0.0])      # forward
    T[:3, 3] = torch.tensor(pos, dtype=torch.float32)
    return T


def _make_dummy_history(B: int = 1, T: int = 3, H: int = 16, W: int = 16, depth_val: float = 0.0) -> ObservationHistory:
    """Execute `_make_dummy_history`.

    中文说明：
    - 作用：实现 `_make_dummy_history` 功能逻辑。
    - 输入：`B` (int)、`T` (int)、`H` (int)、`W` (int)、`depth_val` (float)。
    - 输出：`ObservationHistory` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    K = torch.tensor([[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]])
    poses = _make_optical_pose([0.0, 0.0, 1.5], 0.0).view(1, 1, 4, 4).repeat(B, T, 1, 1)
    return ObservationHistory(
        rgb=torch.rand(B, T, 3, H, W),
        depth=torch.full((B, T, 1, H, W), depth_val),
        cam_poses=poses,
        cam_intrinsics=K.unsqueeze(0).repeat(B, 1, 1),
        observer_state=torch.tensor([[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0]]).repeat(B, 1),
        target_hist=torch.zeros(B, T, 7),
        target_valid=torch.ones(B, T, dtype=torch.bool),
        dynamic_mask=torch.zeros(B, T, 1, H, W),
    )


def test_branch_evaluator_jepa_camera_frame_se3_and_frame_step_dt() -> None:
    """Fix 1: Online jepa_predictor must receive camera-frame SE(3) delta_pose (with yaw) and frame-step delta_t.

    中文说明：
    - 作用：自动化回归测试 `test_branch_evaluator_jepa_camera_frame_se3_and_frame_step_dt`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    captured = {}

    class SpyJEPAPredictor:
        def predict(self, z_ctx: LatentContext, delta_pose: torch.Tensor, delta_t: torch.Tensor) -> torch.Tensor:
            captured["delta_pose"] = delta_pose.detach().clone()
            captured["delta_t"] = delta_t.detach().clone()
            return z_ctx.tokens

    B, K, H, d = 1, 2, 6, 16
    split_step = 4
    evaluator = NonAnticipativeBranchEvaluator(split_step=split_step, jepa_pred_top_m=2)

    history = _make_dummy_history(B=B, T=2)
    # Current camera at [1, 2, 1.5] facing +Y (yaw = pi/2)
    history.cam_poses[:, -1] = _make_optical_pose([1.0, 2.0, 1.5], math.pi / 2.0)

    # Candidate 0 moves +2m along world +Y (= camera +Z forward) and turns yaw to 0.0 (-90 deg)
    trajs = torch.zeros(B, K, H, 3)
    trajs[0, 0, split_step - 1] = torch.tensor([1.0, 4.0, 1.5])
    trajs[0, 1, split_step - 1] = torch.tensor([1.0, 2.0, 1.5])
    yaws = torch.zeros(B, K, H)
    yaws[0, 0, split_step - 1] = 0.0
    yaws[0, 1, split_step - 1] = math.pi / 2.0

    candidates = CandidateManeuverSet(
        trajectories=trajs,
        velocities=torch.zeros(B, K, H, 3),
        yaws=yaws,
        effort_costs=torch.zeros(B, K),
    )
    z_t = LatentContext(tokens=torch.randn(B, 8, d), spatial_coords=torch.randn(B, 8, 3))

    rho_view = evaluator._predict_viewpoint_reliability(
        candidates, z_t, history, SpyJEPAPredictor(), prescreen_scores=None
    )
    assert rho_view is not None and rho_view.shape == (B, K, 1)

    dp0 = captured["delta_pose"][0]
    # Forward motion of +2m in world +Y must appear as +2m along optical +Z!
    assert torch.allclose(dp0[:3, 3], torch.tensor([0.0, 0.0, 2.0]), atol=1e-5)
    # Rotation must be valid SO(3) and non-identity due to -90 deg yaw change
    R = dp0[:3, :3]
    assert torch.allclose(R.T @ R, torch.eye(3), atol=1e-5)
    assert abs(torch.linalg.det(R).item() - 1.0) < 1e-5
    assert (R - torch.eye(3)).norm().item() > 1.0
    # Candidate 1 has identical pose -> identity delta_pose
    assert torch.allclose(captured["delta_pose"][1], torch.eye(4), atol=1e-5)
    # delta_t must be frame steps (split_step = 4.0), NOT seconds (0.8)
    assert torch.allclose(captured["delta_t"], torch.full((B * K,), float(split_step)))


def test_stc_flow_translation_invariance_and_last_valid_anchor() -> None:
    """Fix 2: TargetHistoryEncoder is translation-invariant and OTCFM anchors on last valid frame under occlusion.

    中文说明：
    - 作用：自动化回归测试 `test_stc_flow_translation_invariance_and_last_valid_anchor`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    torch.manual_seed(0)
    enc = TargetHistoryEncoder(hidden_dim=32).eval()
    target_hist = torch.randn(2, 4, 7)
    target_valid = torch.tensor([[True, True, False, False], [False, True, False, True]])

    # Shift global world positions by +500m, -320m, +40m
    shift = torch.tensor([500.0, -320.0, 40.0]).view(1, 1, 3)
    target_hist_shifted = target_hist.clone()
    target_hist_shifted[..., :3] = target_hist_shifted[..., :3] + shift

    out1 = enc(target_hist, target_valid, 2, target_hist.device, target_hist.dtype)
    out2 = enc(target_hist_shifted, target_valid, 2, target_hist.device, target_hist.dtype)
    assert torch.allclose(out1, out2, atol=1e-5), f"Max diff: {(out1 - out2).abs().max().item()}"

    # Check _anchor_origin selects frame 1 for batch 0 (since frames 2,3 are occluded) and frame 3 for batch 1
    anchor = OTCFMCoupledFlow._anchor_origin(
        target_hist, target_hist.device, target_hist.dtype, 2, target_valid=target_valid
    )
    assert torch.allclose(anchor[0, 0], target_hist[0, 1, :3])
    assert torch.allclose(anchor[1, 0], target_hist[1, 3, :3])

    # All-occluded fallback must safely pick the final frame without crashing
    all_false = torch.zeros(2, 4, dtype=torch.bool)
    anchor_fallback = OTCFMCoupledFlow._anchor_origin(
        target_hist, target_hist.device, target_hist.dtype, 2, target_valid=all_false
    )
    assert torch.allclose(anchor_fallback[:, 0], target_hist[:, -1, :3])


def test_curved_corridor_cover_radius_arc_length_upper_bound() -> None:
    """Fix 3: Curved polyline cover radius (P > 2) must strictly upper-bound Hausdorff distance (Proposition 3).

    中文说明：
    - 作用：自动化回归测试 `test_curved_corridor_cover_radius_arc_length_upper_bound`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    # 90-degree L-shaped corridor: (0,0,0) -> (2,0,0) -> (2,2,0), total arc length = 4.0
    ctrl = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0]]])  # [1, 3, 3]
    anchor_s = torch.tensor([[0.0, 1.0]])  # [1, 2]
    anchor_pts = evaluate_curve(ctrl, anchor_s)

    h_arc = compute_cover_radius(ctrl, anchor_pts, anchor_s=anchor_s)
    # Corner (2,0,0) is distance 2.0 from both endpoints; chord half-length 1.414 would violate Prop. 3
    assert abs(h_arc.item() - 2.0) < 1e-5

    # Straight segment (P == 2) matches exact chord half-length
    ctrl_line = torch.tensor([[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
    pts_line = evaluate_curve(ctrl_line, anchor_s)
    assert abs(compute_cover_radius(ctrl_line, pts_line, anchor_s=anchor_s).item() - 2.0) < 1e-5

    # Verify LipschitzCurveProbe passes anchor_s and preserves Proposition 2
    probe = LipschitzCurveProbe(
        anchor_selector=UniformAnchorSelector(num_anchors=4),
        scene_dim=32,
        evidence_dim=16,
        hidden_dim=32,
        use_spectral_norm=True,
    ).eval()
    sc = torch.randn(1, 1, 4, 32)
    out = probe(sc, CurveQuery(ctrl.unsqueeze(1), "corridor"))
    # With 4 midpoint anchors s = [0.125, 0.375, 0.625, 0.875] on length 4.0 -> exact arc cover = 0.50
    assert abs(out.cover_radius.item() - 0.5) < 1e-5
    # Verify 1-Lipschitz w.r.t. q
    q = torch.randn(1, 1, 1, 4, 3, requires_grad=True)
    cond_bias = torch.randn(1, 1, 1, 4, 32 * 5)
    val = probe.predict_point_clearance(q, cond_bias)
    grad_q = torch.autograd.grad(val.sum(), q)[0]
    assert grad_q.norm(dim=-1).max().item() <= 1.0 + 1e-4


def test_temporal_cascaded_mpc_pure_rgb_rti_safety_fallback() -> None:
    """Fix 4: Pure-RGB mode (all-zero depth) activates 1-shot RTI single-point SDF safety fallback.

    中文说明：
    - 作用：自动化回归测试 `test_temporal_cascaded_mpc_pure_rgb_rti_safety_fallback`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    B, S, H = 1, 2, 6
    history = _make_dummy_history(B=B, T=2, depth_val=0.0)  # All-zero depth => pure RGB
    history.observer_state[:, :3] = torch.tensor([[1.2, 0.0, 1.5]])

    # Reference trajectory dangerously enters x = 0.8 (below obstacle wall at x = 1.0)
    ref_traj = torch.tensor([[[1.1, 0.0, 1.5], [1.0, 0.0, 1.5], [0.8, 0.0, 1.5],
                              [0.8, 0.0, 1.5], [0.8, 0.0, 1.5], [0.8, 0.0, 1.5]]])
    decision = StrategicDecision(
        best_idx=torch.zeros(B, dtype=torch.long),
        scores=torch.zeros(B, 2),
        best_trajectory=ref_traj,
        best_yaw=torch.zeros(B, H),
        diagnostics={},
    )
    scenarios = CoupledScenarios(
        scene_codes=torch.zeros(B, S, 4, 16),
        target_trajs=torch.zeros(B, S, H, 6),
    )

    # Analytical 1-Lipschitz signed distance field: d(p) = p_x - 1.0 (obstacle at x <= 1.0)
    def analytical_sdf_probe(sc_bs, query: CurveQuery, z_bs, hist_bs) -> ClearanceOutput:
        pts = query.ctrl_points  # [BS, Q, 2, 3]
        d = pts[..., 0].min(dim=-1).values - 1.0  # [BS, Q]
        return ClearanceOutput(
            min_clearance=d.unsqueeze(1),  # [BS, 1, Q]
            anchor_s=torch.zeros(pts.shape[0], 1, pts.shape[1], 1),
            anchor_pts=pts[:, None, :, :1, :],
            cover_radius=torch.zeros(pts.shape[0], 1, pts.shape[1]),
        )

    executor = TemporalCascadedMPCExecutor(
        n_hf=3, n_lf=3, opt_iters=12, safety_margin_hf=0.6, safety_margin_lf=0.6, embed_topo_tail=False
    )
    refined_rgb, diag_rgb = executor.refine(
        decision, history=history, scenarios=scenarios, probe_fn=analytical_sdf_probe
    )
    assert diag_rgb["pure_rgb_obs_fallback"] == 1.0

    # Compare against no-probe run (where obstacle barrier is disabled)
    refined_no_probe, diag_no_probe = executor.refine(
        decision, history=history, scenarios=scenarios, probe_fn=None
    )
    assert diag_no_probe["pure_rgb_obs_fallback"] == 0.0
    # Pure-RGB RTI safety hyperplane must push both HF and LF endpoints away from the obstacle at x = 1.0
    x_hf_rgb = refined_rgb.diagnostics["cascaded_hf_pts"][0, -1, 0].item()
    x_hf_no_probe = refined_no_probe.diagnostics["cascaded_hf_pts"][0, -1, 0].item()
    x_lf_rgb = refined_rgb.diagnostics["cascaded_lf_pts"][0, -1, 0].item()
    x_lf_no_probe = refined_no_probe.diagnostics["cascaded_lf_pts"][0, -1, 0].item()
    assert x_hf_rgb > x_hf_no_probe
    assert x_lf_rgb > x_lf_no_probe + 0.15, f"Expected LF safety push: {x_lf_rgb:.3f} vs {x_lf_no_probe:.3f}"


def test_coupled_flow_transformer_sdpa_forward_backward() -> None:
    """Fix 5: CoupledFlowTransformer runs cleanly with need_weights=False SDPA kernels.

    中文说明：
    - 作用：自动化回归测试 `test_coupled_flow_transformer_sdpa_forward_backward`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    model = CoupledFlowTransformer(
        scene_dim=32, traj_dim=6, context_dim=32, hidden_dim=64, num_layers=2, num_heads=4, horizon=6
    )
    B = 2
    scene_s = torch.randn(B, 8, 32, requires_grad=True)
    traj_s = torch.randn(B, 6, 6, requires_grad=True)
    s = torch.rand(B)
    z_t = LatentContext(tokens=torch.randn(B, 10, 32), spatial_coords=torch.randn(B, 10, 3))
    target_hist = torch.randn(B, 4, 7)
    target_valid = torch.ones(B, 4, dtype=torch.bool)

    vs, vt = model(scene_s, traj_s, s, z_t, target_hist, target_valid)
    assert vs.shape == scene_s.shape and vt.shape == traj_s.shape
    loss = vs.pow(2).mean() + vt.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert scene_s.grad is not None and traj_s.grad is not None


def test_tristate_evidence_out_of_fov_zero_ctx_leak() -> None:
    """Fix 6: Out-of-FOV anchors must receive strictly zero ctx_proj contribution (no bias/LayerNorm leak).

    中文说明：
    - 作用：自动化回归测试 `test_tristate_evidence_out_of_fov_zero_ctx_leak`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    agg = TriStateEvidenceAggregator(context_dim=16, evidence_dim=32, use_depth=False).eval()
    # Amplify ctx_proj bias so any leak would be huge
    with torch.no_grad():
        agg.ctx_proj[0].bias.fill_(10.0)

    history = _make_dummy_history(B=1, T=2, H=16, W=16)
    z_t = LatentContext(
        tokens=torch.randn(1, 4, 16),
        spatial_coords=torch.randn(1, 4, 3),
        feature_map=torch.randn(1, 2, 16, 4, 4),
    )

    # Camera is at [0, 0, 1.5] facing +X (yaw = 0).
    # Point 0: [-5, 0, 1.5] is strictly BEHIND camera (out of FOV in all frames).
    # Point 1: [+4, 0, 1.5] is squarely IN FOV at image center.
    pts = torch.tensor([[[[[-5.0, 0.0, 1.5], [4.0, 0.0, 1.5]]]]])  # [1, 1, 1, 2, 3]

    ev_with_fmap = agg(pts, history, z_t)
    ev_no_fmap = agg(pts, history, None)

    # Out-of-FOV anchor: strictly zero difference
    out_fov_diff = (ev_with_fmap[..., 0, :] - ev_no_fmap[..., 0, :]).abs().max().item()
    assert out_fov_diff == 0.0, f"Out-of-FOV leaked ctx_proj bias: {out_fov_diff}"

    # In-FOV anchor: must include non-zero visual context
    in_fov_diff = (ev_with_fmap[..., 1, :] - ev_no_fmap[..., 1, :]).abs().max().item()
    assert in_fov_diff > 1e-3, f"In-FOV anchor missing visual context: {in_fov_diff}"


def test_webots_dat_lazy_tcp_connect_and_actionable_error() -> None:
    """WebotsDATTrackingEnv(mode='tcp') must defer TCP connect until reset() and emit actionable error.

    中文说明：
    - 作用：自动化回归测试 `test_webots_dat_lazy_tcp_connect_and_actionable_error`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    import pytest
    from topobelief.envs.webots_dat_env import WebotsDATTrackingEnv

    # Constructing in TCP mode against an unused port must NOT raise in __init__
    env = WebotsDATTrackingEnv(host="127.0.0.1", port=19999, mode="tcp", socket_timeout_s=0.2)
    with pytest.raises(ConnectionError, match="eval.env_type=synthetic"):
        env.reset(seed=0)


def test_branch_evaluator_los_eval_stride_reduces_queries() -> None:
    """los_eval_stride=2 evaluates fewer LOS rays while preserving exact output shapes and simplex.

    中文说明：
    - 作用：自动化回归测试 `test_branch_evaluator_los_eval_stride_reduces_queries`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    B, K, S, H = 1, 4, 2, 12
    queried_counts = []

    def counting_probe(sc_bs, query: CurveQuery, z_bs, hist_bs) -> ClearanceOutput:
        queried_counts.append(query.ctrl_points.shape[1])
        BS, Q = query.ctrl_points.shape[0], query.ctrl_points.shape[1]
        return ClearanceOutput(
            min_clearance=torch.ones(BS, 1, Q) * 0.5,
            anchor_s=torch.zeros(BS, 1, Q, 1),
            anchor_pts=query.ctrl_points[:, None, :, :1, :],
            cover_radius=torch.zeros(BS, 1, Q),
        )

    cands = CandidateManeuverSet(
        trajectories=torch.randn(B, K, H, 3),
        velocities=torch.zeros(B, K, H, 3),
        yaws=torch.zeros(B, K, H),
        effort_costs=torch.zeros(B, K),
    )
    sc = CoupledScenarios(scene_codes=torch.zeros(B, S, 4, 16), target_trajs=torch.randn(B, S, H, 6))

    ev_full = NonAnticipativeBranchEvaluator(split_step=4, corridor_weight=0.0, los_eval_stride=1)
    ev_fast = NonAnticipativeBranchEvaluator(split_step=4, corridor_weight=0.0, los_eval_stride=2)

    dec_full = ev_full.evaluate(cands, sc, counting_probe)
    dec_fast = ev_fast.evaluate(cands, sc, counting_probe)
    assert dec_fast.scores.shape == dec_full.scores.shape == (B, K)
    assert queried_counts[1] < queried_counts[0], f"Expected fewer queries: {queried_counts}"
    obs_lik = dec_fast.diagnostics["obs_likelihoods"]
    assert torch.allclose(obs_lik.sum(dim=-1), torch.ones_like(obs_lik.sum(dim=-1)), atol=1e-5)


def test_scripts_run_without_pythonpath() -> None:
    """scripts/run_benchmark_suite.py must import cleanly with empty PYTHONPATH.

    中文说明：
    - 作用：自动化回归测试 `test_scripts_run_without_pythonpath`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    import os
    import subprocess
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    res = subprocess.run(
        [sys.executable, "scripts/run_benchmark_suite.py", "--help"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stderr: {res.stderr}"
