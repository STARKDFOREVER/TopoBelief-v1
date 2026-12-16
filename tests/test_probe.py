"""Unit tests for Section 4.3 Topological Probe: shapes, 1-Lipschitz bound (Prop. 2), pure-RGB vs depth switch & Stage 1.

1-Lipschitz 探针形状、单调锚点、Proposition 2 梯度范数与纯 RGB 深度不变性单元测试。
"""

from __future__ import annotations

import torch

from topobelief.core.types import CurveQuery, LatentContext, ObservationHistory, ObstaclePrimitives
from topobelief.models.flow.privileged_teacher import PrivilegedSceneTeacher
from topobelief.models.jepa.rgbd_jepa import RGBDSceneEncoder
from topobelief.models.probe.anchor_selector import LearnedAnchorSelector, UniformAnchorSelector
from topobelief.models.probe.lipschitz_probe import LipschitzCurveProbe
from topobelief.models.probe.tristate_evidence import TriStateEvidenceAggregator


def test_probe_output_shapes_and_monotonic_anchors() -> None:
    """Execute `test_probe_output_shapes_and_monotonic_anchors`.

    中文说明：
    - 作用：自动化回归测试 `test_probe_output_shapes_and_monotonic_anchors`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    B, S, N_g, d_g = 2, 4, 16, 64
    Q, P, N = 6, 3, 8

    selector = LearnedAnchorSelector(num_anchors=N, scene_dim=d_g, context_dim=128, hidden_dim=64)
    probe = LipschitzCurveProbe(
        anchor_selector=selector,
        evidence_aggregator=None,
        scene_dim=d_g,
        hidden_dim=64,
        use_spectral_norm=True,
    )
    scene_codes = torch.randn(B, S, N_g, d_g)
    query = CurveQuery(ctrl_points=torch.randn(B, Q, P, 3), curve_type="corridor")

    out = probe(scene_codes, query)
    assert out.min_clearance.shape == (B, S, Q)
    assert out.anchor_s.shape == (B, S, Q, N)
    assert out.anchor_pts.shape == (B, S, Q, N, 3)
    assert out.cover_radius.shape == (B, S, Q)
    assert torch.all(out.anchor_s >= 0.0) and torch.all(out.anchor_s <= 1.0)
    assert torch.allclose(out.anchor_s[..., 0], torch.zeros_like(out.anchor_s[..., 0]))
    assert torch.allclose(out.anchor_s[..., -1], torch.ones_like(out.anchor_s[..., -1]))
    assert torch.all(out.anchor_s[..., 1:] > out.anchor_s[..., :-1])


def test_probe_1_lipschitz_gradient_norm_proposition2() -> None:
    """Verify Proposition 2: ||grad_q F_psi(q; xi, e)||_2 <= 1 under spectral normalization.

    中文说明：
    - 作用：自动化回归测试 `test_probe_1_lipschitz_gradient_norm_proposition2`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    torch.manual_seed(0)
    selector = UniformAnchorSelector(num_anchors=4)
    probe = LipschitzCurveProbe(
        anchor_selector=selector,
        evidence_aggregator=None,
        scene_dim=32,
        hidden_dim=64,
        use_spectral_norm=True,
    )
    dummy_q = torch.randn(8, 3)
    dummy_bias = torch.randn(8, 192)  # 3 * hidden_dim
    probe.train()
    for _ in range(15):
        _ = probe.predict_point_clearance(dummy_q, dummy_bias)

    probe.eval()
    q_test = torch.randn(32, 3, requires_grad=True)
    bias_test = torch.randn(32, 192)
    val = probe.predict_point_clearance(q_test, bias_test)
    grads = torch.autograd.grad(val.sum(), q_test)[0]
    grad_norms = torch.linalg.norm(grads, dim=-1)
    assert torch.all(grad_norms <= 1.0 + 1e-3), f"Max grad norm exceeded 1: {grad_norms.max()}"


def _make_dummy_history(B: int, T: int, depth_val: float) -> ObservationHistory:
    """Execute `_make_dummy_history`.

    中文说明：
    - 作用：实现 `_make_dummy_history` 功能逻辑。
    - 输入：`B` (int)、`T` (int)、`depth_val` (float)。
    - 输出：`ObservationHistory` 类型结果。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    K = torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]).unsqueeze(0).expand(B, 3, 3).clone()
    return ObservationHistory(
        rgb=torch.rand(B, T, 3, 32, 32),
        depth=torch.full((B, T, 1, 32, 32), depth_val),
        cam_poses=torch.eye(4).view(1, 1, 4, 4).expand(B, T, 4, 4).clone(),
        cam_intrinsics=K,
        observer_state=torch.zeros(B, 9),
        target_hist=torch.zeros(B, T, 7),
        target_valid=torch.ones(B, T, dtype=torch.bool),
        dynamic_mask=torch.zeros(B, T, 1, 32, 32),
    )


def test_tristate_evidence_decoupled_rgb_vs_depth_switch() -> None:
    """Verify use_depth=False is strictly depth-invariant while use_depth=True uses metric depth.

    中文说明：
    - 作用：自动化回归测试 `test_tristate_evidence_decoupled_rgb_vs_depth_switch`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    torch.manual_seed(42)
    B, T, d, Hp, Wp = 1, 2, 32, 8, 8
    # Place anchor points strictly inside camera frustum (z > 0, small x/y)
    anchor_pts = torch.tensor([[[[[0.0, 0.0, 3.0], [0.1, -0.1, 6.0], [-0.1, 0.1, 2.0], [0.0, 0.0, 8.0]]]]])

    hist_d5 = _make_dummy_history(B, T, depth_val=5.0)
    hist_d1 = ObservationHistory(
        rgb=hist_d5.rgb,
        depth=torch.full((B, T, 1, 32, 32), 1.0),
        cam_poses=hist_d5.cam_poses,
        cam_intrinsics=hist_d5.cam_intrinsics,
        observer_state=hist_d5.observer_state,
        target_hist=hist_d5.target_hist,
        target_valid=hist_d5.target_valid,
        dynamic_mask=hist_d5.dynamic_mask,
    )
    z_t = LatentContext(
        tokens=torch.randn(B, T * Hp * Wp, d),
        spatial_coords=torch.randn(B, T * Hp * Wp, 3),
        feature_map=torch.randn(B, T, d, Hp, Wp),
    )

    # 1. Default Pure-RGB mode (use_depth=False): strictly invariant to depth map
    agg_rgb = TriStateEvidenceAggregator(context_dim=d, evidence_dim=16, use_depth=False)
    ev_rgb_5 = agg_rgb(anchor_pts, hist_d5, z_t)
    ev_rgb_1 = agg_rgb(anchor_pts, hist_d1, z_t)
    assert ev_rgb_5.shape == (B, 1, 1, 4, 16)
    assert torch.allclose(ev_rgb_5, ev_rgb_1, atol=1e-6), "Pure-RGB evidence must ignore history.depth"

    # 2. Explicit depth-prior ablation mode (use_depth=True): responds to metric depth
    agg_depth = TriStateEvidenceAggregator(context_dim=d, evidence_dim=16, use_depth=True)
    ev_depth_5 = agg_depth(anchor_pts, hist_d5, z_t)
    ev_depth_1 = agg_depth(anchor_pts, hist_d1, z_t)
    assert ev_depth_5.shape == (B, 1, 1, 4, 16)
    assert not torch.allclose(ev_depth_5, ev_depth_1, atol=1e-4), "Depth-prior mode must respond to history.depth"


def test_pure_rgb_jepa_encoder_depth_invariance() -> None:
    """Verify native pure-RGB JEPA encoder ignores history.depth completely.

    中文说明：
    - 作用：自动化回归测试 `test_pure_rgb_jepa_encoder_depth_invariance`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    torch.manual_seed(7)
    enc = RGBDSceneEncoder(embed_dim=64, patch_size=16, num_layers=2, num_heads=4)
    enc.eval()
    hist_a = _make_dummy_history(B=1, T=2, depth_val=2.0)
    hist_b = ObservationHistory(
        rgb=hist_a.rgb,
        depth=torch.full((1, 2, 1, 32, 32), 18.0),
        cam_poses=hist_a.cam_poses,
        cam_intrinsics=hist_a.cam_intrinsics,
        observer_state=hist_a.observer_state,
        target_hist=hist_a.target_hist,
        target_valid=hist_a.target_valid,
        dynamic_mask=hist_a.dynamic_mask,
    )
    with torch.no_grad():
        z_a = enc(hist_a)
        z_b = enc(hist_b)
    assert torch.allclose(z_a.tokens, z_b.tokens, atol=1e-6)
    assert torch.allclose(z_a.feature_map, z_b.feature_map, atol=1e-6)


def test_privileged_teacher_and_probe_stage1_smoke() -> None:
    """Execute `test_privileged_teacher_and_probe_stage1_smoke`.

    中文说明：
    - 作用：自动化回归测试 `test_privileged_teacher_and_probe_stage1_smoke`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    B = 2
    teacher = PrivilegedSceneTeacher(num_scene_tokens=16, scene_dim=64, num_heads=4, num_layers=1)
    selector = LearnedAnchorSelector(num_anchors=6, scene_dim=64, context_dim=64, hidden_dim=64)
    probe = LipschitzCurveProbe(
        anchor_selector=selector, evidence_aggregator=None, scene_dim=64, hidden_dim=64
    )
    obstacles = ObstaclePrimitives(
        boxes=torch.randn(B, 4, 7),
        box_valid=torch.ones(B, 4, dtype=torch.bool),
        cylinders=torch.randn(B, 2, 5),
        cyl_valid=torch.ones(B, 2, dtype=torch.bool),
    )
    xi = teacher.encode_gt(obstacles).unsqueeze(1)
    out = probe(xi, CurveQuery(ctrl_points=torch.randn(B, 5, 2, 3), curve_type="los"))
    assert out.min_clearance.shape == (B, 1, 5)


def test_jepa_encoder_se3_global_invariance() -> None:
    """Verify ego-centric Plucker canonicalization makes JEPA tokens invariant to global SE(3) shift.

    中文说明：
    - 作用：回归测试自车规范化 Plücker 射线编码的全局 SE(3) 不变性。
    - 输入：无额外输入参数。
    - 输出：无返回值（完成断言校验）。
    - 计算方法：对历史相机位姿施加全局刚体平移与旋转，校验 `z_t.tokens` 与 `z_t.feature_map` 严格不变。
    """
    torch.manual_seed(11)
    enc = RGBDSceneEncoder(embed_dim=64, patch_size=16, num_layers=2, num_heads=4).eval()
    hist_a = _make_dummy_history(B=1, T=3, depth_val=4.0)
    # Give camera a realistic multi-frame translation
    hist_a.cam_poses[:, 1, 0, 3] = 0.5
    hist_a.cam_poses[:, 2, 0, 3] = 1.1
    hist_a.cam_poses[:, 2, 1, 3] = -0.3

    # Apply large global SE(3) rigid transform (90 deg yaw + 500m translation)
    T_global = torch.eye(4).view(1, 1, 4, 4)
    T_global[0, 0, 0, 0] = 0.0
    T_global[0, 0, 0, 1] = -1.0
    T_global[0, 0, 1, 0] = 1.0
    T_global[0, 0, 1, 1] = 0.0
    T_global[0, 0, :3, 3] = torch.tensor([500.0, -300.0, 100.0])

    hist_b = ObservationHistory(
        rgb=hist_a.rgb,
        depth=hist_a.depth,
        cam_poses=torch.matmul(T_global, hist_a.cam_poses),
        cam_intrinsics=hist_a.cam_intrinsics,
        observer_state=hist_a.observer_state,
        target_hist=hist_a.target_hist,
        target_valid=hist_a.target_valid,
        dynamic_mask=hist_a.dynamic_mask,
    )
    with torch.no_grad():
        z_a = enc(hist_a)
        z_b = enc(hist_b)
    assert torch.allclose(z_a.tokens, z_b.tokens, atol=1e-4), (
        f"JEPA tokens drifted under global SE(3) transform: max diff={(z_a.tokens - z_b.tokens).abs().max():.6f}"
    )
    assert torch.allclose(z_a.feature_map, z_b.feature_map, atol=1e-4)


def test_latent_epipolar_evidence_multiview_consistency_sensitivity() -> None:
    """Verify LatentEpipolarEvidenceAggregator distinguishes multi-view consistent vs inconsistent JEPA features.

    中文说明：
    - 作用：回归测试多视角潜空间极线一致性编码（区分表面一致特征与遮挡/视差冲突特征）。
    - 输入：无额外输入参数。
    - 输出：无返回值（完成断言校验）。
    - 计算方法：构造两帧特征完全一致与两帧特征互斥但幅度相同的 JEPA 特征图，校验输出潜证据存在显著差异。
    """
    torch.manual_seed(19)
    B, T, d, Hp, Wp = 1, 2, 32, 8, 8
    anchor_pts = torch.tensor([[[[[0.0, 0.0, 4.0], [0.1, -0.1, 5.0]]]]])
    hist = _make_dummy_history(B, T, depth_val=4.0)
    hist.cam_poses[:, 1, 0, 3] = 0.4

    base_fmap = torch.randn(B, 1, d, Hp, Wp)
    # Consistent across views (simulating a true 3D surface)
    fmap_consistent = torch.cat([base_fmap, base_fmap], dim=1)
    # Inconsistent across views (simulating parallax / occlusion disagreement)
    fmap_inconsistent = torch.cat([base_fmap, -base_fmap], dim=1)

    z_cons = LatentContext(
        tokens=torch.randn(B, T * Hp * Wp, d),
        spatial_coords=torch.randn(B, T * Hp * Wp, 3),
        feature_map=fmap_consistent,
    )
    z_incons = LatentContext(
        tokens=z_cons.tokens,
        spatial_coords=z_cons.spatial_coords,
        feature_map=fmap_inconsistent,
    )

    agg = TriStateEvidenceAggregator(context_dim=d, evidence_dim=16, use_depth=False).eval()
    with torch.no_grad():
        ev_cons = agg(anchor_pts, hist, z_cons)
        ev_incons = agg(anchor_pts, hist, z_incons)

    diff = (ev_cons - ev_incons).abs().max().item()
    assert diff > 1e-3, f"Expected epipolar evidence to distinguish consistent vs conflicting views, got diff={diff}"
