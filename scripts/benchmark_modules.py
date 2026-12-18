#!/usr/bin/env python3
"""Per-module I/O, functional correctness, and latency benchmark suite for TopoBelief v2.

Tests every core module in isolation with real simulator observations (and optional trained
Stage 1/2/3 checkpoints), reporting:
  - Input / Output tensor shapes & finite checks
  - Parameter counts (total / trainable)
  - Warmup-excluded median & mean latency (ms)
  - Module-specific functional, mathematical, and physical effectiveness metrics

Usage:
    PYTHONPATH=. python3 scripts/benchmark_modules.py         --device cpu         --stage1-ckpt checkpoints/mini_v4_stage1.pt         --stage2-ckpt checkpoints/mini_v4_stage2.pt         --stage3-ckpt checkpoints/mini_v4_stage3.pt         --output-json outputs/module_benchmark.json

逐模块独立基准测试脚本（8 大模块输入输出契约、参数量、CPU/GPU 延迟与数值有限性验证）。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

import topobelief.models  # noqa: F401 - populate registries
from topobelief.core.geometry import compute_curve_min_clearance, relative_pose
from topobelief.core.types import CurveQuery, ObservationHistory
from topobelief.core.types import ObservationHistory, ObstaclePrimitives
from topobelief.models.world_model import TopoBeliefWorldModel


def _sync(device: torch.device) -> None:
    """Execute `_sync`.

    中文说明：
    - 作用：实现 `_sync` 功能逻辑。
    - 输入：`device` (torch.device)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 1,
    runs: int = 5,
) -> Tuple[Any, Dict[str, float]]:
    """Execute `_time_fn`.

    中文说明：
    - 作用：实现 `_time_fn` 功能逻辑。
    - 输入：`fn` (Callable[[], Any])、`device` (torch.device)、`warmup` (int)、`runs` (int)。
    - 输出：`Tuple[Any, Dict[str, float]]` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    out = None
    for _ in range(max(warmup, 0)):
        out = fn()
        _sync(device)
    times_ms: List[float] = []
    for _ in range(max(runs, 1)):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return out, {
        "median_ms": round(statistics.median(times_ms), 3),
        "mean_ms": round(statistics.mean(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
    }


def _count_params(module: Optional[torch.nn.Module]) -> Dict[str, int]:
    """Execute `_count_params`.

    中文说明：
    - 作用：实现 `_count_params` 功能逻辑。
    - 输入：`module` (Optional[torch.nn.Module])。
    - 输出：`Dict[str, int]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if module is None:
        return {"total": 0, "trainable": 0}
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def _is_finite(t: Optional[torch.Tensor]) -> bool:
    """Execute `_is_finite`.

    中文说明：
    - 作用：实现 `_is_finite` 功能逻辑。
    - 输入：`t` (Optional[torch.Tensor])。
    - 输出：`bool` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    return True if t is None else bool(torch.isfinite(t).all().item())


def _shape(t: Optional[torch.Tensor]) -> Optional[List[int]]:
    """Execute `_shape`.

    中文说明：
    - 作用：实现 `_shape` 功能逻辑。
    - 输入：`t` (Optional[torch.Tensor])。
    - 输出：`Optional[List[int]]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    return None if t is None else list(t.shape)


def _load_optional_checkpoints(
    wm: TopoBeliefWorldModel,
    stage1_ckpt: Optional[str],
    stage2_ckpt: Optional[str],
    stage3_ckpt: Optional[str],
    device: torch.device,
) -> List[str]:
    """Execute `_load_optional_checkpoints`.

    中文说明：
    - 作用：实现 `_load_optional_checkpoints` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`stage1_ckpt` (Optional[str])、`stage2_ckpt` (Optional[str])、`stage3_ckpt` (Optional[str])、`device` (torch.device)。
    - 输出：`List[str]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；序列化或安全恢复模型权重字典（state_dict）与训练元信息。
    """
    loaded: List[str] = []
    for path in [stage1_ckpt, stage2_ckpt, stage3_ckpt]:
        if path and os.path.exists(path):
            ckpt = torch.load(path, map_location=device, weights_only=False)
            for k, mod in [
                ("jepa", wm.jepa),
                ("flow", wm.flow),
                ("probe", wm.probe),
                ("teacher", wm.teacher),
                ("action_expert", getattr(wm, "action_expert", None)),
            ]:
                if k in ckpt and mod is not None:
                    mod.load_state_dict(ckpt[k], strict=False)
            loaded.append(path)
    return loaded


def _collect_sample_pair(
    device: torch.device,
    seed: int = 7,
) -> Tuple[ObservationHistory, ObservationHistory, Any]:
    """Roll out 2 consecutive simulator observations (t and t+2) plus ground-truth obstacles.

    中文说明：
    - 作用：实现 `_collect_sample_pair` 功能逻辑。
    - 输入：`device` (torch.device)、`seed` (int)。
    - 输出：`Tuple[ObservationHistory, ObservationHistory, Any]` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    from topobelief.core.types import StrategicDecision

    K_bm = torch.tensor([[[128.0, 0.0, 64.0], [0.0, 128.0, 64.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    history = ObservationHistory(
        rgb=torch.rand(1, 4, 3, 128, 128),
        cam_poses=torch.eye(4).view(1, 1, 4, 4).expand(1, 4, 4, 4).clone(),
        cam_intrinsics=K_bm,
        observer_state=torch.zeros(1, 9),
        target_hist=torch.tensor([[[4.0, 0.0, 1.5, 0.5, 0.0, 0.0, 0.0]]]).expand(1, 4, 7).clone(),
        target_valid=torch.ones(1, 4, dtype=torch.bool),
        dynamic_mask=torch.zeros(1, 4, 1, 128, 128),
    )
    obstacles = ObstaclePrimitives(
        boxes=torch.tensor([[[2.0, 0.0, 1.5, 0.5, 0.5, 1.5, 0.0]]]),
        box_valid=torch.tensor([[True]]),
        cylinders=torch.zeros(1, 1, 5),
        cyl_valid=torch.tensor([[False]]),
    )
    hist_t, _ = env.reset(seed=seed)
    obstacles = env._obstacles
    # Advance 2 steps using a small forward/yaw step to obtain a true future observation pair
    hist_fut = hist_t
    for _ in range(2):
        obs_pos = hist_fut.observer_state[:, :3].clone()
        obs_yaw = hist_fut.observer_state[:, 6].clone()
        next_pos = obs_pos + torch.tensor([[0.20, 0.05, 0.0]], dtype=obs_pos.dtype)
        dummy_dec = StrategicDecision(
            best_idx=torch.zeros(1, dtype=torch.long),
            scores=torch.zeros(1, 1),
            best_trajectory=next_pos.unsqueeze(1).expand(1, 12, 3).clone(),
            best_yaw=(obs_yaw + 0.05).unsqueeze(1).expand(1, 12).clone(),
            diagnostics={},
        )
        hist_fut, _ = env.step(dummy_dec)
    return hist_t.to(device), hist_fut.to(device), obstacles.to(device)


def bench_jepa(
    wm: TopoBeliefWorldModel,
    hist_t: ObservationHistory,
    hist_fut: ObservationHistory,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Tuple[Dict[str, Any], Any]:
    """Execute `bench_jepa`.

    中文说明：
    - 作用：实现 `bench_jepa` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`hist_t` (ObservationHistory)、`hist_fut` (ObservationHistory)、`device` (torch.device)、`warmup` (int)、`runs` (int)。
    - 输出：`Tuple[Dict[str, Any], Any]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    with torch.no_grad():
        z_t, enc_timing = _time_fn(lambda: wm.encode_scene(hist_t), device, warmup, runs)
        z_fut = wm.jepa.target_encoder(hist_fut)
        delta_pose = relative_pose(hist_t.cam_poses[:, -1], hist_fut.cam_poses[:, -1])
        delta_t = torch.full((hist_t.rgb.shape[0],), 2.0, device=device, dtype=hist_t.rgb.dtype)
        pred_toks, pred_timing = _time_fn(
            lambda: wm.jepa.predictor.predict(z_t, delta_pose, delta_t), device, warmup, runs
        )

        # Functional quality: token spread (anti-collapse) & predictor cosine similarity vs random
        tok_std = float(z_t.tokens.std(dim=-2).mean().item())
        cos_pred = float(F.cosine_similarity(pred_toks, z_fut.tokens, dim=-1).mean().item())
        rand_toks = torch.randn_like(z_fut.tokens)
        cos_rand = float(F.cosine_similarity(rand_toks, z_fut.tokens, dim=-1).mean().item())
        finite = _is_finite(z_t.tokens) and _is_finite(z_t.feature_map) and _is_finite(pred_toks)

    passed = finite and tok_std > 0.05 and cos_pred > cos_rand
    report = {
        "module": "DenseRGBDJEPA (Encoder + Predictor)",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(wm.jepa),
        "inputs": {"rgb": _shape(hist_t.rgb), "cam_poses": _shape(hist_t.cam_poses)},
        "outputs": {
            "tokens": _shape(z_t.tokens),
            "spatial_coords": _shape(z_t.spatial_coords),
            "feature_map": _shape(z_t.feature_map),
            "pred_tokens": _shape(pred_toks),
        },
        "latency_ms": {
            "encode_median_ms": enc_timing["median_ms"],
            "predict_median_ms": pred_timing["median_ms"],
        },
        "metrics": {
            "all_finite": finite,
            "token_spatial_std": round(tok_std, 4),
            "pred_vs_fut_cos_sim": round(cos_pred, 4),
            "random_baseline_cos_sim": round(cos_rand, 4),
        },
    }
    return report, z_t


def bench_teacher(
    wm: TopoBeliefWorldModel,
    obstacles: Any,
    hist_t: ObservationHistory,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Tuple[Dict[str, Any], Optional[torch.Tensor]]:
    """Execute `bench_teacher`.

    中文说明：
    - 作用：实现 `bench_teacher` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`obstacles` (Any)、`hist_t` (ObservationHistory)、`device` (torch.device)、`warmup` (int)、`runs` (int)。
    - 输出：`Tuple[Dict[str, Any], Optional[torch.Tensor]]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    if wm.teacher is None:
        return {"module": "PrivilegedSceneTeacher", "status": "SKIP", "reason": "teacher=None"}, None

    with torch.no_grad():
        gt_codes, timing = _time_fn(
            lambda: wm.teacher.encode_gt(obstacles, history=hist_t), device, warmup, runs
        )
        # Perturb obstacles slightly to verify geometric sensitivity
        obs_shifted = type(obstacles)(
            boxes=obstacles.boxes.clone(),
            box_valid=obstacles.box_valid.clone(),
            cylinders=obstacles.cylinders.clone(),
            cyl_valid=obstacles.cyl_valid.clone(),
        )
        obs_shifted.boxes[..., :2] = obs_shifted.boxes[..., :2] + 1.5
        shifted_codes = wm.teacher.encode_gt(obs_shifted, history=hist_t)

        code_std = float(gt_codes.std().item())
        perturb_diff = float((gt_codes - shifted_codes).abs().mean().item())
        finite = _is_finite(gt_codes)

    passed = finite and code_std > 0.05 and perturb_diff > 1e-4
    report = {
        "module": "PrivilegedSceneTeacher (Multimodal RGB-D + Obstacles)",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(wm.teacher),
        "inputs": {"boxes": _shape(obstacles.boxes), "cylinders": _shape(obstacles.cylinders)},
        "outputs": {"scene_codes": _shape(gt_codes)},
        "latency_ms": timing,
        "metrics": {
            "all_finite": finite,
            "code_std": round(code_std, 4),
            "obstacle_shift_sensitivity": round(perturb_diff, 4),
        },
    }
    return report, gt_codes


def bench_stc_flow(
    wm: TopoBeliefWorldModel,
    z_t: Any,
    hist_t: ObservationHistory,
    num_scenarios: int,
    ode_steps: int,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Tuple[Dict[str, Any], Any]:
    """Execute `bench_stc_flow`.

    中文说明：
    - 作用：实现 `bench_stc_flow` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`z_t` (Any)、`hist_t` (ObservationHistory)、`num_scenarios` (int)、`ode_steps` (int)、`device` (torch.device) 等共 8 个参数。
    - 输出：`Tuple[Dict[str, Any], Any]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    with torch.no_grad():
        scenarios, timing = _time_fn(
            lambda: wm.imagine_coupled_scenarios(
                z_t, hist_t, num_scenarios=num_scenarios, ode_steps=ode_steps
            ),
            device,
            warmup,
            runs,
        )
        # 1. Translation invariance of TargetHistoryEncoder under +1000m world shift + tail occlusion
        th = hist_t.target_hist.clone()
        B, T, _ = th.shape
        tv = torch.ones(B, T, dtype=torch.bool, device=device)
        if T >= 3:
            tv[:, -2:] = False
        th_shift = th.clone()
        th_shift[..., :3] = th_shift[..., :3] + torch.tensor([1000.0, -500.0, 200.0], device=device)
        enc = wm.flow.velocity_field.target_hist_enc
        trans_err = float(
            (enc(th, tv, B, device, th.dtype) - enc(th_shift, tv, B, device, th.dtype)).abs().max().item()
        )
        # 2. Last-valid-frame anchoring check
        anchor = wm.flow._anchor_origin(th, device, th.dtype, B, target_valid=tv)
        expected_idx = max(T - 3, 0) if T >= 3 else T - 1
        anchor_err = float((anchor[:, 0] - th[:, expected_idx, :3]).abs().max().item())

        # 3. Multi-modal diversity across S scenarios
        traj_std_s = float(scenarios.target_trajs[..., :3].std(dim=1).mean().item())
        scene_std_s = float(scenarios.scene_codes.std(dim=1).mean().item())
        finite = _is_finite(scenarios.scene_codes) and _is_finite(scenarios.target_trajs)

    passed = finite and trans_err < 1e-4 and anchor_err < 1e-6 and traj_std_s > 1e-3
    report = {
        "module": f"STC-Flow (OT-CFM, S={num_scenarios}, ODE={ode_steps})",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(wm.flow),
        "inputs": {"z_tokens": _shape(z_t.tokens), "target_hist": _shape(hist_t.target_hist)},
        "outputs": {
            "scene_codes": _shape(scenarios.scene_codes),
            "target_trajs": _shape(scenarios.target_trajs),
        },
        "latency_ms": timing,
        "metrics": {
            "all_finite": finite,
            "translation_invariance_1000m_err": trans_err,
            "occluded_anchor_err": anchor_err,
            "scenario_traj_diversity_std_m": round(traj_std_s, 4),
            "scenario_scene_diversity_std": round(scene_std_s, 4),
        },
    }
    return report, scenarios


def bench_evidence(
    wm: TopoBeliefWorldModel,
    z_t: Any,
    hist_t: ObservationHistory,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Dict[str, Any]:
    """Execute `bench_evidence`.

    中文说明：
    - 作用：实现 `bench_evidence` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`z_t` (Any)、`hist_t` (ObservationHistory)、`device` (torch.device)、`warmup` (int)、`runs` (int)。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    agg = getattr(wm.probe, "evidence_aggregator", None)
    if agg is None:
        return {"module": "TriStateEvidenceAggregator", "status": "SKIP", "reason": "evidence_aggregator=None"}

    B = hist_t.rgb.shape[0]
    cam_pos = hist_t.cam_poses[:, -1, :3, 3]  # [B, 3]
    cam_fwd = hist_t.cam_poses[:, -1, :3, 2]  # [B, 3] optical +Z
    in_fov_pt = cam_pos + 3.0 * cam_fwd
    out_fov_pt = cam_pos - 4.0 * cam_fwd
    pts = torch.stack([out_fov_pt, in_fov_pt], dim=1).view(B, 1, 1, 2, 3)

    with torch.no_grad():
        ev_with_z, timing = _time_fn(lambda: agg(pts, hist_t, z_t), device, warmup, runs)
        ev_no_z = agg(pts, hist_t, None)
        out_fov_leak = float((ev_with_z[..., 0, :] - ev_no_z[..., 0, :]).abs().max().item())
        in_fov_gain = float((ev_with_z[..., 1, :] - ev_no_z[..., 1, :]).abs().max().item())
        finite = _is_finite(ev_with_z)

    passed = finite and out_fov_leak == 0.0 and in_fov_gain > 1e-4
    return {
        "module": "LatentEpipolarEvidenceAggregator (Pure-RGB)",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(agg),
        "inputs": {"anchor_pts": _shape(pts), "feature_map": _shape(z_t.feature_map)},
        "outputs": {"evidence": _shape(ev_with_z)},
        "latency_ms": timing,
        "metrics": {
            "all_finite": finite,
            "out_of_fov_ctx_leak": out_fov_leak,
            "in_fov_visual_gain": round(in_fov_gain, 4),
        },
    }


def bench_probe(
    wm: TopoBeliefWorldModel,
    scenarios: Any,
    obstacles: Any,
    z_t: Any,
    hist_t: ObservationHistory,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Dict[str, Any]:
    """Execute `bench_probe`.

    中文说明：
    - 作用：实现 `bench_probe` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`scenarios` (Any)、`obstacles` (Any)、`z_t` (Any)、`hist_t` (ObservationHistory)、`device` (torch.device) 等共 8 个参数。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    B = hist_t.rgb.shape[0]
    p_obs = hist_t.observer_state[:, :3]
    p_tgt = hist_t.target_hist[:, -1, :3]
    # Construct 16 LOS rays + 8 curved 4-vertex corridors around the scene
    Q_los = 16
    offsets = torch.linspace(-2.0, 2.0, Q_los, device=device).view(1, Q_los, 1)
    p0_los = p_obs[:, None, :].expand(B, Q_los, 3).clone()
    p1_los = p_tgt[:, None, :].expand(B, Q_los, 3).clone()
    p1_los[..., 1] = p1_los[..., 1] + offsets.squeeze(-1)
    los_ctrl = torch.stack([p0_los, p1_los], dim=-2)  # [B, Q_los, 2, 3]

    # Curved L-shaped corridor (P=3) to test exact arc-length cover radius
    cor_ctrl = torch.tensor(
        [[[[0.0, 0.0, 1.5], [2.0, 0.0, 1.5], [2.0, 2.0, 1.5]]]], device=device
    ).expand(B, 1, 3, 3)

    sc_1 = scenarios.scene_codes[:, :1]  # [B, 1, N_g, d_g]
    with torch.no_grad():
        out_los, timing_los = _time_fn(
            lambda: wm.probe(sc_1, CurveQuery(los_ctrl, "los"), z_t, hist_t), device, warmup, runs
        )
        out_cor, timing_cor = _time_fn(
            lambda: wm.probe(sc_1, CurveQuery(cor_ctrl, "corridor"), z_t, hist_t), device, warmup, runs
        )
        gt_clear, _ = compute_curve_min_clearance(los_ctrl, obstacles, num_samples=48)
        pred_clear = out_los.min_clearance[:, 0]
        mae_m = float((pred_clear - gt_clear).abs().mean().item())
        sign_acc = float(((pred_clear > 0) == (gt_clear > 0)).float().mean().item())
        conf_mean = float(out_los.confidence.mean().item()) if out_los.confidence is not None else -1.0
        conf_in_range = (
            bool(((out_los.confidence >= 0.0) & (out_los.confidence <= 1.0)).all().item())
            if out_los.confidence is not None
            else True
        )
        cor_cover = float(out_cor.cover_radius.mean().item())
        anchors_mono = bool((out_cor.anchor_s[..., 1:] >= out_cor.anchor_s[..., :-1] - 1e-6).all().item())

    # Empirical Proposition 2 check: max ||grad_q F_psi||_2 <= 1
    q = torch.randn(2, 1, 8, 8, 3, device=device, requires_grad=True)
    cond_bias = torch.randn(2, 1, 8, 8, wm.probe.q_in.out_features * 5, device=device)
    y = wm.probe.predict_point_clearance(q, cond_bias)
    lip_max = float(torch.autograd.grad(y.sum(), q)[0].norm(dim=-1).max().item())

    finite = _is_finite(out_los.min_clearance) and _is_finite(out_cor.cover_radius)
    passed = finite and lip_max <= 1.0 + 1e-4 and conf_in_range and anchors_mono
    return {
        "module": "LipschitzCurveProbe (5-Block 1-Lip + ConfHead)",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(wm.probe),
        "inputs": {"los_ctrl": _shape(los_ctrl), "cor_ctrl": _shape(cor_ctrl)},
        "outputs": {
            "min_clearance": _shape(out_los.min_clearance),
            "anchor_pts": _shape(out_los.anchor_pts),
            "cover_radius": _shape(out_los.cover_radius),
            "confidence": _shape(out_los.confidence),
        },
        "latency_ms": {
            "los_16_median_ms": timing_los["median_ms"],
            "corridor_1_median_ms": timing_cor["median_ms"],
        },
        "metrics": {
            "all_finite": finite,
            "prop2_max_lip_norm": round(lip_max, 5),
            "anchors_monotonic": anchors_mono,
            "curved_corridor_arc_cover_m": round(cor_cover, 4),
            "los_gt_mae_m": round(mae_m, 4),
            "los_sign_accuracy": round(sign_acc, 4),
            "conf_mean": round(conf_mean, 4),
        },
    }


def bench_candidates(
    wm: TopoBeliefWorldModel,
    hist_t: ObservationHistory,
    scenarios: Any,
    z_t: Any,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Tuple[Dict[str, Any], Any]:
    """Execute `bench_candidates`.

    中文说明：
    - 作用：实现 `bench_candidates` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`hist_t` (ObservationHistory)、`scenarios` (Any)、`z_t` (Any)、`device` (torch.device)、`warmup` (int) 等共 7 个参数。
    - 输出：`Tuple[Dict[str, Any], Any]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    with torch.no_grad():
        cands, timing = _time_fn(
            lambda: wm.generate_candidates(hist_t.observer_state, scenarios, z_t=z_t),
            device,
            warmup,
            runs,
        )
        p0 = hist_t.observer_state[:, :3]
        start_jump = float(torch.linalg.norm(cands.trajectories[:, :, 0, :] - p0[:, None, :], dim=-1).max().item())
        max_speed = float(torch.linalg.norm(cands.velocities, dim=-1).max().item())
        traj_spread = float(cands.trajectories[:, :, -1, :].std(dim=1).mean().item())
        finite = _is_finite(cands.trajectories) and _is_finite(cands.velocities) and _is_finite(cands.yaws)

    ae = getattr(wm, "action_expert", None)
    passed = finite and traj_spread > 1e-3
    report = {
        "module": "CandidateGenerator (+ ActionExpert)",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(ae),
        "inputs": {"observer_state": _shape(hist_t.observer_state), "scenarios_S": scenarios.scene_codes.shape[1]},
        "outputs": {
            "trajectories": _shape(cands.trajectories),
            "velocities": _shape(cands.velocities),
            "yaws": _shape(cands.yaws),
            "corridor_ctrl": _shape(cands.corridor_ctrl),
        },
        "latency_ms": timing,
        "metrics": {
            "all_finite": finite,
            "num_candidates_K": cands.trajectories.shape[1],
            "max_step0_jump_m": round(start_jump, 4),
            "max_cand_speed_mps": round(max_speed, 4),
            "terminal_diversity_std_m": round(traj_spread, 4),
        },
    }
    return report, cands


def bench_planner(
    wm: TopoBeliefWorldModel,
    candidates: Any,
    scenarios: Any,
    z_t: Any,
    hist_t: ObservationHistory,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Tuple[Dict[str, Any], Any]:
    """Execute `bench_planner`.

    中文说明：
    - 作用：实现 `bench_planner` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`candidates` (Any)、`scenarios` (Any)、`z_t` (Any)、`hist_t` (ObservationHistory)、`device` (torch.device) 等共 8 个参数。
    - 输出：`Tuple[Dict[str, Any], Any]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    eval_kwargs: Dict[str, Any] = dict(
        candidates=candidates,
        scenarios=scenarios,
        probe_fn=wm.probe,
        z_t=z_t,
        history=hist_t,
    )
    if getattr(wm.planner, "supports_jepa_predictor", False):
        eval_kwargs["jepa_predictor"] = wm.jepa.predictor

    with torch.no_grad():
        decision, timing = _time_fn(lambda: wm.planner.evaluate(**eval_kwargs), device, warmup, runs)
        obs_lik = decision.diagnostics.get("obs_likelihoods")
        simplex_err = (
            float((obs_lik.sum(dim=-1) - 1.0).abs().max().item()) if obs_lik is not None else 0.0
        )
        jepa_active = float(decision.diagnostics.get("jepa_predictor_active", 0.0))
        score_spread = float(decision.scores.std(dim=-1).mean().item())
        finite = _is_finite(decision.scores) and _is_finite(decision.best_trajectory)

    passed = finite and simplex_err < 1e-4
    report = {
        "module": f"StrategicPlanner ({type(wm.planner).__name__})",
        "status": "PASS" if passed else "WARN",
        "params": {"total": 0, "trainable": 0},
        "inputs": {"candidates_K": candidates.trajectories.shape[1], "scenarios_S": scenarios.scene_codes.shape[1]},
        "outputs": {
            "scores": _shape(decision.scores),
            "best_trajectory": _shape(decision.best_trajectory),
            "best_yaw": _shape(decision.best_yaw),
        },
        "latency_ms": timing,
        "metrics": {
            "all_finite": finite,
            "best_idx": int(decision.best_idx[0].item()),
            "score_spread_std": round(score_spread, 4),
            "obs_likelihood_simplex_err": simplex_err,
            "jepa_predictor_active": jepa_active,
        },
    }
    return report, decision


def bench_executor(
    wm: TopoBeliefWorldModel,
    decision: Any,
    hist_t: ObservationHistory,
    scenarios: Any,
    z_t: Any,
    device: torch.device,
    warmup: int,
    runs: int,
) -> Dict[str, Any]:
    # Mode A: Standard RGB-D history
    """Execute `bench_executor`.

    中文说明：
    - 作用：实现 `bench_executor` 功能逻辑。
    - 输入：`wm` (TopoBeliefWorldModel)、`decision` (Any)、`hist_t` (ObservationHistory)、`scenarios` (Any)、`z_t` (Any)、`device` (torch.device) 等共 8 个参数。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；利用相机内参与 SE(3) 外参将像素网格反投影为三维射线/Plücker 几何编码。
    """
    (dec_rgbd, diag_rgbd), timing_rgbd = _time_fn(
        lambda: wm.executor.refine(
            decision=decision, history=hist_t, scenarios=scenarios, probe_fn=wm.probe, z_t=z_t
        ),
        device,
        warmup,
        runs,
    )
    # Mode B: Pure-RGB history (depth zeroed out -> activates 1-shot RTI SDF safety fallback)
    hist_rgb = ObservationHistory(
        rgb=hist_t.rgb,
        depth=torch.zeros_like(hist_t.depth),
        cam_poses=hist_t.cam_poses,
        cam_intrinsics=hist_t.cam_intrinsics,
        observer_state=hist_t.observer_state,
        target_hist=hist_t.target_hist,
        target_valid=hist_t.target_valid,
        dynamic_mask=hist_t.dynamic_mask,
    )
    (dec_rgb, diag_rgb), timing_rgb = _time_fn(
        lambda: wm.executor.refine(
            decision=decision, history=hist_rgb, scenarios=scenarios, probe_fn=wm.probe, z_t=z_t
        ),
        device,
        warmup,
        runs,
    )
    finite = _is_finite(dec_rgbd.best_trajectory) and _is_finite(dec_rgb.best_trajectory)
    fallback_ok = float(diag_rgb.get("pure_rgb_obs_fallback", 0.0)) == 1.0
    a_max = float(getattr(wm.executor, "a_max", 10.0))
    acc_ok = float(diag_rgbd.get("max_acc_hf", 0.0)) <= a_max + 0.5
    passed = finite and fallback_ok and acc_ok
    return {
        "module": f"Executor ({type(wm.executor).__name__})",
        "status": "PASS" if passed else "WARN",
        "params": _count_params(wm.executor),
        "inputs": {"ref_trajectory": _shape(decision.best_trajectory)},
        "outputs": {"refined_trajectory": _shape(dec_rgbd.best_trajectory)},
        "latency_ms": {
            "rgbd_median_ms": timing_rgbd["median_ms"],
            "pure_rgb_median_ms": timing_rgb["median_ms"],
        },
        "metrics": {
            "all_finite": finite,
            "rgbd_max_acc_hf_mps2": round(float(diag_rgbd.get("max_acc_hf", 0.0)), 4),
            "rgbd_max_rate_hf_rads": round(float(diag_rgbd.get("max_rate_hf", 0.0)), 4),
            "pure_rgb_obs_fallback": float(diag_rgb.get("pure_rgb_obs_fallback", 0.0)),
            "pure_rgb_max_acc_hf_mps2": round(float(diag_rgb.get("max_acc_hf", 0.0)), 4),
        },
    }


def run_module_benchmarks(
    device_str: str = "cpu",
    planner_cfg: str = "topo_unique",
    flow_cfg: str = "stc_flow",
    jepa_cfg: str = "dense_rgb_jepa",
    probe_cfg: str = "lipschitz_learned_anchor",
    stage1_ckpt: Optional[str] = None,
    stage2_ckpt: Optional[str] = None,
    stage3_ckpt: Optional[str] = None,
    num_scenarios: int = 6,
    ode_steps: int = 2,
    warmup: int = 1,
    runs: int = 3,
    selected_modules: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute `run_module_benchmarks`.

    中文说明：
    - 作用：实现 `run_module_benchmarks` 功能逻辑。
    - 输入：`device_str` (str)、`planner_cfg` (str)、`flow_cfg` (str)、`jepa_cfg` (str)、`probe_cfg` (str)、`stage1_ckpt` (Optional[str]) 等共 13 个参数。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    config_dir = str((Path(__file__).resolve().parent.parent / "configs").resolve())
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                f"device={device.type}",
                f"model/planner={planner_cfg}",
                f"model/flow={flow_cfg}",
                f"model/jepa={jepa_cfg}",
                f"model/probe={probe_cfg}",
                f"online.num_scenarios={num_scenarios}",
                f"online.ode_steps={ode_steps}",
            ],
        )

    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=True).to(device).eval()
    loaded_ckpts = _load_optional_checkpoints(wm, stage1_ckpt, stage2_ckpt, stage3_ckpt, device)
    hist_t, hist_fut, obstacles = _collect_sample_pair(device)

    want = set(selected_modules) if selected_modules else {
        "jepa", "teacher", "flow", "evidence", "probe", "candidates", "planner", "executor"
    }

    results: List[Dict[str, Any]] = []
    # Always compute upstream tensors required by downstream modules
    rep_jepa, z_t = bench_jepa(wm, hist_t, hist_fut, device, warmup, runs)
    if "jepa" in want:
        results.append(rep_jepa)

    if "teacher" in want:
        rep_teacher, _ = bench_teacher(wm, obstacles, hist_t, device, warmup, runs)
        results.append(rep_teacher)

    need_scenarios = bool(want & {"flow", "probe", "candidates", "planner", "executor"})
    scenarios = None
    if need_scenarios:
        rep_flow, scenarios = bench_stc_flow(wm, z_t, hist_t, num_scenarios, ode_steps, device, warmup, runs)
        if "flow" in want:
            results.append(rep_flow)

    if "evidence" in want:
        results.append(bench_evidence(wm, z_t, hist_t, device, warmup, runs))

    if "probe" in want:
        results.append(bench_probe(wm, scenarios, obstacles, z_t, hist_t, device, warmup, runs))

    need_cands = bool(want & {"candidates", "planner", "executor"})
    cands = None
    if need_cands:
        rep_cands, cands = bench_candidates(wm, hist_t, scenarios, z_t, device, warmup, runs)
        if "candidates" in want:
            results.append(rep_cands)

    need_dec = bool(want & {"planner", "executor"})
    decision = None
    if need_dec:
        rep_plan, decision = bench_planner(wm, cands, scenarios, z_t, hist_t, device, warmup, runs)
        if "planner" in want:
            results.append(rep_plan)

    if "executor" in want:
        results.append(bench_executor(wm, decision, hist_t, scenarios, z_t, device, warmup, runs))

    return {
        "device": str(device),
        "loaded_checkpoints": loaded_ckpts,
        "config": {
            "planner": planner_cfg,
            "flow": flow_cfg,
            "jepa": jepa_cfg,
            "probe": probe_cfg,
            "num_scenarios": num_scenarios,
            "ode_steps": ode_steps,
        },
        "modules": results,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    """Execute `_print_summary`.

    中文说明：
    - 作用：实现 `_print_summary` 功能逻辑。
    - 输入：`report` (Dict[str, Any])。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：序列化或安全恢复模型权重字典（state_dict）与训练元信息。
    """
    print(f"\n=== TopoBelief v2 Per-Module Benchmark (device={report['device']}) ===")
    print(f"Loaded checkpoints: {report['loaded_checkpoints'] or ['(random init)']}")
    header = f"{'Module':<52} | {'Status':<6} | {'Params':>9} | {'Median ms':>12} | Key Metrics"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for m in report["modules"]:
        params = m.get("params", {}).get("total", 0)
        lat = m.get("latency_ms", {})
        if "median_ms" in lat:
            lat_str = f"{lat['median_ms']:.2f}"
        elif lat:
            first_v = next(iter(lat.values()))
            lat_str = f"{first_v:.2f}*"
        else:
            lat_str = "-"
        metrics = m.get("metrics", {})
        kv = ", ".join(f"{k}={v}" for k, v in list(metrics.items())[:4])
        print(f"{m['module']:<52} | {m['status']:<6} | {params:>9,d} | {lat_str:>12} | {kv}")
    print("-" * len(header))


def main() -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    parser = argparse.ArgumentParser(description="Benchmark individual TopoBelief v2 modules.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--planner", default="topo_unique")
    parser.add_argument("--flow", default="stc_flow")
    parser.add_argument("--jepa", default="dense_rgb_jepa")
    parser.add_argument("--probe", default="lipschitz_learned_anchor")
    parser.add_argument("--stage1-ckpt", default=None)
    parser.add_argument("--stage2-ckpt", default=None)
    parser.add_argument("--stage3-ckpt", default=None)
    parser.add_argument("--num-scenarios", type=int, default=6)
    parser.add_argument("--ode-steps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--modules",
        default="all",
        help="Comma-separated subset: jepa,teacher,flow,evidence,probe,candidates,planner,executor (or 'all')",
    )
    parser.add_argument("--output-json", default=None, help="Optional path to save full JSON report.")
    args = parser.parse_args()

    selected = None if args.modules == "all" else [s.strip() for s in args.modules.split(",") if s.strip()]
    report = run_module_benchmarks(
        device_str=args.device,
        planner_cfg=args.planner,
        flow_cfg=args.flow,
        jepa_cfg=args.jepa,
        probe_cfg=args.probe,
        stage1_ckpt=args.stage1_ckpt,
        stage2_ckpt=args.stage2_ckpt,
        stage3_ckpt=args.stage3_ckpt,
        num_scenarios=args.num_scenarios,
        ode_steps=args.ode_steps,
        warmup=args.warmup,
        runs=args.runs,
        selected_modules=selected,
    )
    _print_summary(report)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Full JSON report saved to {args.output_json}")


if __name__ == "__main__":
    main()
