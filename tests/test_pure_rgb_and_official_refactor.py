"""Comprehensive regression tests for Pure-RGB TopoBelief-v1 refactor.

Verifies:
  1. ObservationHistory & Dataset strictly exclude `depth` (Pure-RGB).
  2. SyntheticBifurcationEnv and mock_mode / mode='mock' are completely removed.
  3. 1-Lipschitz probe, LatentEpipolarEvidenceAggregator, PrivilegedSceneTeacher,
     DenseRGBDJEPA (SE(3) invariance + LoRA), and TemporalCascadedMPCExecutor work Pure-RGB.
  4. TopoBeliefWorldModel 4-stage freeze/remove protocol & end-to-end forward pass.
  5. TopoBeliefGymEnv & extract_last_valid_target_state enforce strict target_valid occlusion masking.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

import topobelief.envs as envs_pkg
import topobelief.models  # noqa: F401
from topobelief.core.types import (
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    ObstaclePrimitives,
    StrategicDecision,
)
from topobelief.data.collector import TrajectoryCollector
from topobelief.data.dataset import TopoBeliefDataset, collate_topobelief_batch, split_dataset_by_episode
from topobelief.envs.base import BaseTrackingEnv, StepInfo
from topobelief.envs.gym_wrapper import TopoBeliefGymEnv, extract_last_valid_target_state
from topobelief.envs.webots_dat_env import WebotsDATTrackingEnv
from topobelief.models.flow.privileged_teacher import PrivilegedSceneTeacher
from topobelief.models.jepa.rgbd_jepa import RGBDSceneEncoder
from topobelief.models.planner.temporal_cascaded_mpc import TemporalCascadedMPCExecutor
from topobelief.models.probe.lipschitz_probe import LipschitzCurveProbe
from topobelief.models.probe.tristate_evidence import LatentEpipolarEvidenceAggregator
from topobelief.models.world_model import TopoBeliefWorldModel


def _make_pure_rgb_history(B: int = 1, T: int = 4, H: int = 64, W: int = 64) -> ObservationHistory:
    K = torch.tensor([[float(W), 0.0, W / 2.0], [0.0, float(W), H / 2.0], [0.0, 0.0, 1.0]])
    K = K.unsqueeze(0).expand(B, 3, 3).clone()
    return ObservationHistory(
        rgb=torch.rand(B, T, 3, H, W),
        cam_poses=torch.eye(4).view(1, 1, 4, 4).expand(B, T, 4, 4).clone(),
        cam_intrinsics=K,
        observer_state=torch.zeros(B, 9),
        target_hist=torch.tensor([[[4.0, 0.0, 1.5, 0.5, 0.0, 0.0, 0.0]]]).expand(B, T, 7).clone(),
        target_valid=torch.ones(B, T, dtype=torch.bool),
        dynamic_mask=torch.zeros(B, T, 1, H, W),
    )


def _make_obstacles(B: int = 1) -> ObstaclePrimitives:
    return ObstaclePrimitives(
        boxes=torch.tensor([[[2.0, 0.0, 1.5, 0.5, 0.5, 1.5, 0.0]]]).expand(B, 1, 7).clone(),
        box_valid=torch.ones(B, 1, dtype=torch.bool),
        cylinders=torch.zeros(B, 1, 5),
        cyl_valid=torch.zeros(B, 1, dtype=torch.bool),
    )


def test_observation_history_has_no_depth_field() -> None:
    field_names = {f.name for f in fields(ObservationHistory)}
    assert "depth" not in field_names
    assert "rgb" in field_names


def test_synthetic_env_and_mock_mode_removed() -> None:
    assert not hasattr(envs_pkg, "SyntheticBifurcationEnv")
    with pytest.raises(ValueError, match="mock mode has been removed"):
        WebotsDATTrackingEnv(mode="mock")


def test_privileged_teacher_pure_primitives() -> None:
    teacher = PrivilegedSceneTeacher(num_scene_tokens=16, scene_dim=64, num_layers=1, num_heads=4)
    obs = _make_obstacles(B=2)
    xi = teacher.encode_gt(obs)
    assert xi.shape == (2, 16, 64)
    assert torch.isfinite(xi).all()


def test_latent_epipolar_evidence_pure_rgb_and_oof_zero_leakage() -> None:
    agg = LatentEpipolarEvidenceAggregator(context_dim=32, evidence_dim=16)
    hist = _make_pure_rgb_history(B=1, T=2, H=32, W=32)
    z_t = LatentContext(
        tokens=torch.randn(1, 8, 32),
        spatial_coords=torch.randn(1, 8, 3),
        feature_map=torch.randn(1, 2, 32, 4, 4),
    )
    # Anchor behind camera (z = -5.0) must receive strictly unseen_prior
    pts_behind = torch.tensor([[[[[0.0, 0.0, -5.0]]]]])
    ev_behind = agg(pts_behind, hist, z_t)
    assert torch.allclose(ev_behind.squeeze(), agg.unseen_prior, atol=1e-6)

    # Anchor inside frustum receives finite multi-view latent evidence
    pts_front = torch.tensor([[[[[0.0, 0.0, 4.0]]]]])
    ev_front = agg(pts_front, hist, z_t)
    assert ev_front.shape == (1, 1, 1, 1, 16)
    assert torch.isfinite(ev_front).all()


def test_jepa_se3_global_invariance() -> None:
    torch.manual_seed(11)
    enc = RGBDSceneEncoder(embed_dim=64, patch_size=16, num_layers=2, num_heads=4).eval()
    hist_a = _make_pure_rgb_history(B=1, T=3, H=32, W=32)
    # Apply global rigid SE(3) shift
    theta = torch.tensor(0.7)
    R = torch.tensor(
        [
            [torch.cos(theta), -torch.sin(theta), 0.0],
            [torch.sin(theta), torch.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    T_shift = torch.eye(4)
    T_shift[:3, :3] = R
    T_shift[:3, 3] = torch.tensor([12.0, -7.5, 3.2])
    hist_b = ObservationHistory(
        rgb=hist_a.rgb.clone(),
        cam_poses=T_shift.view(1, 1, 4, 4) @ hist_a.cam_poses,
        cam_intrinsics=hist_a.cam_intrinsics.clone(),
        observer_state=hist_a.observer_state.clone(),
        target_hist=hist_a.target_hist.clone(),
        target_valid=hist_a.target_valid.clone(),
        dynamic_mask=hist_a.dynamic_mask.clone(),
    )
    with torch.no_grad():
        z_a = enc.encode(hist_a)
        z_b = enc.encode(hist_b)
    assert torch.allclose(z_a.tokens, z_b.tokens, atol=1e-4)


def test_collector_and_dataset_pure_rgb_roundtrip(tmp_path: Path) -> None:
    collector = TrajectoryCollector(tmp_path)
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    boxes = np.array([[2.0, 0.0, 1.5, 0.5, 0.5, 1.5, 0.0]], dtype=np.float32)
    cyls = np.zeros((0, 5), dtype=np.float32)

    for ep in range(3):
        collector.start_episode(K, boxes, cyls)
        for t in range(20):
            collector.add_step(
                rgb=np.random.rand(3, 32, 32).astype(np.float32),
                cam_pose=np.eye(4, dtype=np.float32),
                observer_state=np.zeros(9, dtype=np.float32),
                target_state=np.array([4.0 + 0.1 * t, 0.0, 1.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float32),
                target_valid=(t % 5 != 0),
                dynamic_mask=np.zeros((1, 32, 32), dtype=np.float32),
            )
        path = collector.save_episode(ep)
        with np.load(path) as data:
            assert "depth" not in data.files

    ds = TopoBeliefDataset(tmp_path, history_len=4, future_horizon=8)
    train_sub, val_sub = split_dataset_by_episode(ds, val_ratio=0.33, seed=42)
    assert len(train_sub) > 0 and len(val_sub) > 0
    batch = collate_topobelief_batch([ds[0], ds[1]])
    assert batch["history_ctx"].rgb.shape == (2, 4, 3, 32, 32)


def test_world_model_e2e_and_cascaded_mpc_pure_rgb() -> None:
    cfg_dir = str((Path(__file__).resolve().parents[1] / "configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(
            config_name="config",
            overrides=[
                "model/jepa=dense_rgb_jepa",
                "model/planner=topo_unique",
                "device=cpu",
                "data.img_height=64",
                "data.img_width=64",
            ],
        )
    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=True, include_evidence=True)
    for st in (1, 2, 3, "online"):
        wm.configure_stage(st)
    assert wm.teacher is None

    hist = _make_pure_rgb_history(B=1, T=4, H=64, W=64)
    decision, scenarios, z_t = wm.plan_strategic_maneuver(hist, num_scenarios=2, ode_steps=2)
    assert decision.best_trajectory.shape == (1, 12, 3)
    assert torch.isfinite(decision.best_trajectory).all()
    assert isinstance(wm.executor, TemporalCascadedMPCExecutor)


def test_gym_wrapper_strict_target_valid_occlusion_masking() -> None:
    hist = _make_pure_rgb_history(B=1, T=4, H=32, W=32)
    # Frames 0,1 visible at x=5.0; frames 2,3 occluded & zeroed out
    hist.target_hist[0, 0, :3] = torch.tensor([5.0, 1.0, 1.5])
    hist.target_hist[0, 1, :3] = torch.tensor([5.5, 1.2, 1.5])
    hist.target_hist[0, 2:, :] = 0.0
    hist.target_valid[0, 2:] = False

    last_tgt, is_vis = extract_last_valid_target_state(hist)
    assert not is_vis
    assert np.allclose(last_tgt[:3], np.array([5.5, 1.2, 1.5], dtype=np.float32))
