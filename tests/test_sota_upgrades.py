"""Regression & unit tests for SOTA upgrades: JEPA-native epipolar evidence, shared-base LoRA EMA,
Shortcut STC-Flow, boundary-focused tangency query sampler, and joint conformal calibration.

SOTA 升级回归测试：JEPA 原生多视角极线证据融合、共享底座 LoRA EMA 与合并、Shortcut 流蒸馏、
临界相切困难采样与 Stage 3 联合共形安全标定。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from topobelief.core.types import (
    CurveQuery,
    LatentContext,
    ObservationHistory,
    ObstaclePrimitives,
)
from topobelief.data.query_sampler import TopoQuerySampler
from topobelief.engine.trainer_stage3 import Stage3ProbeCalibrationTrainer
from topobelief.models.flow.coupled_transformer import CoupledFlowTransformer
from topobelief.models.flow.ot_cfm_wrapper import OTCFMCoupledFlow
from topobelief.models.jepa.lora import LoRALinear
from topobelief.models.jepa.losses import JEPALoss
from topobelief.models.jepa.rgbd_jepa import (
    DenseRGBDJEPA,
    RGBDSceneEncoder,
    ViewConditionedLatentPredictor,
)
from topobelief.models.probe.anchor_selector import LearnedAnchorSelector
from topobelief.models.probe.lipschitz_probe import LipschitzCurveProbe
from topobelief.models.probe.topo_losses import TopoLoss
from topobelief.models.probe.tristate_evidence import (
    LatentEpipolarEvidenceAggregator,
    TriStateEvidenceAggregator,
)


def _make_history(B: int = 1, T: int = 3, H: int = 32, W: int = 32, depth_val: float = 4.0) -> ObservationHistory:
    K = torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]).unsqueeze(0).expand(B, 3, 3).clone()
    poses = torch.eye(4).view(1, 1, 4, 4).expand(B, T, 4, 4).clone()
    # Slight lateral baseline across frames for multi-view parallax
    for t in range(T):
        poses[:, t, 0, 3] = 0.25 * t
    return ObservationHistory(
        rgb=torch.rand(B, T, 3, H, W),
        depth=torch.full((B, T, 1, H, W), depth_val),
        cam_poses=poses,
        cam_intrinsics=K,
        observer_state=torch.zeros(B, 9),
        target_hist=torch.zeros(B, T, 7),
        target_valid=torch.ones(B, T, dtype=torch.bool),
        dynamic_mask=torch.zeros(B, T, 1, H, W),
    )


def test_jepa_ray_evidence_epipolar_consistency_and_zero_leak() -> None:
    """Verify JEPA-native epipolar aggregator distinguishes multi-view agreement vs disagreement with zero out-of-FOV leak."""
    torch.manual_seed(0)
    assert TriStateEvidenceAggregator is LatentEpipolarEvidenceAggregator
    agg = LatentEpipolarEvidenceAggregator(context_dim=16, evidence_dim=32, use_depth=False).eval()

    hist = _make_history(B=1, T=3)
    # Point 0: behind camera (out of FOV); Point 1: in front of camera in all 3 frames
    pts = torch.tensor([[[[[0.0, 0.0, -5.0], [0.2, 0.0, 4.0]]]]])

    # Consistent multi-view JEPA features (identical across all 3 frames -> surface cue)
    base_fmap = torch.randn(1, 1, 16, 8, 8)
    z_consistent = LatentContext(
        tokens=torch.randn(1, 3 * 64, 16),
        spatial_coords=torch.randn(1, 3 * 64, 3),
        feature_map=base_fmap.expand(1, 3, 16, 8, 8).clone(),
    )
    # Inconsistent multi-view JEPA features (opposing signs across frames -> parallax disagreement cue)
    fmap_inconsistent = torch.cat([base_fmap, -base_fmap, 2.0 * base_fmap], dim=1)
    z_inconsistent = LatentContext(
        tokens=z_consistent.tokens,
        spatial_coords=z_consistent.spatial_coords,
        feature_map=fmap_inconsistent,
    )

    with torch.no_grad():
        ev_cons = agg(pts, hist, z_consistent)
        ev_incons = agg(pts, hist, z_inconsistent)
        ev_none = agg(pts, hist, None)

    assert ev_cons.shape == (1, 1, 1, 2, 32)
    assert torch.isfinite(ev_cons).all() and torch.isfinite(ev_incons).all()
    # Out-of-FOV point 0 must have strictly zero difference regardless of JEPA feature_map
    assert (ev_cons[..., 0, :] - ev_none[..., 0, :]).abs().max().item() == 0.0
    assert (ev_incons[..., 0, :] - ev_none[..., 0, :]).abs().max().item() == 0.0
    # In-FOV point 1 must reflect multi-view epipolar feature consistency vs disagreement
    assert (ev_cons[..., 1, :] - ev_incons[..., 1, :]).abs().max().item() > 1e-3


class _MockViTEncoder(nn.Module):
    """Minimal mock DINOv2-style ViT for offline LoRA / EMA / merge unit testing."""

    def __init__(self, embed_dim: int = 32, patch_size: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList([nn.Module()])
        self.blocks[0].q_proj = nn.Linear(embed_dim, embed_dim)
        self.blocks[0].v_proj = nn.Linear(embed_dim, embed_dim)

    def forward_features(self, x: torch.Tensor) -> dict:
        h = self.patch(x).flatten(2).transpose(1, 2)  # [N, P, D]
        h = self.blocks[0].q_proj(h) + self.blocks[0].v_proj(h)
        return {"x_norm_patchtokens": h}


def test_lora_shared_base_ema_and_merge_weights() -> None:
    """Verify DenseRGBDJEPA shares frozen ViT base weights in LoRA EMA and merge_lora() is numerically exact."""
    torch.manual_seed(1)
    ext = _MockViTEncoder(embed_dim=32, patch_size=16)
    enc = RGBDSceneEncoder(
        embed_dim=32,
        patch_size=16,
        num_layers=1,
        num_heads=4,
        backbone="dino_wm",
        finetune_mode="lora",
        lora_rank=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        external_encoder=ext,
    )
    assert enc.backbone_hub.is_upstream_loaded is True
    assert enc.backbone_hub.lora_replaced_layers == 2

    pred = ViewConditionedLatentPredictor(embed_dim=32, num_layers=1, num_heads=4)
    jepa = DenseRGBDJEPA(encoder=enc, predictor=pred, loss_fn=JEPALoss(), ema_decay=0.9)

    on_q = jepa.encoder.backbone_hub.encoder_ext.blocks[0].q_proj
    tgt_q = jepa.target_encoder.backbone_hub.encoder_ext.blocks[0].q_proj
    assert isinstance(on_q, LoRALinear) and isinstance(tgt_q, LoRALinear)
    # Frozen base weight tensor MUST be shared in memory (identical data_ptr)
    assert on_q.base.weight.data_ptr() == tgt_q.base.weight.data_ptr()
    # LoRA adapters MUST be distinct tensors so EMA updates independently
    assert on_q.lora_B.data_ptr() != tgt_q.lora_B.data_ptr()

    with torch.no_grad():
        on_q.lora_B.fill_(0.5)
    jepa.update_ema()
    assert torch.allclose(tgt_q.lora_B, torch.full_like(tgt_q.lora_B, 0.05), atol=1e-6)

    # Verify merge_lora() preserves exact forward output with zero LoRALinear left
    hist = _make_history(B=1, T=2, H=32, W=32)
    jepa.encoder.eval()
    with torch.no_grad():
        z_before = jepa.encoder.encode(hist)
    merged = jepa.encoder.merge_lora()
    assert merged == 2
    assert not any(isinstance(m, LoRALinear) for m in jepa.encoder.modules())
    with torch.no_grad():
        z_after = jepa.encoder.encode(hist)
    assert torch.allclose(z_before.tokens, z_after.tokens, atol=1e-5)


def test_stc_shortcut_flow_loss_and_fast_sampling() -> None:
    """Verify Shortcut self-consistency & kinematic losses backprop cleanly and 1-2 step shortcut sampling works."""
    torch.manual_seed(2)
    B, N_g, d_s, H = 2, 8, 32, 6
    vf = CoupledFlowTransformer(
        scene_dim=d_s, traj_dim=6, context_dim=32, hidden_dim=64, num_layers=2, num_heads=4, horizon=H
    )
    flow = OTCFMCoupledFlow(
        velocity_field=vf,
        num_scene_tokens=N_g,
        scene_dim=d_s,
        horizon=H,
        traj_dim=6,
        solver="shortcut",
        shortcut_weight=0.25,
        kinematic_weight=0.1,
    )
    z_t = LatentContext(tokens=torch.randn(B, 8, 32), spatial_coords=torch.randn(B, 8, 3))
    gt_scene = torch.randn(B, N_g, d_s)
    gt_traj = torch.randn(B, H, 6)
    target_hist = torch.randn(B, 3, 7)
    target_valid = torch.ones(B, 3, dtype=torch.bool)

    loss, metrics = flow.compute_loss(gt_scene, gt_traj, z_t, target_hist, target_valid)
    assert torch.isfinite(loss)
    assert "flow/shortcut_sc" in metrics and "flow/kinematic" in metrics
    loss.backward()
    assert vf.step_embed.mlp[0].weight.grad is not None
    assert vf.spatial_log_scale.grad is not None

    flow.eval()
    sc_1step = flow.sample(z_t, num_scenarios=4, ode_steps=1, target_hist=target_hist, target_valid=target_valid)
    sc_2step = flow.sample(z_t, num_scenarios=4, ode_steps=2, target_hist=target_hist, target_valid=target_valid)
    assert sc_1step.scene_codes.shape == (B, 4, N_g, d_s)
    assert sc_2step.target_trajs.shape == (B, 4, H, 6)
    assert torch.isfinite(sc_1step.scene_codes).all() and torch.isfinite(sc_2step.target_trajs).all()


def test_boundary_tangency_query_sampler_and_uniform_anchor_init() -> None:
    """Verify boundary-focused tangency mining & LearnedAnchorSelector uniform-spacing zero-init."""
    torch.manual_seed(3)
    B = 2
    obs_pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]])
    tgt_pos = torch.tensor([[6.0, 0.0, 1.5], [6.0, 0.0, 1.5]])
    # Box obstacle directly near midpoint [3, 0.6, 1.5]
    boxes = torch.tensor([[[3.0, 0.6, 1.5, 0.5, 0.5, 1.0, 0.0]]]).expand(B, 1, 7).clone()
    obstacles = ObstaclePrimitives(
        boxes=boxes,
        box_valid=torch.ones(B, 1, dtype=torch.bool),
        cylinders=torch.zeros(B, 0, 5),
        cyl_valid=torch.zeros(B, 0, dtype=torch.bool),
    )

    sampler = TopoQuerySampler(num_los_queries=12, oversample_factor=3, tangency_band=0.6)
    res = sampler.sample_los_and_tangency(obs_pos, tgt_pos, obstacles)
    assert res["ctrl_points"].shape == (B, 12, 2, 3)
    assert torch.isfinite(res["gt_min_clearance"]).all()
    # Ray 0 must remain exact observer -> target LOS
    assert torch.allclose(res["ctrl_points"][:, 0, 0], obs_pos)
    assert torch.allclose(res["ctrl_points"][:, 0, 1], tgt_pos)

    # LearnedAnchorSelector at step 0 must yield exact uniform anchor spacing (minimal cover_radius)
    selector = LearnedAnchorSelector(num_anchors=6, scene_dim=32, context_dim=32, hidden_dim=32).eval()
    scene_codes = torch.randn(B, 2, 8, 32)
    anchor_s, _ = selector.select(None, scene_codes, CurveQuery(res["ctrl_points"], "los"))
    expected = torch.linspace(0.0, 1.0, 6).view(1, 1, 1, 6).expand_as(anchor_s)
    assert torch.allclose(anchor_s, expected, atol=1e-5)


def test_stage3_joint_cover_conformal_calibration(tmp_path) -> None:
    """Verify Stage 3 joint (T_temp, rho_det, alpha_cover) + split-conformal safety slack calibration."""
    torch.manual_seed(4)
    enc = RGBDSceneEncoder(embed_dim=32, patch_size=16, num_layers=1, num_heads=4)
    jepa = DenseRGBDJEPA(
        encoder=enc,
        predictor=ViewConditionedLatentPredictor(embed_dim=32, num_layers=1, num_heads=4),
        loss_fn=JEPALoss(),
    )
    vf = CoupledFlowTransformer(
        scene_dim=32, traj_dim=6, context_dim=32, hidden_dim=32, num_layers=1, num_heads=4, horizon=4
    )
    flow = OTCFMCoupledFlow(
        velocity_field=vf, num_scene_tokens=4, scene_dim=32, horizon=4, traj_dim=6, solver="shortcut"
    )
    probe = LipschitzCurveProbe(
        anchor_selector=LearnedAnchorSelector(num_anchors=5, scene_dim=32, context_dim=32, hidden_dim=32),
        evidence_aggregator=LatentEpipolarEvidenceAggregator(context_dim=32, evidence_dim=16, use_depth=False),
        scene_dim=32,
        evidence_dim=16,
        hidden_dim=32,
    )
    trainer = Stage3ProbeCalibrationTrainer(
        jepa=jepa,
        flow=flow,
        probe=probe,
        loss_fn=TopoLoss(),
        query_sampler=TopoQuerySampler(num_los_queries=6, num_sdf_samples=16),
        num_scenarios=2,
        ode_steps=2,
        device="cpu",
        log_dir=tmp_path,
    )

    dummy_batch = {
        "history_ctx": _make_history(B=2, T=2, H=32, W=32),
        "obstacles": ObstaclePrimitives(
            boxes=torch.tensor([[[2.0, 0.0, 1.5, 0.5, 0.5, 1.0, 0.0]]]).expand(2, 1, 7).clone(),
            box_valid=torch.ones(2, 1, dtype=torch.bool),
            cylinders=torch.zeros(2, 0, 5),
            cyl_valid=torch.zeros(2, 0, dtype=torch.bool),
        ),
        "gt_target_trajs": torch.randn(2, 4, 6),
    }
    cal = trainer.calibrate_on_validation([dummy_batch], steps=10)
    for k in ("T_temp", "rho_det", "alpha_cover", "conformal_q90", "ece", "brier"):
        assert k in cal and torch.isfinite(torch.tensor(cal[k]))
    assert cal["conformal_q90"] >= 0.0
    assert 0.0 <= cal["alpha_cover"] <= 1.0
    payload = trainer.build_checkpoint_payload()
    assert "calibration" in payload and "conformal_q90" in payload["calibration"]


def test_modelscope_resolver_and_hf_vjepa2_forward(tmp_path, monkeypatch):
    """Verify ModelScope snapshot resolution and HF/ModelScope V-JEPA 2 pixel_values_videos forward."""
    import sys
    import types
    import torch
    import torch.nn as nn
    from topobelief.models.jepa.rgbd_jepa import UpstreamJEPABackboneHub

    fake_dir = tmp_path / "ms_dinov3"
    fake_dir.mkdir()
    captured = {}

    fake_ms = types.ModuleType("modelscope")
    def _fake_download(repo_id, cache_dir=None):
        captured["repo_id"] = repo_id
        captured["cache_dir"] = cache_dir
        return str(fake_dir)
    fake_ms.snapshot_download = _fake_download
    monkeypatch.setitem(sys.modules, "modelscope", fake_ms)
    monkeypatch.delitem(sys.modules, "modelscope.hub.snapshot_download", raising=False)
    monkeypatch.delitem(sys.modules, "modelscope.hub", raising=False)

    resolved = UpstreamJEPABackboneHub._resolve_modelscope_dir(
        "dinov3", "dinov3_vits16", modelscope_model_id=None, cache_dir=str(tmp_path)
    )
    assert resolved == str(fake_dir)
    assert captured["repo_id"] == "facebook/dinov3-vits16-pretrain-lvd1689m"
    assert captured["cache_dir"] == str(tmp_path)

    # Verify HF/ModelScope-style V-JEPA 2 encoder (with `.config` & `pixel_values_videos`)
    class _FakeHFVJEPA2(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=32, patch_size=16)
            self.tubelet_size = 2
            self.proj = nn.Linear(3, 32)

        def forward(self, pixel_values_videos):
            # Expect [B, T, C, H, W]
            B, T, C, H, W = pixel_values_videos.shape
            T_eff = T // 2
            Hp, Wp = H // 16, W // 16
            toks = torch.zeros(B, T_eff * Hp * Wp, 32, device=pixel_values_videos.device)
            return types.SimpleNamespace(last_hidden_state=toks)

    hub = UpstreamJEPABackboneHub(
        backbone="vjepa2",
        external_encoder=_FakeHFVJEPA2(),
        finetune_mode="freeze",
        embed_dim=64,
        patch_size=16,
    )
    rgb = torch.rand(1, 4, 3, 64, 64)
    mask = torch.ones(1, 4, 1, 64, 64)
    fmap = hub(rgb, mask)
    assert fmap.shape == (1, 4, 64, 4, 4)
    assert torch.isfinite(fmap).all()


def test_dual_rate_event_triggered_receding_horizon_pipeline():
    """Verify dual-rate replanning skips slow loop on nominal steps and overrides on events."""
    import torch
    from hydra import compose, initialize_config_dir
    import os
    from topobelief.core.types import ObservationHistory
    from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
    from topobelief.models.world_model import TopoBeliefWorldModel

    config_dir = os.path.abspath("configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                "model/flow=stc_shortcut_flow",
                "data.img_height=64",
                "data.img_width=64",
                "device=cpu",
            ],
        )
    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=False, include_evidence=True)
    pipe = TopoBeliefOnlinePipeline(
        world_model=wm,
        num_scenarios=2,
        ode_steps=2,
        device="cpu",
        replan_stride=4,
        replan_pos_err_thresh=10.0,
        replan_on_visibility_change=True,
    )

    def _make_hist(vis: float = 1.0, target_xyz=(3.0, 0.0, 1.0)) -> ObservationHistory:
        B, T, H, W = 1, 4, 64, 64
        cam_poses = torch.eye(4).view(1, 1, 4, 4).repeat(B, T, 1, 1)
        K = torch.tensor([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]).view(1, 3, 3)
        t_pos = torch.zeros(B, T, 7, dtype=torch.float32)
        t_pos[..., :3] = torch.tensor(target_xyz, dtype=torch.float32)
        return ObservationHistory(
            rgb=torch.rand(B, T, 3, H, W),
            depth=torch.full((B, T, 1, H, W), 5.0),
            cam_poses=cam_poses,
            cam_intrinsics=K,
            observer_state=torch.zeros(B, 9),
            target_hist=t_pos,
            target_valid=torch.full((B, T), vis > 0.5, dtype=torch.bool),
            dynamic_mask=torch.zeros(B, T, 1, H, W),
        )

    # Step 0: init -> must replan
    _, t0 = pipe.step(_make_hist(vis=1.0))
    assert t0["replanned"] == 1.0
    # Steps 1, 2, 3: nominal -> fast receding-horizon execution (no slow-loop replan)
    for _ in range(3):
        _, ti = pipe.step(_make_hist(vis=1.0))
        assert ti["replanned"] == 0.0
        assert ti["plan_ms"] == 0.0
        assert ti["flow_ms"] == 0.0
    # Step 4: periodic stride boundary -> must replan
    _, t4 = pipe.step(_make_hist(vis=1.0))
    assert t4["replanned"] == 1.0
    # Step 5: sudden occlusion transition (1.0 -> 0.0) -> immediate event-triggered replan
    _, t5 = pipe.step(_make_hist(vis=0.0))
    assert t5["replanned"] == 1.0


def test_episode_split_and_synthetic_occlusion_zero_leakage():
    """Verify episode-level train/val split has zero episode overlap and occluded frames leak zero target info."""
    import torch
    from types import SimpleNamespace
    from topobelief.data.dataset import split_dataset_by_episode
    from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv

    fake_ds = SimpleNamespace(
        episodes=[{} for _ in range(10)],
        index=[(ep, t) for ep in range(10) for t in range(8)],
    )
    train_sub, val_sub = split_dataset_by_episode(fake_ds, val_ratio=0.2, seed=42)
    train_eps = {fake_ds.index[i][0] for i in train_sub.indices}
    val_eps = {fake_ds.index[i][0] for i in val_sub.indices}
    assert len(train_eps) == 8 and len(val_eps) == 2
    assert train_eps.isdisjoint(val_eps)

    env = SyntheticBifurcationEnv(img_height=32, img_width=32, use_privileged_safety_filter=False)
    env.reset(seed=10042, scenario_type="t_junction_bifurcation")
    env._p_obs = torch.tensor([[-4.0, 0.0, 1.5]])
    env._p_tgt = torch.tensor([[8.0, 0.5, 1.5]])
    hist_a, info_a = env._observe()
    if not info_a.is_visible:
        assert torch.allclose(hist_a.target_hist[:, -1, :], torch.zeros(1, 7))
        pose_a = hist_a.cam_poses[:, -1].clone()
        env._p_tgt = torch.tensor([[8.0, -0.5, 1.5]])
        hist_b, info_b = env._observe()
        assert not info_b.is_visible
        assert torch.allclose(hist_b.target_hist[:, -1, :], torch.zeros(1, 7))
        assert torch.allclose(pose_a, hist_b.cam_poses[:, -1], atol=1e-6)
