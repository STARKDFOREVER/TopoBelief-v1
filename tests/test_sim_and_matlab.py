"""Unit and integration tests for AirSim, Webots DAT (mock + TCP), and MATLAB .mat exporter.

AirSim、Webots DAT（Mock/TCP）、MATLAB .mat 导出、大容量教师与 DINOv3 LoRA 的集成测试。
"""

from __future__ import annotations

import json
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from scripts.export_matlab_dataset import save_matlab_dataset
from topobelief.core.types import StrategicDecision
from topobelief.envs.airsim_env import (
    AirSimTrackingEnv,
    airsim_pose_to_T_WC,
    enu_to_ned_pos,
    ned_to_enu_pos,
)
from topobelief.envs.webots_dat_env import (
    WebotsDATTrackingEnv,
    compute_dat_tracking_reward,
)


def _dummy_decision(obs_pos: torch.Tensor, horizon: int = 8) -> StrategicDecision:
    """Execute `_dummy_decision`.

    中文说明：
    - 作用：实现 `_dummy_decision` 功能逻辑。
    - 输入：`obs_pos` (torch.Tensor)、`horizon` (int)。
    - 输出：`StrategicDecision` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    step = torch.tensor([0.15, 0.02, 0.0], dtype=torch.float32)
    traj = torch.stack([obs_pos + (k + 1) * step for k in range(horizon)], dim=0)
    return StrategicDecision(
        best_idx=torch.tensor([0], dtype=torch.long),
        scores=torch.zeros(1, 1),
        best_trajectory=traj.unsqueeze(0),
        best_yaw=torch.zeros(1, horizon),
    )


def test_airsim_ned_enu_roundtrip_and_mock_rollout() -> None:
    """Execute `test_airsim_ned_enu_roundtrip_and_mock_rollout`.

    中文说明：
    - 作用：自动化回归测试 `test_airsim_ned_enu_roundtrip_and_mock_rollout`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    p_enu = np.array([3.5, -2.1, 1.8], dtype=np.float32)
    p_ned = enu_to_ned_pos(p_enu)
    assert np.allclose(ned_to_enu_pos(p_ned), p_enu, atol=1e-6)

    T_WC = airsim_pose_to_T_WC(p_ned, (1.0, 0.0, 0.0, 0.0))
    assert T_WC.shape == (4, 4)
    assert np.allclose(T_WC[:3, :3] @ T_WC[:3, :3].T, np.eye(3), atol=1e-5)
    assert np.allclose(T_WC[:3, 3], p_enu, atol=1e-5)

    env = AirSimTrackingEnv(
        mock_mode=True,
        img_height=64,
        img_width=64,
        history_len=4,
        episode_steps=5,
        dt=0.1,
    )
    hist, info = env.reset(seed=7, scenario_type="corner_l_occlusion")
    assert hist.rgb.shape == (1, 4, 3, 64, 64)
    assert hist.depth.shape == (1, 4, 1, 64, 64)
    assert info.gt_los_clearance is not None

    for _ in range(3):
        dec = _dummy_decision(hist.observer_state[0, :3])
        hist, info = env.step(dec)
    assert not info.done
    env.close()


def test_webots_dat_mock_mode_and_reward() -> None:
    """Execute `test_webots_dat_mock_mode_and_reward`.

    中文说明：
    - 作用：自动化回归测试 `test_webots_dat_mock_mode_and_reward`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    r_vis = compute_dat_tracking_reward(
        p_obs=np.array([0.0, 0.0, 2.0]),
        yaw_obs=0.0,
        p_tgt=np.array([3.2, 0.0, 0.85]),
        is_visible=True,
        collided=False,
    )
    r_occ = compute_dat_tracking_reward(
        p_obs=np.array([0.0, 0.0, 2.0]),
        yaw_obs=0.0,
        p_tgt=np.array([3.2, 0.0, 0.85]),
        is_visible=False,
        collided=False,
    )
    assert r_vis > 0.9 and r_occ < 0.0

    env = WebotsDATTrackingEnv(
        mode="mock",
        num_distractors=2,
        img_height=64,
        img_width=64,
        history_len=4,
        episode_steps=5,
        dt=0.08,
    )
    hist, info = env.reset(seed=11, scenario_type="pillar_forest")
    assert env.distractor_positions.shape == (2, 3)
    assert hist.rgb.shape == (1, 4, 3, 64, 64)
    dec = _dummy_decision(hist.observer_state[0, :3])
    hist, info = env.step(dec)
    assert isinstance(env.last_dat_reward, float)
    env.close()


def test_webots_dat_tcp_protocol_roundtrip() -> None:
    """Verify exact TCP binary RGB-D + JSON framing between WebotsDATTrackingEnv and Supervisor.

    中文说明：
    - 作用：自动化回归测试 `test_webots_dat_tcp_protocol_roundtrip`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    H, W = 32, 32
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(1)

    def _mock_supervisor() -> None:
        conn, _ = server.accept()
        try:
            for _ in range(3):
                hdr_len = struct.unpack("!I", conn.recv(4))[0]
                req = json.loads(conn.recv(hdr_len).decode("utf-8"))
                if req["cmd"] == "close":
                    break
                rgb = np.full((H, W, 3), 128, dtype=np.uint8).tobytes()
                depth = np.full((H, W), 4.0, dtype=np.float32).tobytes()
                resp = {
                    "img_height": H,
                    "img_width": W,
                    "obs_pos": [0.0, 0.0, 2.0],
                    "obs_vel": [0.5, 0.0, 0.0],
                    "obs_yaw": 0.0,
                    "tgt_pos": [3.5, 0.0, 0.85],
                    "tgt_vel": [0.4, 0.0, 0.0],
                    "distractors": [[4.0, 1.5, 0.85], [4.0, -1.5, 0.85]],
                    "T_WC": np.eye(4, dtype=np.float32).tolist(),
                    "collided": False,
                    "rgb_bytes": len(rgb),
                    "depth_bytes": len(depth),
                }
                raw_hdr = json.dumps(resp).encode("utf-8")
                conn.sendall(struct.pack("!I", len(raw_hdr)) + raw_hdr + rgb + depth)
        finally:
            conn.close()
            server.close()

    t = threading.Thread(target=_mock_supervisor, daemon=True)
    t.start()

    env = WebotsDATTrackingEnv(
        host="127.0.0.1",
        port=port,
        mode="tcp",
        img_height=H,
        img_width=W,
        history_len=4,
        episode_steps=5,
    )
    hist, info = env.reset(seed=3)
    assert hist.rgb.shape == (1, 4, 3, H, W)
    assert abs(float(hist.depth.mean().item()) - 4.0) < 1e-4
    hist, info = env.step(_dummy_decision(hist.observer_state[0, :3]))
    env.close()
    t.join(timeout=3.0)


def test_matlab_dataset_export_roundtrip(tmp_path: Path) -> None:
    """Execute `test_matlab_dataset_export_roundtrip`.

    中文说明：
    - 作用：自动化回归测试 `test_matlab_dataset_export_roundtrip`，验证对应模块的接口契约与数值正确性。
    - 输入：`tmp_path` (Path)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    summary = {
        "TSR": 0.85,
        "VR": 0.87,
        "ART": 0.92,
        "CR": 0.0,
        "MAE": 0.27,
        "ECE": 0.055,
        "Latency_ms": 14.8,
        "Mean_DAT_Reward": 0.78,
        "per_scenario": {
            "corner_l_occlusion": {"TSR": 1.0, "VR": 0.90, "episodes": 3},
            "pillar_forest": {"TSR": 0.7, "VR": 0.84, "episodes": 3},
        },
    }
    traces = [
        {
            "episode": 0,
            "scenario": "corner_l_occlusion",
            "collided": False,
            "boxes": [[5.5, 0.8, 2.0, 0.8, 1.6, 2.0]],
            "cylinders": [],
            "steps": [
                {
                    "step": k,
                    "time_s": k * 0.08,
                    "obs_pos": [0.2 * k, 0.0, 2.0],
                    "obs_vel": [2.0, 0.0, 0.0],
                    "tgt_pos": [3.5 + 0.2 * k, 0.1 * k, 0.85],
                    "tgt_vel": [2.0, 1.0, 0.0],
                    "is_visible": k != 2,
                    "gt_los": 0.8 if k != 2 else -0.2,
                    "pred_los": 0.75 if k != 2 else -0.15,
                    "pred_conf": 0.82,
                    "best_cand": 0 if k < 2 else 1,
                    "hysteresis_weight": 0.08 if k != 2 else 0.024,
                    "occluded_steps": 0 if k != 2 else 1,
                    "dat_reward": 0.85 if k != 2 else -0.4,
                    "total_ms": 15.0,
                    "encode_ms": 3.5,
                    "flow_ms": 5.0,
                    "plan_ms": 6.5,
                }
                for k in range(4)
            ],
        }
    ]
    mat_path = tmp_path / "test_eval.mat"
    save_matlab_dataset(mat_path, summary, traces, method_name="TopoBelief_v2", env_type="webots_dat")
    assert mat_path.exists()

    loaded = loadmat(str(mat_path), squeeze_me=True)
    assert "summary" in loaded and "episodes" in loaded and "calibration" in loaded
    assert abs(float(loaded["summary"]["TSR"]) - 0.85) < 1e-6
    assert abs(float(loaded["summary"]["ECE"]) - 0.055) < 1e-6


class _MockDINOv3Block(torch.nn.Module):
    """_MockDINOv3Block implementation.

    中文说明：
    - 作用：`_MockDINOv3Block` 核心模块类（继承自 `torch.nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward`。
    """
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.qkv = torch.nn.Linear(dim, dim * 3)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute `forward`.

        中文说明：
        - 作用：执行 `_MockDINOv3Block.forward` 神经网络前向推理。
        - 输入：`x` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：通过前向神经网络层映射输入特征并输出目标张量。
        """
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return x + self.proj(v)


class _MockDINOv3ViT(torch.nn.Module):
    """Minimal ViT mirroring DINOv3 (CLS + 4 register tokens + spatial patches).

    中文说明：
    - 作用：`_MockDINOv3ViT` 核心模块类（继承自 `torch.nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`forward_features`。
    """

    def __init__(self, embed_dim: int = 64, patch_size: int = 16, num_blocks: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_embed = torch.nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_and_reg = torch.nn.Parameter(torch.randn(1, 5, embed_dim) * 0.02)
        self.blocks = torch.nn.ModuleList([_MockDINOv3Block(embed_dim) for _ in range(num_blocks)])
        self.norm = torch.nn.LayerNorm(embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Execute `forward_features`.

        中文说明：
        - 作用：实现 `_MockDINOv3ViT.forward_features` 功能逻辑。
        - 输入：`x` (torch.Tensor)。
        - 输出：`torch.Tensor` 类型结果。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, N, D]
        prefix = self.cls_and_reg.expand(x.shape[0], -1, -1)
        tok = torch.cat([prefix, patches], dim=1)
        for blk in self.blocks:
            tok = blk(tok)
        return self.norm(tok)


def test_scaled_privileged_teacher_and_visual_fusion() -> None:
    """Execute `test_scaled_privileged_teacher_and_visual_fusion`.

    中文说明：
    - 作用：自动化回归测试 `test_scaled_privileged_teacher_and_visual_fusion`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    from topobelief.envs.scenarios import build_scenario
    from topobelief.models.flow.privileged_teacher import PrivilegedSceneTeacher

    sc = build_scenario("corner_l_occlusion", seed=5)
    obs = sc.to_obstacle_primitives(torch.device("cpu"))

    compact = PrivilegedSceneTeacher(num_scene_tokens=32, scene_dim=128)
    large = PrivilegedSceneTeacher(
        num_scene_tokens=32,
        scene_dim=128,
        hidden_dim=256,
        num_heads=8,
        num_layers=4,
        num_cross_layers=2,
        use_fourier_pos=True,
        visual_dim=192,
    )
    n_compact = sum(p.numel() for p in compact.parameters())
    n_large = sum(p.numel() for p in large.parameters())
    assert n_large > n_compact * 6, f"Expected scaled teacher > 6x compact ({n_large} vs {n_compact})"

    vis_toks = torch.randn(1, 16, 192)
    out = large.encode_gt(obs, privileged_visual_tokens=vis_toks)
    assert out.shape == (1, 32, 128)
    out.sum().backward()
    assert large.latent_queries.grad is not None


def test_dinov3_lora_and_last_k_finetuning() -> None:
    """Execute `test_dinov3_lora_and_last_k_finetuning`.

    中文说明：
    - 作用：自动化回归测试 `test_dinov3_lora_and_last_k_finetuning`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；注入或合并低秩适配矩阵（LoRA A/B）并按配置控制主干参数冻结状态。
    """
    from topobelief.models.jepa.lora import LoRALinear
    from topobelief.models.jepa.rgbd_jepa import UpstreamJEPABackboneHub

    mock_dino = _MockDINOv3ViT(embed_dim=64, patch_size=16, num_blocks=4)
    hub = UpstreamJEPABackboneHub(
        backbone="dinov3",
        external_encoder=mock_dino,
        finetune_mode="lora",
        lora_rank=4,
        lora_alpha=8.0,
        embed_dim=128,
        patch_size=16,
    )
    assert hub.lora_replaced_layers == 8  # 4 blocks * (qkv + proj)
    assert hub.lora_trainable_params > 0

    # Verify base weights frozen and LoRA weights trainable
    lora_modules = [m for m in mock_dino.modules() if isinstance(m, LoRALinear)]
    assert len(lora_modules) == 8
    for lm in lora_modules:
        assert not lm.base.weight.requires_grad
        assert lm.lora_A.requires_grad and lm.lora_B.requires_grad

    rgb = torch.randn(1, 2, 3, 64, 64)
    mask = torch.ones(1, 2, 1, 64, 64)
    fmap = hub(rgb, mask)
    assert fmap.shape == (1, 2, 128, 4, 4)
    fmap.sum().backward()
    assert lora_modules[0].lora_B.grad is not None
    assert lora_modules[0].base.weight.grad is None

    # Verify merge_weights numerical equivalence
    lora_modules[0].eval()
    with torch.no_grad():
        lora_modules[0].lora_B.normal_(0.0, 0.05)
        x_test = torch.randn(3, 64)
        y_lora = lora_modules[0](x_test)
        y_merged = lora_modules[0].merge_weights()(x_test)
        assert torch.allclose(y_lora, y_merged, atol=1e-5)

    # Verify last_k unfreezing mode
    mock_dino2 = _MockDINOv3ViT(embed_dim=64, patch_size=16, num_blocks=4)
    hub2 = UpstreamJEPABackboneHub(
        backbone="dinov3",
        external_encoder=mock_dino2,
        finetune_mode="last_k",
        unfreeze_last_k=2,
        embed_dim=128,
    )
    assert not any(p.requires_grad for p in mock_dino2.blocks[0].parameters())
    assert all(p.requires_grad for p in mock_dino2.blocks[3].parameters())
    assert hub2(rgb, mask).shape == (1, 2, 128, 4, 4)


def test_train_sota_baselines_multi_env_builder() -> None:
    """Execute `test_train_sota_baselines_multi_env_builder`.

    中文说明：
    - 作用：自动化回归测试 `test_train_sota_baselines_multi_env_builder`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    import argparse
    from scripts.train_sota_baselines import _build_training_env

    for env_type, extra in [
        ("synthetic", {}),
        ("airsim", {"airsim_mock": True}),
        ("webots_dat", {"webots_mode": "mock"}),
    ]:
        ns = argparse.Namespace(
            env_type=env_type,
            dt=0.1,
            episode_steps=4,
            airsim_host="127.0.0.1",
            airsim_port=41451,
            airsim_mock=extra.get("airsim_mock", False),
            webots_host="127.0.0.1",
            webots_port=5556,
            webots_mode=extra.get("webots_mode", "mock"),
        )
        env = _build_training_env(ns, torch.device("cpu"))
        hist, _ = env.reset(seed=2)
        assert hist.rgb.shape[-2:] == (64, 64)
        if hasattr(env, "close"):
            env.close()


def test_multimodal_teacher_rgbd_only_and_vram_safe_ema() -> None:
    """Execute `test_multimodal_teacher_rgbd_only_and_vram_safe_ema`.

    中文说明：
    - 作用：自动化回归测试 `test_multimodal_teacher_rgbd_only_and_vram_safe_ema`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
    from topobelief.models.flow.privileged_teacher import PrivilegedSceneTeacher
    from topobelief.models.jepa.losses import JEPALoss
    from topobelief.models.jepa.rgbd_jepa import (
        DenseRGBDJEPA,
        RGBDSceneEncoder,
        ViewConditionedLatentPredictor,
    )

    env = SyntheticBifurcationEnv(img_height=64, img_width=64, history_len=4, episode_steps=4)
    hist, _ = env.reset(seed=9)
    obs = env.current_obstacles
    assert obs is not None

    teacher = PrivilegedSceneTeacher(num_scene_tokens=32, scene_dim=128, use_rgbd_points=True, rgbd_grid_size=4)
    # 1) RGB-D only (zero box/cylinder annotations!)
    xi_rgbd_only = teacher.encode_gt(gt_obstacles=None, history=hist)
    assert xi_rgbd_only.shape == (1, 32, 128)
    # 2) Hybrid (closed primitives + RGB-D surface points)
    xi_hybrid = teacher.encode_gt(gt_obstacles=obs, history=hist)
    assert xi_hybrid.shape == (1, 32, 128)
    assert not torch.allclose(xi_rgbd_only, xi_hybrid)

    # 3) VRAM-safe shared frozen backbone in DenseRGBDJEPA
    mock_dino = _MockDINOv3ViT(embed_dim=64, patch_size=16, num_blocks=2)
    enc = RGBDSceneEncoder(
        embed_dim=128,
        patch_size=16,
        backbone="dinov3",
        finetune_mode="freeze",
        external_encoder=mock_dino,
    )
    jepa = DenseRGBDJEPA(
        encoder=enc,
        predictor=ViewConditionedLatentPredictor(embed_dim=128),
        loss_fn=JEPALoss(),
    )
    assert jepa.encoder.backbone_hub.encoder_ext is jepa.target_encoder.backbone_hub.encoder_ext
    jepa.update_ema()

    # 4) Predictor safe fallback if upstream_predictor raises
    class _BrokenUpstream(torch.nn.Module):
        embed_dim = 64

        def forward(self, *args, **kwargs):
            raise RuntimeError("simulated signature mismatch")

    pred = ViewConditionedLatentPredictor(embed_dim=128, upstream_predictor=_BrokenUpstream())
    z_ctx = enc.encode(hist)
    z_out = pred.predict(z_ctx, torch.eye(4).unsqueeze(0), torch.tensor([1.0]))
    assert z_out.shape == z_ctx.tokens.shape
