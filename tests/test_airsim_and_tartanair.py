"""Unit and integration tests for sim/airsim/ configs, pre-flight check, and TartanAir converter.

针对 sim/airsim/ 配套配置、连通性自检脚本以及 scripts/convert_tartanair.py 数据集转换器的单元测试。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.convert_tartanair import convert_tartanair_dataset
from topobelief.data.dataset import TopoBeliefDataset, collate_topobelief_batch
from topobelief.envs.airsim_env import AirSimTrackingEnv


def test_airsim_settings_and_obstacle_map_example() -> None:
    """Verify sim/airsim/settings.json and obstacle_map_example.json load cleanly into AirSimTrackingEnv.

    中文：验证 sim/airsim/settings.json 与示例障碍物地图 JSON 能被 AirSimTrackingEnv 正确加载。
    """
    settings = json.loads(Path("sim/airsim/settings.json").read_text(encoding="utf-8"))
    assert settings["SimMode"] == "Multirotor"
    assert settings["ApiServerPort"] == 41451
    assert "Drone1" in settings["Vehicles"]
    assert "front_center" in settings["Vehicles"]["Drone1"]["Cameras"]

    obs_map_path = Path("sim/airsim/obstacle_map_example.json")
    assert obs_map_path.exists()
    env = AirSimTrackingEnv(
        obstacle_map_path=str(obs_map_path),
        img_height=64,
        img_width=64,
        episode_steps=10,
        mock_mode=True,
    )
    obs, info = env.reset(seed=0)
    assert obs.rgb.shape == (1, 4, 3, 64, 64)
    assert env._obstacles.boxes.shape == (1, 3, 7)
    assert env._obstacles.cylinders.shape == (1, 2, 5)
    assert torch.isfinite(obs.rgb).all()


def test_airsim_preflight_check_mock_cli() -> None:
    """Verify sim/airsim/check_airsim_connection.py --mock exits cleanly without PYTHONPATH.

    中文：验证 sim/airsim/check_airsim_connection.py --mock 可在离线模式下零报错通过。
    """
    res = subprocess.run(
        [sys.executable, "sim/airsim/check_airsim_connection.py", "--mock", "--steps", "3"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"check_airsim_connection failed:\n{res.stdout}\n{res.stderr}"
    assert "[AirSim Check] PASS" in res.stdout


def test_convert_tartanair_to_offline_dataset(tmp_path: Path) -> None:
    """End-to-end test: synthetic TartanAir folder -> convert_tartanair -> TopoBeliefDataset.

    中文：端到端测试 TartanAir 轨迹转换脚本输出 .npz 后可直接被 TopoBeliefDataset 加载并产出有限张量。
    """
    traj = tmp_path / "abandonedfactory" / "Easy" / "P000"
    img_dir = traj / "image_left"
    depth_dir = traj / "depth_left"
    img_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

    n_frames = 24
    poses = []
    rng = np.random.default_rng(42)
    for i in range(n_frames):
        rgb = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(img_dir / f"{i:06d}_left.png")
        depth = np.full((64, 64), 4.0 + 0.1 * i, dtype=np.float32)
        np.save(depth_dir / f"{i:06d}_left_depth.npy", depth)
        # tx, ty, tz, qx, qy, qz, qw in NED
        poses.append([0.2 * i, 0.05 * i, -2.0, 0.0, 0.0, 0.0, 1.0])
    np.savetxt(traj / "pose_left.txt", np.asarray(poses, dtype=np.float64))

    out_dir = tmp_path / "converted_npz"
    saved = convert_tartanair_dataset(
        tartanair_dir=tmp_path,
        output_dir=out_dir,
        img_height=64,
        img_width=64,
        episode_steps=20,
        stride=4,
    )
    assert len(saved) == 2

    ds = TopoBeliefDataset(out_dir, history_len=4, future_horizon=12)
    assert len(ds) > 0
    batch = collate_topobelief_batch([ds[0], ds[min(1, len(ds) - 1)]])
    assert batch["history_ctx"].rgb.shape == (2, 4, 3, 64, 64)
    assert batch["history_ctx"].cam_poses.shape == (2, 4, 4, 4)
    assert batch["gt_target_trajs"].shape == (2, 12, 6)
    assert torch.isfinite(batch["history_ctx"].rgb).all()
    assert torch.isfinite(batch["history_ctx"].cam_poses).all()
    assert torch.isfinite(batch["gt_target_trajs"]).all()
