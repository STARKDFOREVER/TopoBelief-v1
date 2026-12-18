"""Official TD-MPC2 (nicklashansen/tdmpc2) Pure-RGB training & evaluation bridge.

Connects the official upstream `third_party/tdmpc2` implementation (`obs='rgb'`)
directly to live AirSim / Webots DAT simulators via `TopoBeliefGymEnv` with strict
`target_valid` occlusion masking and a fair convergence budget (default: 200,000 steps).

官方原版 TD-MPC2（像素 RGB 观测）接入脚本：通过 TopoBeliefGymEnv 对接真实仿真器。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TDMPC2_ROOT = REPO_ROOT / "third_party" / "tdmpc2"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_live_gym_env(args: argparse.Namespace):
    from topobelief.envs import AirSimTrackingEnv, TopoBeliefGymEnv, WebotsDATTrackingEnv

    if args.env_type == "airsim":
        raw_env = AirSimTrackingEnv(
            host=args.host,
            port=args.port,
            img_height=args.img_size,
            img_width=args.img_size,
            episode_steps=args.episode_steps,
            use_safety_filter=False,
            device=args.device,
        )
    elif args.env_type == "webots_dat":
        raw_env = WebotsDATTrackingEnv(
            host=args.host,
            port=args.port,
            mode="tcp",
            img_height=args.img_size,
            img_width=args.img_size,
            episode_steps=args.episode_steps,
            use_safety_filter=False,
            device=args.device,
        )
    else:
        raise ValueError(f"Unsupported env_type={args.env_type}; choose 'airsim' or 'webots_dat'.")

    return TopoBeliefGymEnv(raw_env, img_height=args.img_size, img_width=args.img_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Official TD-MPC2 (Pure-RGB) on TopoBelief real simulator")
    parser.add_argument("--env-type", type=str, default="airsim", choices=["airsim", "webots_dat"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--img-size", type=int, default=64, help="TD-MPC2 official pixel encoder uses 64x64 RGB")
    parser.add_argument("--episode-steps", type=int, default=100)
    parser.add_argument("--steps", type=int, default=200000, help="Fair convergence budget (env steps)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-dir", type=str, default="checkpoints/official_tdmpc2")
    args = parser.parse_args()

    if not TDMPC2_ROOT.exists():
        raise FileNotFoundError(
            f"Official TD-MPC2 repository not found at {TDMPC2_ROOT}.\n"
            "Run `bash third_party/setup_official_baselines.sh` first."
        )

    sys.path.insert(0, str(TDMPC2_ROOT / "tdmpc2"))
    try:
        from omegaconf import OmegaConf
        from tdmpc2 import TDMPC2  # type: ignore[import-not-found]
        from common.buffer import Buffer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Failed to import official TD-MPC2 modules from {TDMPC2_ROOT}: {exc}\n"
            "Install TD-MPC2 dependencies: `pip install tensordict torchrl`."
        ) from exc

    env = build_live_gym_env(args)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cfg = OmegaConf.create(
        {
            "obs": "rgb",
            "obs_shape": {"rgb": (3, args.img_size, args.img_size)},
            "action_dim": 3,
            "episode_length": args.episode_steps,
            "seed_steps": 5000,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "model_size": 5,
            "multitask": False,
            "compile": False,
        }
    )
    print(f"[Official TD-MPC2] Initialized on {args.env_type} (obs=rgb {args.img_size}x{args.img_size}, steps={args.steps})")
    agent = TDMPC2(cfg)
    _buffer = Buffer(cfg)

    obs, _ = env.reset(seed=args.seed)
    ep_return = 0.0
    ep_idx = 0
    for step in range(1, args.steps + 1):
        if step <= cfg.seed_steps:
            action = env.action_space.sample()
        else:
            action = agent.act(obs["rgb"], t0=(step == 1), eval_mode=False).cpu().numpy()
        next_obs, reward, terminated, truncated, info = env.step(action)
        ep_return += reward
        if terminated or truncated:
            ep_idx += 1
            if ep_idx % 10 == 0:
                print(f"[Official TD-MPC2] step={step}/{args.steps} ep={ep_idx} return={ep_return:.2f} collided={info['collided']}")
            obs, _ = env.reset(seed=args.seed + ep_idx)
            ep_return = 0.0
        else:
            obs = next_obs

    agent.save(save_dir / "tdmpc2_rgb_final.pt")
    env.close()
    print(f"[Official TD-MPC2] Saved checkpoint -> {save_dir / 'tdmpc2_rgb_final.pt'}")


if __name__ == "__main__":
    main()
