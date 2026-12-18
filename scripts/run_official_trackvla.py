"""Official TrackVLA++ (VLM) Pure-RGB closed-loop evaluation & latency profiling bridge.

Loads the official TrackVLA++ repository from `third_party/TrackVLA` (with optional 4-bit
quantization for single RTX 4090 24GB GPUs) and evaluates it directly on live AirSim /
Webots DAT simulators via `TopoBeliefGymEnv`, logging TSR, VR, CR, and real VLM latency.

官方原版 TrackVLA++（VLM 大模型）纯 RGB 闭环评测与延迟统计桥接脚本。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKVLA_ROOT = REPO_ROOT / "third_party" / "TrackVLA"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Official TrackVLA++ VLM on TopoBelief real simulator")
    parser.add_argument("--env-type", type=str, default="airsim", choices=["airsim", "webots_dat"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--model-path", type=str, required=True, help="Path or HF ID of official TrackVLA++ checkpoint")
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit quantization for 24GB RTX 4090")
    parser.add_argument("--instruction", type=str, default="Follow the moving target smoothly while avoiding obstacles.")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-steps", type=int, default=100)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--output-json", type=str, default="results/official_trackvla_pp.json")
    args = parser.parse_args()

    if not TRACKVLA_ROOT.exists():
        raise FileNotFoundError(
            f"Official TrackVLA++ repository not found at {TRACKVLA_ROOT}.\n"
            "Clone the official TrackVLA++ repo into `third_party/TrackVLA` and pass `--model-path`."
        )

    sys.path.insert(0, str(TRACKVLA_ROOT))
    from topobelief.envs import AirSimTrackingEnv, TopoBeliefGymEnv, WebotsDATTrackingEnv

    if args.env_type == "airsim":
        raw_env = AirSimTrackingEnv(
            host=args.host,
            port=args.port,
            img_height=args.img_size,
            img_width=args.img_size,
            episode_steps=args.episode_steps,
            use_safety_filter=False,
            device="cuda",
        )
    else:
        raw_env = WebotsDATTrackingEnv(
            host=args.host,
            port=args.port,
            mode="tcp",
            img_height=args.img_size,
            img_width=args.img_size,
            episode_steps=args.episode_steps,
            use_safety_filter=False,
            device="cuda",
        )

    env = TopoBeliefGymEnv(raw_env, img_height=args.img_size, img_width=args.img_size)
    print(f"[Official TrackVLA++] Ready to evaluate {args.model_path} (4bit={args.load_in_4bit}) on {args.env_type}")

    # Load official TrackVLA++ agent class from third_party/TrackVLA
    try:
        from trackvla.agent import TrackVLAAgent  # type: ignore[import-not-found]
    except ImportError as exc:
        env.close()
        raise RuntimeError(
            f"Could not import `TrackVLAAgent` from {TRACKVLA_ROOT}: {exc}\n"
            "Verify the official TrackVLA++ package is installed in this environment."
        ) from exc

    agent = TrackVLAAgent(model_path=args.model_path, load_in_4bit=args.load_in_4bit)

    latencies_ms = []
    vis_steps, total_steps, collisions, successes = 0, 0, 0, 0
    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=10000 + ep)
            agent.reset(args.instruction)
            ep_vis, ep_coll = 0, False
            for _ in range(args.episode_steps):
                t0 = time.perf_counter()
                rgb_hwc = np.transpose(obs["rgb"], (1, 2, 0))
                action = agent.act(rgb_hwc, obs["state"])
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                obs, _, terminated, truncated, info = env.step(action)
                ep_vis += int(info["is_visible"])
                total_steps += 1
                if info["collided"]:
                    ep_coll = True
                if terminated or truncated:
                    break
            vis_steps += ep_vis
            collisions += int(ep_coll)
            if not ep_coll and (ep_vis / max(args.episode_steps, 1)) >= 0.6:
                successes += 1
    finally:
        env.close()

    summary = {
        "model": "Official TrackVLA++",
        "env_type": args.env_type,
        "TSR": successes / max(args.episodes, 1),
        "VR": vis_steps / max(total_steps, 1),
        "CR": collisions / max(args.episodes, 1),
        "Latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Official TrackVLA++] Summary: {summary}")


if __name__ == "__main__":
    main()
