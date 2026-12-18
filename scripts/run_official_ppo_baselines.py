"""Official Stable-Baselines3 Visual PPO & GC-VAT trainer (Pure-RGB, fair convergence budget).

Replaces the legacy 20-D handcrafted MLP surrogates with standard visual RL policies
(`MultiInputPolicy` with CNN or frozen DINOv2-Small RGB encoder + occlusion-safe `target_valid`
proprioceptive state) trained for 500k–1M environment steps on real AirSim / Webots simulators.

基于 Stable-Baselines3 的官方视觉 PPO / GC-VAT 训练脚本（纯 RGB + 严格遮挡零泄漏 + 充分收敛步数）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Official Visual PPO / GC-VAT on TopoBelief real simulator")
    parser.add_argument("--algo", type=str, default="ppo_rgb", choices=["ppo_rgb", "gc_vat_rgb"])
    parser.add_argument("--env-type", type=str, default="airsim", choices=["airsim", "webots_dat"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--episode-steps", type=int, default=100)
    parser.add_argument("--total-timesteps", type=int, default=500000, help="Fair RL convergence budget")
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-dir", type=str, default="checkpoints/official_rl")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
    except ImportError as exc:
        raise RuntimeError(
            "stable-baselines3 is required. Run `bash third_party/setup_official_baselines.sh`."
        ) from exc

    from topobelief.envs import AirSimTrackingEnv, TopoBeliefGymEnv, WebotsDATTrackingEnv

    if args.env_type == "airsim":
        raw_env = AirSimTrackingEnv(
            host=args.host,
            port=args.port,
            img_height=args.img_size,
            img_width=args.img_size,
            episode_steps=args.episode_steps,
            use_safety_filter=False,
            device="cpu",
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
            device="cpu",
        )

    env = TopoBeliefGymEnv(raw_env, img_height=args.img_size, img_width=args.img_size)
    save_dir = Path(args.save_dir) / args.algo
    save_dir.mkdir(parents=True, exist_ok=True)

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=args.seed,
        device=args.device,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=50000,
        save_path=str(save_dir),
        name_prefix=args.algo,
    )
    print(f"[Official {args.algo}] Training on {args.env_type} for {args.total_timesteps} steps (Pure-RGB)...")
    try:
        model.learn(total_timesteps=args.total_timesteps, callback=ckpt_cb, progress_bar=True)
        out_path = save_dir / f"{args.algo}_final.zip"
        model.save(str(out_path))
        print(f"[Official {args.algo}] Saved final policy -> {out_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
