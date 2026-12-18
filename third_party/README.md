# Official Upstream Baselines & Vision Backbones (`third_party/`)

All SOTA comparison baselines in TopoBelief-v1 use **official upstream prototypes with their native input/output contracts preserved**.

> **Modality Policy**:
> - **TopoBelief (Ours)** is strictly **Pure-RGB** (`ObservationHistory` contains no depth channel; only RGB + SE(3) camera poses + intrinsics).
> - **Official Baselines** retain their **original native sensor inputs and action outputs** unmodified (e.g., Elastic-Tracker and Eva-Tracker continue to consume native simulator depth/pointcloud/ESDF via ROS1; TD-MPC2 uses its official `obs=rgb`/`obs=state` interface; TrackVLA++ uses its official RGB + language instruction VLM interface).

Run `bash third_party/setup_official_baselines.sh` to clone official repositories and install dependencies:

1. **Elastic-Tracker (`third_party/Elastic-Tracker`) & Eva-Tracker (`third_party/Eva-Tracker`)**:
   - Official ROS1 C++ planners. Keep their native depth/pointcloud/ESDF ROS topics from AirSim / Webots / Gazebo untouched (`sim/airsim/settings.json` and `sim/webots/worlds/topobelief_dat_urban.wbt` retain native simulator depth cameras for these baselines).
   - Launch via `third_party/elastic_tracker_patch/run_topobelief_ros.sh`.
2. **TD-MPC2 (`third_party/tdmpc2`, `nicklashansen/tdmpc2`)**:
   - Official TD-MPC2 implementation (`obs=rgb` or native `obs=state`), connected to the live simulator via `scripts/run_official_tdmpc2.py --env-type airsim --steps 200000`.
3. **PPO-RL (OA-VAT) & GC-VAT (`stable-baselines3`)**:
   - Official `Stable-Baselines3` `MultiInputPolicy` with visual RGB CNN + strict `target_valid`-filtered state via `scripts/run_official_ppo_baselines.py --total-timesteps 500000`.
4. **TrackVLA++ (`third_party/TrackVLA`)**:
   - Official VLM prototype keeping its native RGB + language instruction input and action-chunk output via `scripts/run_official_trackvla.py --model-path <ckpt> --load-in-4bit`.
5. **V-JEPA 2 (`third_party/vjepa2`, `facebookresearch/vjepa2`)**:
   - Official Meta V-JEPA 2 encoder/predictor for TopoBelief's `model/jepa=vjepa2_lora`.
