# Upstream Third-Party Dependencies (Read-Only / Minimal Patch)

Clone or link the upstream repositories here without modifying core `topobelief/` modules:

1. `Elastic-Tracker/`: `git clone https://github.com/ZJU-FAST-Lab/Elastic-Tracker.git`
   - Reused for `uav_simulator`, `local_sensing`, and `traj_opt` (deterministic safety executor).
   - Subscribe its target goal interface to `/topobelief/strategic_goal` published by `topobelief/ros_bridge/ros_node.py`.
2. `vjepa2/`: Meta V-JEPA 2 encoder/predictor reference backbone.
3. `Eva-Tracker/` (optional): Table 2 baseline & Orin NX deployment reference.
