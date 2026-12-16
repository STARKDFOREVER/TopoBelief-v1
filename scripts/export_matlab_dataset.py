"""Export TopoBelief closed-loop evaluation results & episode traces to MATLAB (.mat).

Produces a clean, MATLAB-native struct hierarchy loadable via `load('eval_*.mat')`:
  - `summary`: scalar metrics (TSR, VR, ART, CR, MAE, ECE, Latency_ms, Mean_DAT_Reward)
  - `per_scenario`: struct per occlusion archetype (TSR, VR, episodes)
  - `episodes`: 1xN struct array, each with dense numeric matrices:
      episode_id, scenario, collided, boxes [Nb x 6], cylinders [Nc x 5],
      step [T x 1], time_s [T x 1], obs_pos [T x 3], obs_vel [T x 3],
      tgt_pos [T x 3], tgt_vel [T x 3], is_visible [T x 1],
      gt_los [T x 1], pred_los [T x 1], pred_conf [T x 1],
      best_cand [T x 1], hysteresis_weight [T x 1], occluded_steps [T x 1],
      dat_reward [T x 1], total_ms [T x 1], encode_ms [T x 1],
      flow_ms [T x 1], plan_ms [T x 1]
  - `calibration`: reliability diagram bin centers, accuracies, confidences, counts

评测摘要 JSON 与轨迹 trace 转结构化 MATLAB .mat 数据包的导出工具。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.io import savemat


def _safe_float(val: Any, default: float = np.nan) -> float:
    """Execute `_safe_float`.

    中文说明：
    - 作用：实现 `_safe_float` 功能逻辑。
    - 输入：`val` (Any)、`default` (float)。
    - 输出：`float` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if val is None:
        return float(default)
    return float(val)


def build_matlab_payload(
    summary: Dict[str, Any],
    traces: Optional[List[Dict[str, Any]]] = None,
    method_name: str = "TopoBelief_v2",
    env_type: str = "synthetic",
) -> Dict[str, Any]:
    """Pack evaluation summary and episode traces into a MATLAB-compatible dict.

    中文说明：
    - 作用：实现 `build_matlab_payload` 功能逻辑。
    - 输入：`summary` (Dict[str, Any])、`traces` (Optional[List[Dict[str, Any]]])、`method_name` (str)、`env_type` (str)。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    mat_summary: Dict[str, Any] = {
        "method_name": str(method_name),
        "env_type": str(env_type),
        "TSR": float(summary.get("TSR", 0.0)),
        "VR": float(summary.get("VR", 0.0)),
        "ART": float(summary.get("ART", 0.0)),
        "CR": float(summary.get("CR", 0.0)),
        "MAE": float(summary.get("MAE", 0.0)),
        "ECE": float(summary.get("ECE", 0.0)),
        "Latency_ms": float(summary.get("Latency_ms", 0.0)),
        "Mean_DAT_Reward": float(summary.get("Mean_DAT_Reward", 0.0)),
    }

    per_sc_raw = summary.get("per_scenario", {})
    mat_per_scenario: Dict[str, Any] = {}
    if isinstance(per_sc_raw, dict):
        for sc_key, sc_val in per_sc_raw.items():
            safe_key = str(sc_key).replace("-", "_").replace(" ", "_")
            mat_per_scenario[safe_key] = {
                "TSR": float(sc_val.get("TSR", 0.0)),
                "VR": float(sc_val.get("VR", 0.0)),
                "episodes": int(sc_val.get("episodes", 0)),
            }

    ep_structs: List[Dict[str, Any]] = []
    all_probs: List[float] = []
    all_labels: List[float] = []

    for ep in traces or []:
        steps = ep.get("steps", [])
        T = len(steps)
        obs_pos = np.zeros((T, 3), dtype=np.float64)
        obs_vel = np.zeros((T, 3), dtype=np.float64)
        tgt_pos = np.zeros((T, 3), dtype=np.float64)
        tgt_vel = np.zeros((T, 3), dtype=np.float64)
        step_arr = np.zeros((T, 1), dtype=np.float64)
        time_s = np.zeros((T, 1), dtype=np.float64)
        is_vis = np.zeros((T, 1), dtype=np.float64)
        gt_los = np.full((T, 1), np.nan, dtype=np.float64)
        pred_los = np.full((T, 1), np.nan, dtype=np.float64)
        pred_conf = np.full((T, 1), np.nan, dtype=np.float64)
        best_cand = np.zeros((T, 1), dtype=np.float64)
        hyst_w = np.zeros((T, 1), dtype=np.float64)
        occ_cnt = np.zeros((T, 1), dtype=np.float64)
        dat_rew = np.zeros((T, 1), dtype=np.float64)
        total_ms = np.zeros((T, 1), dtype=np.float64)
        encode_ms = np.zeros((T, 1), dtype=np.float64)
        flow_ms = np.zeros((T, 1), dtype=np.float64)
        plan_ms = np.zeros((T, 1), dtype=np.float64)

        for i, st in enumerate(steps):
            step_arr[i, 0] = float(st.get("step", i))
            time_s[i, 0] = _safe_float(st.get("time_s"), float(i) * 0.05)
            obs_pos[i] = np.asarray(st.get("obs_pos", [0.0, 0.0, 0.0]), dtype=np.float64)[:3]
            obs_vel[i] = np.asarray(st.get("obs_vel", [0.0, 0.0, 0.0]), dtype=np.float64)[:3]
            tgt_pos[i] = np.asarray(st.get("tgt_pos", [0.0, 0.0, 0.0]), dtype=np.float64)[:3]
            tgt_vel[i] = np.asarray(st.get("tgt_vel", [0.0, 0.0, 0.0]), dtype=np.float64)[:3]
            vis_val = 1.0 if bool(st.get("is_visible", False)) else 0.0
            is_vis[i, 0] = vis_val
            gt_los[i, 0] = _safe_float(st.get("gt_los"))
            pm = _safe_float(st.get("pred_los"))
            pred_los[i, 0] = pm
            pred_conf[i, 0] = _safe_float(st.get("pred_conf"), 0.5)
            best_cand[i, 0] = float(st.get("best_cand", 0))
            hyst_w[i, 0] = _safe_float(st.get("hysteresis_weight"), 0.0)
            occ_cnt[i, 0] = _safe_float(st.get("occluded_steps"), 0.0)
            dat_rew[i, 0] = _safe_float(st.get("dat_reward"), 0.0)
            total_ms[i, 0] = _safe_float(st.get("total_ms"), 0.0)
            encode_ms[i, 0] = _safe_float(st.get("encode_ms"), 0.0)
            flow_ms[i, 0] = _safe_float(st.get("flow_ms"), 0.0)
            plan_ms[i, 0] = _safe_float(st.get("plan_ms"), 0.0)

            if not np.isnan(pm):
                prob = float(1.0 / (1.0 + np.exp(-6.0 * pm)))
                all_probs.append(prob)
                all_labels.append(vis_val)

        raw_b = np.asarray(ep.get("boxes", np.zeros((0, 7))), dtype=np.float64)
        boxes = raw_b.reshape(-1, raw_b.shape[-1]) if raw_b.size > 0 else np.zeros((0, 7), dtype=np.float64)
        cyls = np.asarray(ep.get("cylinders", np.zeros((0, 5))), dtype=np.float64).reshape(-1, 5)
        ep_structs.append(
            {
                "episode_id": int(ep.get("episode", len(ep_structs))),
                "scenario": str(ep.get("scenario", "unknown")),
                "collided": int(bool(ep.get("collided", False))),
                "boxes": boxes,
                "cylinders": cyls,
                "step": step_arr,
                "time_s": time_s,
                "obs_pos": obs_pos,
                "obs_vel": obs_vel,
                "tgt_pos": tgt_pos,
                "tgt_vel": tgt_vel,
                "is_visible": is_vis,
                "gt_los": gt_los,
                "pred_los": pred_los,
                "pred_conf": pred_conf,
                "best_cand": best_cand,
                "hysteresis_weight": hyst_w,
                "occluded_steps": occ_cnt,
                "dat_reward": dat_rew,
                "total_ms": total_ms,
                "encode_ms": encode_ms,
                "flow_ms": flow_ms,
                "plan_ms": plan_ms,
            }
        )

    # Reliability diagram calibration bins (10 bins)
    n_bins = 10
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    bin_acc = np.full(n_bins, np.nan, dtype=np.float64)
    bin_conf = np.full(n_bins, np.nan, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.float64)
    if all_probs:
        probs_np = np.asarray(all_probs, dtype=np.float64)
        labels_np = np.asarray(all_labels, dtype=np.float64)
        for idx, (b0, b1) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (probs_np >= b0) & (probs_np <= b1 if idx == n_bins - 1 else probs_np < b1)
            if mask.any():
                bin_acc[idx] = float(labels_np[mask].mean())
                bin_conf[idx] = float(probs_np[mask].mean())
                bin_counts[idx] = float(mask.sum())

    return {
        "summary": mat_summary,
        "per_scenario": mat_per_scenario,
        "episodes": np.array(ep_structs, dtype=object) if ep_structs else np.empty((0,), dtype=object),
        "calibration": {
            "bin_centers": bin_centers,
            "bin_acc": bin_acc,
            "bin_conf": bin_conf,
            "bin_counts": bin_counts,
        },
    }


def save_matlab_dataset(
    output_mat_path: str | Path,
    summary: Dict[str, Any],
    traces: Optional[List[Dict[str, Any]]] = None,
    method_name: str = "TopoBelief_v2",
    env_type: str = "synthetic",
) -> Path:
    """Execute `save_matlab_dataset`.

    中文说明：
    - 作用：实现 `save_matlab_dataset` 功能逻辑。
    - 输入：`output_mat_path` (str | Path)、`summary` (Dict[str, Any])、`traces` (Optional[List[Dict[str, Any]]])、`method_name` (str)、`env_type` (str)。
    - 输出：`Path` 类型结果。
    - 计算方法：将内存中的数组/指标结构化序列化并写入磁盘文件（.npz/.mat/.json/.csv）。
    """
    out_path = Path(output_mat_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_matlab_payload(summary, traces, method_name=method_name, env_type=env_type)
    savemat(str(out_path), payload, do_compression=True)
    return out_path


def main() -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    parser = argparse.ArgumentParser(description="Convert TopoBelief evaluation JSON + traces into MATLAB .mat.")
    parser.add_argument("--summary-json", type=str, required=True, help="Path to eval summary JSON.")
    parser.add_argument("--traces-json", type=str, default=None, help="Optional path to *_traces.json.")
    parser.add_argument("--output-mat", type=str, required=True, help="Destination .mat path.")
    parser.add_argument("--method-name", type=str, default="TopoBelief_v2", help="Method label stored in .mat.")
    parser.add_argument("--env-type", type=str, default="synthetic", help="Simulator tag (synthetic/airsim/webots_dat).")
    args = parser.parse_args()

    summary_path = Path(args.summary_json)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    traces = None
    traces_path = Path(args.traces_json) if args.traces_json else summary_path.with_name(summary_path.stem + "_traces.json")
    if traces_path.exists():
        traces = json.loads(traces_path.read_text(encoding="utf-8"))

    saved = save_matlab_dataset(
        output_mat_path=args.output_mat,
        summary=summary,
        traces=traces,
        method_name=args.method_name,
        env_type=args.env_type,
    )
    print(f"[MATLAB Export] Saved structured dataset to {saved} (episodes={len(traces) if traces else 0})")


if __name__ == "__main__":
    main()
