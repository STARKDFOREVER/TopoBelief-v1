"""Automated Table 2 Baselines & Table 3 Full Ablation Matrix Benchmark Runner (TopoBelief + Topo-UNIQUE).

Executes all paper variants using Hydra's compose API, aggregates TSR/VR/ART/CR/Latency/MAE/ECE,
exports CSV + JSON summaries, and prints a publication-ready Markdown comparison table.

自动化 Table 2 基线矩阵与 Table 3 消融矩阵批量评测调度脚本（默认 synthetic 后端）。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

from hydra import compose, initialize_config_dir

from scripts.eval_closed_loop import evaluate_config

BENCHMARK_MATRIX: List[Tuple[str, List[str]]] = [
    ("TopoBelief v1 (Discrete Primitives)", []),
    ("Topo-UNIQUE v2 (Flow Expert + Cascaded MPC)", ["model/planner=topo_unique"]),
    ("Baseline: Myopic Pursuit", ["model/planner=myopic_pursuit"]),
    ("Baseline: Visibility Greedy", ["model/planner=visibility_greedy"]),
    ("SOTA: Elastic-Tracker (Visibility Corridor)", ["model/planner=elastic_tracker"]),
    ("SOTA: TD-MPC2 (Latent WM + MPPI)", ["model/planner=tdmpc2_world_model"]),
    ("SOTA: OA-VAT / PPO-RL (Recurrent Policy)", ["model/planner=occlusion_aware_rl"]),
    ("SOTA: Eva-Tracker (View-Angle Anticipation)", ["model/planner=eva_tracker"]),
    ("SOTA: BELTA (Belief-Space Chance MPC)", ["model/planner=belta_belief_mpc"]),
    ("SOTA: GC-VAT (Goal-Cond. Attention RL)", ["model/planner=gc_vat"]),
    ("SOTA: TrackVLA++ (Action-Chunk Transformer)", ["model/planner=trackvla_pp"]),
    ("SOTA: Peekaboo (Active Occlusion-Peeking)", ["model/planner=peekaboo_wm"]),
    ("Ablation 1: w/o Coupled Flow", ["model/flow=factorized_flow"]),
    ("Ablation 2: w/o Learned Anchors", ["model/probe=uniform_anchor"]),
    (
        "Ablation 3: w/o 1-Lipschitz & L_geo",
        ["model.probe.use_spectral_norm=false", "train.alpha_geo=0.0"],
    ),
    ("Ablation 4: w/o Non-Anticipative (Clairvoyant)", ["model/planner=clairvoyant"]),
    ("Ablation 5: w/o Non-Anticipative (Open-Loop)", ["model/planner=open_loop"]),
    ("Ablation 6: w/o JEPA Gauss Reg", ["model/jepa=no_gauss_reg"]),
    ("Ablation 7: + Depth Prior (Tri-State D_t)", ["model/probe=lipschitz_depth_prior"]),
    ("Ablation 8: Pure Flow Action Expert (No V_cont)", ["model/planner=pure_action_expert"]),
    ("Ablation 9: Dense 3D Voxel Decoder (32^3)", ["model/probe=dense_voxel_decoder"]),
]


def format_markdown_table(rows: List[Dict[str, object]]) -> str:
    """Execute `format_markdown_table`.

    中文说明：
    - 作用：实现 `format_markdown_table` 功能逻辑。
    - 输入：`rows` (List[Dict[str, object]])。
    - 输出：`str` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    headers = ["Variant", "TSR ↑", "VR ↑", "ART (s) ↓", "CR ↓", "Latency (ms) ↓", "MAE (m) ↓", "ECE ↓"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['Variant']} | {r['TSR']:.3f} | {r['VR']:.3f} | {r['ART']:.3f} | "
            f"{r['CR']:.3f} | {r['Latency_ms']:.1f} | {r['MAE']:.3f} | {r['ECE']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    parser = argparse.ArgumentParser(description="Run TopoBelief + Topo-UNIQUE Benchmark Suite")
    parser.add_argument(
        "--config-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "configs"),
    )
    parser.add_argument("--out-dir", type=str, default="results/benchmark_suite")
    parser.add_argument("--episodes", type=int, default=8, help="Episodes per variant")
    parser.add_argument("--steps", type=int, default=40, help="Steps per episode")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-scenarios", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=2)
    parser.add_argument("--env-type", type=str, default="synthetic", choices=["synthetic", "airsim", "webots_dat", "elastic_ros"])
    parser.add_argument("--export-mat", action="store_true", help="Export per-variant .mat and aggregated benchmark_suite_all.mat for MATLAB")
    parser.add_argument("--extra-override", action="append", default=[])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    with initialize_config_dir(version_base=None, config_dir=str(Path(args.config_dir).resolve())):
        for name, variant_overrides in BENCHMARK_MATRIX:
            slug = (
                name.lower()
                .replace(" ", "_")
                .replace(":", "")
                .replace("/", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("&", "and")
                .replace(",", "")
                .replace("+", "plus")
                .replace("^", "")
            )
            env_overrides = []
            if args.env_type == "synthetic":
                env_overrides.append("eval.env_type=synthetic")
            elif args.env_type == "airsim":
                env_overrides.append("eval=airsim_bifurcation")
            elif args.env_type == "webots_dat":
                env_overrides.append("eval=dat_bench")
            elif args.env_type == "elastic_ros":
                env_overrides.append("eval.env_type=elastic_ros")

            mat_overrides = (
                [
                    "eval.save_traces=true",
                    f"eval.output_mat={out_dir / (slug + '.mat')}",
                ]
                if args.export_mat
                else ["eval.output_mat=null"]
            )
            overrides = [
                *env_overrides,
                f"device={args.device}",
                f"eval.num_episodes={args.episodes}",
                f"eval.episode_steps={args.steps}",
                f"online.num_scenarios={args.num_scenarios}",
                f"online.ode_steps={args.ode_steps}",
                f"eval.output_json={out_dir / (slug + '.json')}",
                *mat_overrides,
                *variant_overrides,
                *args.extra_override,
            ]
            cfg = compose(config_name="config", overrides=overrides)
            metrics = evaluate_config(cfg)
            row = {
                "Variant": name,
                "TSR": float(metrics["TSR"]),
                "VR": float(metrics["VR"]),
                "ART": float(metrics["ART"]),
                "CR": float(metrics["CR"]),
                "Latency_ms": float(metrics["Latency_ms"]),
                "MAE": float(metrics["MAE"]),
                "ECE": float(metrics["ECE"]),
            }
            rows.append(row)
            print(
                f"[Suite] {name:<48s} | TSR={row['TSR']:.3f} VR={row['VR']:.3f} "
                f"CR={row['CR']:.3f} MAE={row['MAE']:.3f} Lat={row['Latency_ms']:.1f}ms",
                flush=True,
            )

    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Variant", "TSR", "VR", "ART", "CR", "Latency_ms", "MAE", "ECE"]
        )
        writer.writeheader()
        writer.writerows(rows)

    md = format_markdown_table(rows)
    (out_dir / "summary.md").write_text(md + "\n", encoding="utf-8")
    if args.export_mat and rows:
        import numpy as np
        from scipy.io import savemat

        mat_summary = {
            "env_type": args.env_type,
            "variants": np.array([str(r["Variant"]) for r in rows], dtype=object),
            "TSR": np.array([float(r["TSR"]) for r in rows], dtype=np.float64),
            "VR": np.array([float(r["VR"]) for r in rows], dtype=np.float64),
            "ART": np.array([float(r["ART"]) for r in rows], dtype=np.float64),
            "CR": np.array([float(r["CR"]) for r in rows], dtype=np.float64),
            "Latency_ms": np.array([float(r["Latency_ms"]) for r in rows], dtype=np.float64),
            "MAE": np.array([float(r["MAE"]) for r in rows], dtype=np.float64),
            "ECE": np.array([float(r["ECE"]) for r in rows], dtype=np.float64),
        }
        savemat(str(out_dir / "benchmark_suite_all.mat"), mat_summary, do_compression=True)
        print(f"[Suite] Exported multi-baseline MATLAB bundle -> {out_dir / 'benchmark_suite_all.mat'}")
    print("\n" + md)


if __name__ == "__main__":
    main()
