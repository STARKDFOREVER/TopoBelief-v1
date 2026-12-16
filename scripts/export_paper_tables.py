"""Aggregate multi-seed TopoBelief / Topo-UNIQUE evaluation JSONs into CSV, Markdown, and CVPR LaTeX tables.

Produces:
  - summary.csv / summary.md
  - table1_main.tex       (Main closed-loop comparison matching main.tex tab:main_exp)
  - table2_scenarios.tex  (Per-scenario VR/TSR breakdown across all 4 occlusion archetypes)
  - table3_ablation.tex   (Full 10-row ablation matrix matching main.tex tab:ablation)

多种子评测结果聚合脚本，自动输出论文级 summary.csv / Markdown 与 LaTeX 表格。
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Canonical display names and ordering for Table 1 (Main) and Table 3 (Ablation)
TABLE1_ORDER: List[Tuple[str, str]] = [
    ("baseline_myopic_pursuit", "Myopic Pursuit"),
    ("baseline_visibility_greedy", "Visibility Greedy"),
    ("sota_elastic_tracker", r"Elastic-Tracker$^\dagger$ (ICRA'22)"),
    ("sota_oavat_ppo_rl", r"OA-VAT / PPO-RL$^\dagger$ (CVPR'26)"),
    ("sota_eva_tracker", r"Eva-Tracker$^\dagger$ (ICRA'26)"),
    ("sota_belta_belief_mpc", r"BELTA$^\dagger$ (TII'26)"),
    ("sota_gc_vat", r"GC-VAT$^\dagger$ (NeurIPS'25)"),
    ("sota_trackvla_pp", r"TrackVLA++$^\dagger$ (arXiv'25)"),
    ("sota_peekaboo_wm", r"Peekaboo$^\dagger$ (arXiv'26)"),
    ("sota_tdmpc2_world_model", r"TD-MPC2$^\dagger$ (ICLR'24)"),
    ("topobelief_v1_decoupled", "TopoBelief v1 (Decoupled)"),
    ("topo_unique_v2_full", r"\textbf{Topo-UNIQUE v2 (Ours)}"),
]

TABLE3_ORDER: List[Tuple[str, str]] = [
    ("ablation_wo_coupled_flow", r"w/o 耦合流（因子化采样）"),
    ("ablation_wo_learned_anchors", r"w/o 学习锚点（均匀采样）"),
    ("ablation_wo_lipschitz_geo", r"w/o $\mathcal{L}_{\mathrm{geo}}$ 与 1-Lipschitz"),
    ("ablation_wo_non_anticipative_open_loop", r"w/o 非预知分支（开环期望）"),
    ("ablation_wo_non_anticipative_clairvoyant", r"w/o 非预知分支（先知平均）"),
    ("ablation_wo_jepa_gauss_reg", r"w/o JEPA 高斯正则 $\mathcal{L}_{\mathrm{gauss}}$"),
    ("ablation_dense_voxel_decoder", r"w/o 隐式探针（稠密 3D 体素解码器）"),
    ("ablation_pure_action_expert", r"纯流匹配 Action Expert（无非预知／级联）"),
    ("topobelief_v1_decoupled", r"w/o UNIQUE 时域级联（解耦安全滤波）"),
    ("ablation_cascaded_wo_topo_tail", r"w/o RTI 拓扑尾段线性化"),
    ("topo_unique_v2_full", r"\textbf{Topo-UNIQUE v2（完整版）}"),
]

SCENARIOS: List[Tuple[str, str]] = [
    ("corner_l_occlusion", "L-Corner"),
    ("pillar_forest", "Pillar Forest"),
    ("t_junction_bifurcation", "T-Junction"),
    ("vertical_overpass", "Vert. Overpass"),
]

METRICS = ["TSR", "VR", "ART", "CR", "Latency_ms", "MAE", "ECE"]


def _load_variant_runs(eval_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load all `<variant>__seed<S>.json` or `<variant>.json` files from eval_dir.

    中文说明：
    - 作用：实现 `_load_variant_runs` 功能逻辑。
    - 输入：`eval_dir` (Path)。
    - 输出：`Dict[str, List[Dict[str, Any]]]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(eval_dir.glob("*.json")):
        if path.name in {"summary.json", "manifest.json"}:
            continue
        stem = path.stem
        variant = stem.split("__seed")[0]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "TSR" in data:
            grouped[variant].append(data)
    return grouped


def _agg(values: List[float]) -> Tuple[float, float]:
    """Execute `_agg`.

    中文说明：
    - 作用：实现 `_agg` 功能逻辑。
    - 输入：`values` (List[float])。
    - 输出：`Tuple[float, float]` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=0))


def _fmt(mean: float, std: float, digits: int = 3, scale: float = 1.0, show_std: bool = False, bold: bool = False) -> str:
    """Execute `_fmt`.

    中文说明：
    - 作用：实现 `_fmt` 功能逻辑。
    - 输入：`mean` (float)、`std` (float)、`digits` (int)、`scale` (float)、`show_std` (bool)、`bold` (bool)。
    - 输出：`str` 类型结果。
    - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
    """
    if np.isnan(mean):
        return "--"
    m = mean * scale
    s = std * scale
    val = f"{m:.{digits}f}"
    if show_std and s > 1e-9:
        val = f"{val}$\\pm${s:.{digits}f}"
    return f"\\textbf{{{val}}}" if bold else val


def aggregate_results(eval_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Execute `aggregate_results`.

    中文说明：
    - 作用：实现 `aggregate_results` 功能逻辑。
    - 输入：`eval_dir` (Path)。
    - 输出：`Dict[str, Dict[str, Any]]` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    grouped = _load_variant_runs(eval_dir)
    summary: Dict[str, Dict[str, Any]] = {}
    for variant, runs in grouped.items():
        entry: Dict[str, Any] = {"num_seeds": len(runs)}
        for k in METRICS:
            m, s = _agg([float(r[k]) for r in runs if k in r])
            entry[f"{k}_mean"] = m
            entry[f"{k}_std"] = s
        per_scene: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for sc_key, _ in SCENARIOS:
            vr_vals = [
                float(r["per_scenario"][sc_key]["VR"])
                for r in runs
                if "per_scenario" in r and sc_key in r["per_scenario"]
            ]
            tsr_vals = [
                float(r["per_scenario"][sc_key]["TSR"])
                for r in runs
                if "per_scenario" in r and sc_key in r["per_scenario"]
            ]
            per_scene[sc_key] = {"VR": _agg(vr_vals), "TSR": _agg(tsr_vals)}
        entry["per_scenario"] = per_scene
        summary[variant] = entry
    return summary


def build_table1_tex(summary: Dict[str, Dict[str, Any]], show_std: bool) -> str:
    """Execute `build_table1_tex`.

    中文说明：
    - 作用：实现 `build_table1_tex` 功能逻辑。
    - 输入：`summary` (Dict[str, Dict[str, Any]])、`show_std` (bool)。
    - 输出：`str` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    lines = [
        r"% Auto-generated Table 1 (Main Closed-Loop Comparison)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{未知三维密集障碍环境下的闭环主动空中跟踪主对比实验结果（TSR/VR/CR 以百分比计）。}",
        r"\label{tab:main_exp_auto}",
        r"\footnotesize",
        r"\begin{tabularx}{\textwidth}{@{}l *{5}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        r"\textbf{对比方法} & \textbf{TSR (\%) $\uparrow$} & \textbf{VR (\%) $\uparrow$} & \textbf{ART (s) $\downarrow$} & \textbf{CR (\%) $\downarrow$} & \textbf{Latency (ms) $\downarrow$} \\",
        r"\midrule",
    ]
    for key, label in TABLE1_ORDER:
        if key not in summary:
            lines.append(f"{label} & -- & -- & -- & -- & -- \\\\")
            continue
        r = summary[key]
        is_ours = key == "topo_unique_v2_full"
        lines.append(
            f"{label} & "
            f"{_fmt(r['TSR_mean'], r['TSR_std'], 1, 100.0, show_std, is_ours)} & "
            f"{_fmt(r['VR_mean'], r['VR_std'], 1, 100.0, show_std, is_ours)} & "
            f"{_fmt(r['ART_mean'], r['ART_std'], 2, 1.0, show_std, is_ours)} & "
            f"{_fmt(r['CR_mean'], r['CR_std'], 1, 100.0, show_std, is_ours)} & "
            f"{_fmt(r['Latency_ms_mean'], r['Latency_ms_std'], 1, 1.0, show_std, is_ours)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def build_table2_tex(summary: Dict[str, Dict[str, Any]], show_std: bool) -> str:
    """Execute `build_table2_tex`.

    中文说明：
    - 作用：实现 `build_table2_tex` 功能逻辑。
    - 输入：`summary` (Dict[str, Dict[str, Any]])、`show_std` (bool)。
    - 输出：`str` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    lines = [
        r"% Auto-generated Table 2 (Per-Scenario Visibility Rate Breakdown)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{四类三维遮挡几何原型场景下的分场景可见率 VR (\%) 与总体成功率 TSR (\%) 对比。}",
        r"\label{tab:per_scenario_auto}",
        r"\footnotesize",
        r"\begin{tabularx}{\textwidth}{@{}l *{5}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        r"\textbf{方法变体} & \textbf{L-Corner VR $\uparrow$} & \textbf{Pillar Forest VR $\uparrow$} & \textbf{T-Junction VR $\uparrow$} & \textbf{Vert. Overpass VR $\uparrow$} & \textbf{Overall TSR $\uparrow$} \\",
        r"\midrule",
    ]
    ordered = TABLE1_ORDER + [
        ("ablation_pure_action_expert", "Pure Action Expert"),
        ("ablation_dense_voxel_decoder", "Dense Voxel Decoder"),
    ]
    for key, label in ordered:
        if key not in summary:
            continue
        r = summary[key]
        is_ours = key == "topo_unique_v2_full"
        sc_cells = [
            _fmt(r["per_scenario"][sc_key]["VR"][0], r["per_scenario"][sc_key]["VR"][1], 1, 100.0, show_std, is_ours)
            for sc_key, _ in SCENARIOS
        ]
        tsr_cell = _fmt(r["TSR_mean"], r["TSR_std"], 1, 100.0, show_std, is_ours)
        lines.append(f"{label} & " + " & ".join(sc_cells) + f" & {tsr_cell} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def build_table3_tex(summary: Dict[str, Dict[str, Any]], show_std: bool) -> str:
    """Execute `build_table3_tex`.

    中文说明：
    - 作用：实现 `build_table3_tex` 功能逻辑。
    - 输入：`summary` (Dict[str, Dict[str, Any]])、`show_std` (bool)。
    - 输出：`str` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    lines = [
        r"% Auto-generated Table 3 (Ablation Matrix matching main.tex tab:ablation)",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Topo-UNIQUE v2 核心模块消融实验矩阵。}",
        r"\label{tab:ablation_auto}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabularx}{\columnwidth}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{消融变体} & \textbf{TSR $\uparrow$} & \textbf{ART $\downarrow$} & \textbf{MAE $\downarrow$} & \textbf{ECE $\downarrow$} \\",
        r"\midrule",
    ]
    for key, label in TABLE3_ORDER:
        if key == "topo_unique_v2_full":
            lines.append(r"\midrule")
        if key not in summary:
            lines.append(f"{label} & -- & -- & -- & -- \\\\")
            continue
        r = summary[key]
        is_ours = key == "topo_unique_v2_full"
        lines.append(
            f"{label} & "
            f"{_fmt(r['TSR_mean'], r['TSR_std'], 1, 100.0, show_std, is_ours)} & "
            f"{_fmt(r['ART_mean'], r['ART_std'], 2, 1.0, show_std, is_ours)} & "
            f"{_fmt(r['MAE_mean'], r['MAE_std'], 3, 1.0, show_std, is_ours)} & "
            f"{_fmt(r['ECE_mean'], r['ECE_std'], 3, 1.0, show_std, is_ours)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_markdown(summary: Dict[str, Dict[str, Any]]) -> str:
    """Execute `build_markdown`.

    中文说明：
    - 作用：实现 `build_markdown` 功能逻辑。
    - 输入：`summary` (Dict[str, Dict[str, Any]])。
    - 输出：`str` 类型结果。
    - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
    """
    lines = [
        "| Variant | Seeds | TSR ↑ | VR ↑ | ART (s) ↓ | CR ↓ | MAE (m) ↓ | ECE ↓ | Latency (ms) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for variant in sorted(summary.keys()):
        r = summary[variant]
        lines.append(
            f"| {variant} | {r['num_seeds']} | "
            f"{r['TSR_mean']:.3f} | {r['VR_mean']:.3f} | {r['ART_mean']:.3f} | "
            f"{r['CR_mean']:.3f} | {r['MAE_mean']:.3f} | {r['ECE_mean']:.3f} | {r['Latency_ms_mean']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：将内存中的数组/指标结构化序列化并写入磁盘文件（.npz/.mat/.json/.csv）；通过 argparse 定义并解析命令行参数配置。
    """
    parser = argparse.ArgumentParser(description="Export Topo-UNIQUE v2 paper tables from eval JSONs")
    parser.add_argument("--eval-dir", type=str, required=True, help="Directory with variant evaluation JSONs")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory to write CSV/MD/LaTeX tables")
    parser.add_argument("--show-std", action="store_true", help="Include ±std in LaTeX tables when multi-seed")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = aggregate_results(eval_dir)
    if not summary:
        raise SystemExit(f"No evaluation JSONs found in {eval_dir}")

    # Write JSON & CSV
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_fields = ["Variant", "num_seeds"] + [f"{m}_{stat}" for m in METRICS for stat in ("mean", "std")]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for variant in sorted(summary.keys()):
            row = {"Variant": variant, "num_seeds": summary[variant]["num_seeds"]}
            for m in METRICS:
                row[f"{m}_mean"] = round(summary[variant][f"{m}_mean"], 5)
                row[f"{m}_std"] = round(summary[variant][f"{m}_std"], 5)
            writer.writerow(row)

    md = build_markdown(summary)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    (out_dir / "table1_main.tex").write_text(build_table1_tex(summary, args.show_std), encoding="utf-8")
    (out_dir / "table2_scenarios.tex").write_text(build_table2_tex(summary, args.show_std), encoding="utf-8")
    (out_dir / "table3_ablation.tex").write_text(build_table3_tex(summary, args.show_std), encoding="utf-8")

    print(f"[Export] Wrote summary.csv, summary.md, table1_main.tex, table2_scenarios.tex, table3_ablation.tex -> {out_dir}")
    print("\n" + md)


if __name__ == "__main__":
    main()
