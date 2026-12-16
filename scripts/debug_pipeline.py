"""1-Command Developer Diagnostics: audits tensor contracts, stage freezing, Lipschitz bound, and latency.

一键开发者诊断审计 CLI：检查各阶段冻结参数量、张量契约、Lipschitz 上界与延迟分解。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import hydra
import torch
from omegaconf import DictConfig

import topobelief.models  # noqa: F401 - populate registries
from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
from topobelief.envs.scenarios import SCENARIO_TYPES
from topobelief.envs.synthetic_bifurcation import SyntheticBifurcationEnv
from topobelief.models.world_model import TopoBeliefWorldModel
from topobelief.utils.diagnostics import assert_finite, audit_world_model_stages
from topobelief.utils.seed import seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：`cfg` (DictConfig)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：结合 GroupSort-2 / 谱归一化或梯度范数约束执行 1-Lipschitz 间隙计算；基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
    """
    seed_everything(int(cfg.seed))
    device = torch.device(str(cfg.device) if torch.cuda.is_available() else "cpu")
    print(f"=== TopoBelief Diagnostic Audit (device={device}) ===")

    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=True, include_evidence=True).to(device)
    stage_report = audit_world_model_stages(wm)
    for stage_key, sub_counts in stage_report.items():
        tr_tot, all_tot = sub_counts["TOTAL"]
        details = ", ".join(
            f"{k}:{tr}/{tot}" for k, (tr, tot) in sub_counts.items() if k != "TOTAL" and tot > 0
        )
        print(f"  [{stage_key}] trainable={tr_tot:,} / {all_tot:,} ({details})")

    env = SyntheticBifurcationEnv(
        history_len=int(cfg.data.history_len),
        img_height=int(cfg.data.img_height),
        img_width=int(cfg.data.img_width),
        dt=float(cfg.eval.dt),
        episode_steps=10,
        device=str(device),
    )
    pipeline = TopoBeliefOnlinePipeline(
        world_model=wm,
        num_scenarios=int(cfg.online.num_scenarios),
        ode_steps=int(cfg.online.ode_steps),
        device=str(device),
    )

    print("\n--- Per-Archetype Forward & Latency Check ---")
    for idx, sc_type in enumerate(SCENARIO_TYPES):
        hist, info = env.reset(seed=idx, scenario_type=sc_type)
        assert_finite(hist.rgb, f"{sc_type}/rgb")
        assert_finite(hist.depth, f"{sc_type}/depth")
        decision, timings = pipeline.step(hist)
        assert_finite(decision.best_trajectory, f"{sc_type}/best_trajectory")
        assert_finite(decision.scores, f"{sc_type}/scores")

        if hasattr(wm.probe, "query_single_point") and info.los_ctrl_pts is not None:
            hist_dev = hist.to(device)
            with torch.no_grad():
                z_t = wm.encode_scene(hist_dev)
                sc = wm.imagine_coupled_scenarios(z_t, hist_dev, num_scenarios=2, ode_steps=2)
            q_pt = info.los_ctrl_pts[:, :, 0, :].clone().detach().to(device).requires_grad_(True)
            val = wm.probe.query_single_point(q_pt, sc.scene_codes, z_t, hist_dev)
            grad = torch.autograd.grad(val.sum(), q_pt)[0]
            grad_norm = float(grad.norm(dim=-1).max().item())
        else:
            grad_norm = float("nan")

        print(
            f"  {sc_type:<24s} | gt_los={info.gt_los_clearance:+.3f}m | "
            f"total={timings['total_ms']:6.1f}ms (jepa={timings['jepa_ms']:.1f}, "
            f"flow={timings['flow_ms']:.1f}, plan={timings['plan_ms']:.1f}) | "
            f"||grad F||={grad_norm:.3f}"
        )

    print("\n=== Diagnostic Audit PASSED ===")


if __name__ == "__main__":
    main()
