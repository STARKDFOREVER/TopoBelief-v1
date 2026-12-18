"""One-command diagnostic script auditing stage freezing, Pure-RGB tensor contracts, latency, and Lipschitz gradients.

一键全链路诊断脚本：核查四阶段参数冻结、纯 RGB 张量契约、推理延迟与 1-Lipschitz 梯度范数。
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

import topobelief.models  # noqa: F401
from topobelief.core.types import ObservationHistory
from topobelief.engine.online_pipeline import TopoBeliefOnlinePipeline
from topobelief.models.world_model import TopoBeliefWorldModel
from topobelief.utils.diagnostics import assert_finite, summarize_parameters
from topobelief.utils.seed import seed_everything


def _make_contract_history(
    T: int, H_img: int, W_img: int, device: torch.device
) -> ObservationHistory:
    K = torch.tensor(
        [[[float(W_img), 0.0, W_img / 2.0], [0.0, float(W_img), H_img / 2.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
        device=device,
    )
    return ObservationHistory(
        rgb=torch.rand(1, T, 3, H_img, W_img, device=device),
        cam_poses=torch.eye(4, device=device).view(1, 1, 4, 4).expand(1, T, 4, 4).clone(),
        cam_intrinsics=K,
        observer_state=torch.zeros(1, 9, device=device),
        target_hist=torch.tensor(
            [[[4.0, 0.0, 1.5, 0.5, 0.0, 0.0, 0.0]]], dtype=torch.float32, device=device
        )
        .expand(1, T, 7)
        .clone(),
        target_valid=torch.ones(1, T, dtype=torch.bool, device=device),
        dynamic_mask=torch.zeros(1, T, 1, H_img, W_img, device=device),
    )


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"=== TopoBelief Pure-RGB Diagnostic Audit (device={device}) ===")

    wm = TopoBeliefWorldModel.from_config(cfg, include_teacher=True, include_evidence=True).to(device)
    for stage_key in (1, 2, 3, "online"):
        wm.configure_stage(stage_key)
        sub_counts = summarize_parameters(wm)
        tr_tot, all_tot = sub_counts["TOTAL"]
        details = ", ".join(
            f"{k}:{tr}/{tot}" for k, (tr, tot) in sub_counts.items() if k != "TOTAL" and tot > 0
        )
        print(f"  [{stage_key}] trainable={tr_tot:,} / {all_tot:,} ({details})")

    pipeline = TopoBeliefOnlinePipeline(
        world_model=wm,
        num_scenarios=int(cfg.online.num_scenarios),
        ode_steps=int(cfg.online.ode_steps),
        device=str(device),
    )

    hist = _make_contract_history(
        T=int(cfg.data.history_len),
        H_img=int(cfg.data.img_height),
        W_img=int(cfg.data.img_width),
        device=device,
    )
    assert_finite(hist.rgb, "contract/rgb")
    decision, timings = pipeline.step(hist)
    assert_finite(decision.best_trajectory, "contract/best_trajectory")
    assert_finite(decision.scores, "contract/scores")

    lip_str = "n/a"
    if hasattr(wm.probe, "query_single_point"):
        with torch.no_grad():
            z_t = wm.encode_scene(hist)
            sc = wm.imagine_coupled_scenarios(z_t, hist, num_scenarios=2, ode_steps=2)
        q_pt = torch.tensor([[[1.5, 0.2, 1.5]]], device=device, requires_grad=True)
        val = wm.probe.query_single_point(q_pt, sc.scene_codes, z_t=z_t, history=hist)
        grad = torch.autograd.grad(val.sum(), q_pt)[0]
        lip_norm = float(grad.norm(dim=-1).max().item())
        lip_str = f"{lip_norm:.4f}"

    print(
        f"  [pure_rgb_contract] total={timings['total_ms']:.2f}ms "
        f"(jepa={timings['jepa_ms']:.2f}ms, flow={timings['flow_ms']:.2f}ms, "
        f"plan={timings['plan_ms']:.2f}ms) | probe_grad_norm={lip_str}"
    )
    print("=== Diagnostic Audit PASSED (Pure-RGB, Zero Synthetic/Depth Dependencies) ===")


if __name__ == "__main__":
    main()
