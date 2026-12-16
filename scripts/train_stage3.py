"""Stage 3 training entry point: Warm-start probe from Stage 1, fine-tune on STC-Flow, calibrate T_temp & rho_det.

Stage 3（三态证据 + 拓扑探针微调与校准）Hydra 训练 CLI 入口。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pathlib import Path

import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader, random_split

import topobelief.models  # noqa: F401 - populate registries
from topobelief.data.dataset import TopoBeliefDataset, collate_topobelief_batch
from topobelief.data.query_sampler import TopoQuerySampler
from topobelief.engine.trainer_stage3 import Stage3ProbeCalibrationTrainer
from topobelief.models.probe.topo_losses import TopoLoss
from topobelief.models.world_model import TopoBeliefWorldModel
from topobelief.utils.checkpoint import load_checkpoint
from topobelief.utils.seed import seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Execute `main`.

    中文说明：
    - 作用：命令行入口函数，解析配置并调度主流程执行。
    - 输入：`cfg` (DictConfig)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
    """
    seed_everything(int(cfg.seed))

    full_ds = TopoBeliefDataset(
        data_dir=cfg.data.dir,
        history_len=int(cfg.data.history_len),
        future_horizon=int(cfg.data.future_horizon),
        max_boxes=int(cfg.data.max_boxes),
        max_cylinders=int(cfg.data.max_cylinders),
    )
    val_len = max(1, int(0.15 * len(full_ds)))
    train_len = max(1, len(full_ds) - val_len)
    train_ds, val_ds = random_split(full_ds, [train_len, len(full_ds) - train_len])

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.data.batch_size),
        shuffle=True,
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_topobelief_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.data.batch_size),
        shuffle=False,
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_topobelief_batch,
    )

    world_model = TopoBeliefWorldModel.from_config(
        cfg, include_teacher=False, include_evidence=True
    )
    if Path(cfg.checkpoints.stage2).exists():
        ckpt2 = load_checkpoint(cfg.checkpoints.stage2, map_location="cpu")
        world_model.jepa.load_state_dict(ckpt2["jepa"])
        world_model.flow.load_state_dict(ckpt2["flow"])
    if Path(cfg.checkpoints.stage1).exists():
        ckpt1 = load_checkpoint(cfg.checkpoints.stage1, map_location="cpu")
        world_model.probe.load_state_dict(ckpt1["probe"], strict=False)
    world_model.configure_stage(3)

    loss_fn = TopoLoss(
        alpha_geo=float(cfg.train.alpha_geo),
        alpha_event=float(cfg.train.get("alpha_event", 0.5)),
        huber_delta=float(cfg.train.get("huber_delta", 0.2)),
        w_crit=float(cfg.train.get("w_crit", 0.2)),
        w_cover=float(cfg.train.get("w_cover", 0.05)),
    )

    trainer = Stage3ProbeCalibrationTrainer(
        jepa=world_model.jepa,
        flow=world_model.flow,
        probe=world_model.probe,
        loss_fn=loss_fn,
        query_sampler=TopoQuerySampler(),
        num_scenarios=int(cfg.train.get("num_scenarios", 8)),
        ode_steps=int(cfg.train.get("ode_steps", 4)),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
        device=str(cfg.device),
        log_dir=str(cfg.get("log_dir", "logs")),
    )
    calib = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=int(cfg.train.epochs),
        save_path=cfg.checkpoints.stage3,
        calibration_steps=int(cfg.train.get("calibration_steps", 50)),
    )
    print(f"[Stage 3] Saved to {cfg.checkpoints.stage3} | Calibration: {calib}")


if __name__ == "__main__":
    main()
