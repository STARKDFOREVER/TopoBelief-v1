"""Stage 1 training entry point: Privileged Scene Teacher T_eta + Base Probe F_psi.

Stage 1（特权教师 + 拓扑探针）Hydra 训练 CLI 入口。
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader, random_split

import topobelief.models  # noqa: F401 - populate registries
from topobelief.data.dataset import TopoBeliefDataset, collate_topobelief_batch
from topobelief.data.query_sampler import TopoQuerySampler
from topobelief.engine.trainer_stage1 import Stage1TeacherTrainer
from topobelief.models.probe.topo_losses import TopoLoss
from topobelief.models.world_model import TopoBeliefWorldModel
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
        cfg, include_teacher=True, include_evidence=False
    )
    world_model.configure_stage(1)
    assert world_model.teacher is not None

    loss_fn = TopoLoss(
        alpha_geo=float(cfg.train.alpha_geo),
        alpha_event=float(cfg.train.get("alpha_event", 0.0)),
        huber_delta=float(cfg.train.get("huber_delta", 0.2)),
        w_crit=float(cfg.train.get("w_crit", 0.2)),
        w_cover=float(cfg.train.get("w_cover", 0.05)),
    )
    sampler = TopoQuerySampler(
        num_los_queries=int(cfg.train.get("num_los_queries", 16)),
        num_corridor_queries=int(cfg.train.get("num_corridor_queries", 8)),
    )

    trainer = Stage1TeacherTrainer(
        teacher=world_model.teacher,
        probe=world_model.probe,
        loss_fn=loss_fn,
        query_sampler=sampler,
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
        device=str(cfg.device),
        log_dir=str(cfg.get("log_dir", "logs")),
    )
    trainer.fit(
        dataloader=train_loader,
        val_loader=val_loader,
        epochs=int(cfg.train.epochs),
        save_path=cfg.checkpoints.stage1,
    )
    print(f"[Stage 1] Checkpoint saved to {cfg.checkpoints.stage1}")


if __name__ == "__main__":
    main()
