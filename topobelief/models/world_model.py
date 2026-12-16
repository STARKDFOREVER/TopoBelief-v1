"""Unified TopoBeliefWorldModel spine unifying Sections 4.1 -> 4.2 -> 4.3 -> 4.4 (+ Topo-UNIQUE).

统一的 TopoBeliefWorldModel 主干，负责按 Stage 1–3 冻结协议编排 JEPA、STC-Flow、探针与规划器。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from topobelief.core.registry import (
    ACTION_EXPERT_REGISTRY,
    ANCHOR_SELECTOR_REGISTRY,
    CLEARANCE_PROBE_REGISTRY,
    EXECUTOR_REGISTRY,
    FLOW_MODEL_REGISTRY,
    JEPA_LOSS_REGISTRY,
    LATENT_PREDICTOR_REGISTRY,
    PLANNER_REGISTRY,
    PRIVILEGED_TEACHER_REGISTRY,
    SCENE_ENCODER_REGISTRY,
    VELOCITY_FIELD_REGISTRY,
)
from topobelief.core.types import (
    ClearanceOutput,
    CoupledScenarios,
    CurveQuery,
    LatentContext,
    ObservationHistory,
    StrategicDecision,
)
from topobelief.models.flow.base import BaseCoupledFlow, BasePrivilegedTeacher
from topobelief.models.jepa.rgbd_jepa import DenseRGBDJEPA
from topobelief.models.planner.action_expert import FlowMatchingActionExpert, HybridProposalGenerator
from topobelief.models.planner.base import BaseStrategicEvaluator
from topobelief.models.planner.candidate_gen import CandidateManeuverGenerator
from topobelief.models.planner.temporal_cascaded_mpc import DecoupledSafetyPassthrough
from topobelief.models.probe.base import BaseClearanceProbe
from topobelief.models.probe.tristate_evidence import TriStateEvidenceAggregator


class TopoBeliefWorldModel(nn.Module):
    """Single coherent architectural spine for TopoBelief / Topo-UNIQUE across all stages & online loop.

            Guarantees identical tensor contracts, coordinate frames, and upstream backbone wiring
            across Stage 1 (Privileged Teacher), Stage 2 (JEPA + STC-Flow), Stage 3 (Probe + Calibration),
            and Algorithm 1 (20-30 Hz Online Strategic Planning with optional Action Expert & UNIQUE Executor).

    中文说明：
    - 作用：`TopoBeliefWorldModel` 核心模块类（继承自 `nn.Module`），负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`from_config`、`configure_stage`、`_set_grad`、`encode_scene`、`imagine_coupled_scenarios`、`query_topology` 等。
    """

    def __init__(
        self,
        jepa: DenseRGBDJEPA,
        flow: BaseCoupledFlow,
        probe: BaseClearanceProbe,
        candidate_gen: CandidateManeuverGenerator,
        planner: BaseStrategicEvaluator,
        teacher: Optional[BasePrivilegedTeacher] = None,
        action_expert: Optional[FlowMatchingActionExpert] = None,
        executor: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.teacher = teacher
        self.jepa = jepa
        self.flow = flow
        self.probe = probe
        self.action_expert = action_expert
        self.candidate_gen = candidate_gen
        self.planner = planner
        self.executor = executor if executor is not None else DecoupledSafetyPassthrough()

    @classmethod
    def from_config(
        cls,
        cfg,
        include_teacher: bool = False,
        include_evidence: bool = True,
    ) -> "TopoBeliefWorldModel":
        """Construct the complete unified world model from a Hydra DictConfig.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.from_config` 功能逻辑。
        - 输入：`cfg`、`include_teacher` (bool)、`include_evidence` (bool)。
        - 输出：`'TopoBeliefWorldModel'` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        encoder = SCENE_ENCODER_REGISTRY.build(cfg.model.jepa.encoder)
        upstream_pred = getattr(getattr(encoder, "backbone_hub", None), "predictor_ext", None)
        predictor = LATENT_PREDICTOR_REGISTRY.build(
            cfg.model.jepa.predictor, upstream_predictor=upstream_pred
        )
        jepa_loss = JEPA_LOSS_REGISTRY.build(cfg.model.jepa.loss)
        jepa = DenseRGBDJEPA(
            encoder=encoder,
            predictor=predictor,
            loss_fn=jepa_loss,
            ema_decay=float(cfg.model.jepa.ema_decay),
        )

        teacher = (
            PRIVILEGED_TEACHER_REGISTRY.build(cfg.model.flow.teacher) if include_teacher else None
        )
        v_field = VELOCITY_FIELD_REGISTRY.build(cfg.model.flow.velocity_field)
        flow = FLOW_MODEL_REGISTRY.build(cfg.model.flow.ot_cfm, velocity_field=v_field)

        anchor_selector = (
            ANCHOR_SELECTOR_REGISTRY.build(cfg.model.probe.anchor_selector)
            if "anchor_selector" in cfg.model.probe and cfg.model.probe.anchor_selector is not None
            else None
        )
        evidence_agg = (
            TriStateEvidenceAggregator(**cfg.model.probe.evidence)
            if (include_evidence and "evidence" in cfg.model.probe and cfg.model.probe.evidence is not None)
            else None
        )
        probe_cfg = {
            k: v for k, v in cfg.model.probe.items() if k not in ("anchor_selector", "evidence")
        }
        probe = CLEARANCE_PROBE_REGISTRY.build(
            probe_cfg,
            anchor_selector=anchor_selector,
            evidence_aggregator=evidence_agg,
        )

        # Support optional Topo-UNIQUE action_expert & temporal_cascaded_mpc nested in planner cfg
        planner_raw = {k: v for k, v in cfg.model.planner.items()}
        action_expert_cfg = planner_raw.pop("action_expert", None)
        executor_cfg = planner_raw.pop("executor", None)

        action_expert = (
            ACTION_EXPERT_REGISTRY.build(action_expert_cfg)
            if action_expert_cfg is not None
            else None
        )
        executor = (
            EXECUTOR_REGISTRY.build(executor_cfg)
            if executor_cfg is not None
            else DecoupledSafetyPassthrough()
        )

        horizon = int(cfg.data.future_horizon)
        dt = float(cfg.eval.get("dt", 0.1))
        if action_expert is not None:
            cand_gen: CandidateManeuverGenerator = HybridProposalGenerator(
                action_expert=action_expert,
                horizon=horizon,
                dt=dt,
            )
        else:
            cand_gen = CandidateManeuverGenerator(horizon=horizon, dt=dt)

        planner = PLANNER_REGISTRY.build(planner_raw)
        return cls(
            jepa=jepa,
            flow=flow,
            probe=probe,
            candidate_gen=cand_gen,
            planner=planner,
            teacher=teacher,
            action_expert=action_expert,
            executor=executor,
        )

    def configure_stage(self, stage: str | int) -> None:
        """Enforce exact module freeze/remove protocol across training stages & online inference.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.configure_stage` 功能逻辑。
        - 输入：`stage` (str | int)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        stage_s = str(stage).lower()
        if stage_s == "1":
            self._set_grad(self.teacher, True)
            self._set_grad(self.probe, True)
            self._set_grad(self.jepa, False)
            self._set_grad(self.flow, False)
            self._set_grad(self.action_expert, False)
        elif stage_s == "2":
            self._set_grad(self.teacher, False)
            self._set_grad(self.jepa, True)
            self._set_grad(self.flow, True)
            self._set_grad(self.probe, False)
            self._set_grad(self.action_expert, True)
        elif stage_s == "3":
            self.teacher = None
            self._set_grad(self.jepa, False)
            self._set_grad(self.flow, False)
            self._set_grad(self.probe, True)
            self._set_grad(self.action_expert, False)
        elif stage_s == "online":
            self.teacher = None
            self.eval()
            for p in self.parameters():
                p.requires_grad = False
        else:
            raise ValueError(f"Unknown stage '{stage}'. Expected 1, 2, 3, or 'online'.")

    @staticmethod
    def _set_grad(module: Optional[nn.Module], flag: bool) -> None:
        """Execute `_set_grad`.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel._set_grad` 功能逻辑。
        - 输入：`module` (Optional[nn.Module])、`flag` (bool)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if module is None:
            return
        module.train(flag)
        for p in module.parameters():
            p.requires_grad = flag

    def encode_scene(self, history: ObservationHistory) -> LatentContext:
        """Execute `encode_scene`.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.encode_scene` 功能逻辑。
        - 输入：`history` (ObservationHistory)。
        - 输出：`LatentContext` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        return self.jepa.encode_context(history)

    def imagine_coupled_scenarios(
        self,
        z_t: LatentContext,
        history: ObservationHistory,
        num_scenarios: int = 16,
        ode_steps: int = 4,
    ) -> CoupledScenarios:
        """Execute `imagine_coupled_scenarios`.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.imagine_coupled_scenarios` 功能逻辑。
        - 输入：`z_t` (LatentContext)、`history` (ObservationHistory)、`num_scenarios` (int)、`ode_steps` (int)。
        - 输出：`CoupledScenarios` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        return self.flow.sample(
            z_t=z_t,
            num_scenarios=num_scenarios,
            ode_steps=ode_steps,
            target_hist=history.target_hist,
            target_valid=history.target_valid,
        )

    def query_topology(
        self,
        scenarios: CoupledScenarios,
        query: CurveQuery,
        z_t: Optional[LatentContext] = None,
        history: Optional[ObservationHistory] = None,
    ) -> ClearanceOutput:
        """Execute `query_topology`.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.query_topology` 功能逻辑。
        - 输入：`scenarios` (CoupledScenarios)、`query` (CurveQuery)、`z_t` (Optional[LatentContext])、`history` (Optional[ObservationHistory])。
        - 输出：`ClearanceOutput` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        return self.probe(scenarios.scene_codes, query, z_t=z_t, history=history)

    def generate_candidates(
        self,
        observer_state: torch.Tensor,
        scenarios: CoupledScenarios,
        z_t: Optional[LatentContext] = None,
    ):
        """Execute `generate_candidates`.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.generate_candidates` 功能逻辑。
        - 输入：`observer_state` (torch.Tensor)、`scenarios` (CoupledScenarios)、`z_t` (Optional[LatentContext])。
        - 输出：返回计算结果张量/字典/对象。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        if isinstance(self.candidate_gen, HybridProposalGenerator):
            return self.candidate_gen.generate(observer_state, scenarios, z_t=z_t)
        return self.candidate_gen.generate(observer_state, scenarios)

    @torch.no_grad()
    def plan_strategic_maneuver(
        self,
        history: ObservationHistory,
        num_scenarios: int = 16,
        ode_steps: int = 4,
    ) -> Tuple[StrategicDecision, CoupledScenarios, LatentContext]:
        """Execute `plan_strategic_maneuver`.

        中文说明：
        - 作用：实现 `TopoBeliefWorldModel.plan_strategic_maneuver` 功能逻辑。
        - 输入：`history` (ObservationHistory)、`num_scenarios` (int)、`ode_steps` (int)。
        - 输出：`Tuple[StrategicDecision, CoupledScenarios, LatentContext]` 类型结果。
        - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；在动力学速度/加速度/角速度约束下优化或滚动生成平滑参考跟踪轨迹。
        """
        z_t = self.encode_scene(history)
        scenarios = self.imagine_coupled_scenarios(z_t, history, num_scenarios, ode_steps)
        candidates = self.generate_candidates(history.observer_state, scenarios, z_t=z_t)
        eval_kwargs = dict(
            candidates=candidates,
            scenarios=scenarios,
            probe_fn=self.probe,
            z_t=z_t,
            history=history,
        )
        if getattr(self.planner, "supports_jepa_predictor", False):
            eval_kwargs["jepa_predictor"] = self.jepa.predictor
        decision = self.planner.evaluate(**eval_kwargs)
        decision, _ = self.executor.refine(
            decision=decision,
            history=history,
            scenarios=scenarios,
            probe_fn=self.probe,
            z_t=z_t,
        )
        return decision, scenarios, z_t
