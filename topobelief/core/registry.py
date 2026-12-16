"""Module registry enabling Hydra/OmegaConf config-driven component swapping.

面向 Hydra DictConfig 的 11 类模块化组件注册表（编码器、流模型、探针、规划器、执行器等）。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Type

try:
    from omegaconf import DictConfig, OmegaConf

    HAS_OMEGACONF = True
except ImportError:  # pragma: no cover
    HAS_OMEGACONF = False


class Registry:
    """Lightweight name-to-class registry supporting OmegaConf/Hydra DictConfig resolution.

    中文说明：
    - 作用：`Registry` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`register`、`get`、`build`、`list_registered`。
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._registry: Dict[str, Type[Any]] = {}

    def register(self, name: Optional[str] = None) -> Callable[[Type[Any]], Type[Any]]:
        """Execute `register`.

        中文说明：
        - 作用：实现 `Registry.register` 功能逻辑。
        - 输入：`name` (Optional[str])。
        - 输出：`Callable[[Type[Any]], Type[Any]]` 类型结果。
        - 计算方法：从组件注册表中按名称索引目标类并用 Hydra 配置完成实例化。
        """
        def decorator(cls: Type[Any]) -> Type[Any]:
            key = name if name is not None else cls.__name__
            if key in self._registry:
                raise KeyError(f"Duplicate registration '{key}' in registry '{self.name}'.")
            self._registry[key] = cls
            return cls

        return decorator

    def get(self, name: str) -> Type[Any]:
        """Execute `get`.

        中文说明：
        - 作用：实现 `Registry.get` 功能逻辑。
        - 输入：`name` (str)。
        - 输出：`Type[Any]` 类型结果。
        - 计算方法：从组件注册表中按名称索引目标类并用 Hydra 配置完成实例化。
        """
        if name not in self._registry:
            available = ", ".join(sorted(self._registry.keys()))
            raise KeyError(
                f"Unknown component '{name}' in registry '{self.name}'. "
                f"Available: [{available}]"
            )
        return self._registry[name]

    def build(self, cfg: Mapping[str, Any], **extra_kwargs: Any) -> Any:
        """Instantiate a registered class from a dict or Hydra DictConfig with a `name` key.

                        Resolves OmegaConf interpolations and converts nested ListConfig/DictConfig into
                        native Python containers so downstream PyTorch constructors never hit struct errors.

        中文说明：
        - 作用：实现 `Registry.build` 功能逻辑。
        - 输入：`cfg` (Mapping[str, Any])、`**extra_kwargs`。
        - 输出：`Any` 类型结果。
        - 计算方法：从组件注册表中按名称索引目标类并用 Hydra 配置完成实例化。
        """
        if HAS_OMEGACONF and isinstance(cfg, DictConfig):
            cfg_dict = OmegaConf.to_container(cfg, resolve=True)
            assert isinstance(cfg_dict, dict)
        else:
            cfg_dict = dict(cfg)

        comp_name = cfg_dict.pop("name")
        cfg_dict.update(extra_kwargs)
        cls = self.get(comp_name)
        return cls(**cfg_dict)

    def list_registered(self) -> list[str]:
        """Execute `list_registered`.

        中文说明：
        - 作用：实现 `Registry.list_registered` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`list[str]` 类型结果。
        - 计算方法：从组件注册表中按名称索引目标类并用 Hydra 配置完成实例化。
        """
        return sorted(self._registry.keys())


SCENE_ENCODER_REGISTRY = Registry("scene_encoder")
LATENT_PREDICTOR_REGISTRY = Registry("latent_predictor")
JEPA_LOSS_REGISTRY = Registry("jepa_loss")

PRIVILEGED_TEACHER_REGISTRY = Registry("privileged_teacher")
VELOCITY_FIELD_REGISTRY = Registry("velocity_field")
FLOW_MODEL_REGISTRY = Registry("flow_model")

ANCHOR_SELECTOR_REGISTRY = Registry("anchor_selector")
CLEARANCE_PROBE_REGISTRY = Registry("clearance_probe")

PLANNER_REGISTRY = Registry("planner")
ACTION_EXPERT_REGISTRY = Registry("action_expert")
EXECUTOR_REGISTRY = Registry("executor")
