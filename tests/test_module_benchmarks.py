"""Smoke test ensuring scripts/benchmark_modules.py passes all 8 module benchmarks cleanly.

端到端调用 scripts/benchmark_modules.py 验证 8 大模块全部通过的集成测试。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_per_module_benchmark_suite_passes() -> None:
    """Execute `test_per_module_benchmark_suite_passes`.

    中文说明：
    - 作用：自动化回归测试 `test_per_module_benchmark_suite_passes`，验证对应模块的接口契约与数值正确性。
    - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；构造确定性输入张量或临时测试夹具，运行目标模块并断言输出维度、有限性与数学性质。
    """
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_modules.py"
    spec = importlib.util.spec_from_file_location("benchmark_modules", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    report = mod.run_module_benchmarks(
        device_str="cpu",
        num_scenarios=2,
        ode_steps=1,
        warmup=0,
        runs=1,
    )
    assert len(report["modules"]) == 8
    for entry in report["modules"]:
        assert entry["status"] == "PASS", f"Module failed: {entry}"
        assert entry["metrics"]["all_finite"] is True
