"""Smoke test ensuring scripts/benchmark_modules.py passes all 8 module benchmarks cleanly.

端到端调用 scripts/benchmark_modules.py 验证 8 大模块全部通过的集成测试。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


def test_per_module_benchmark_suite_passes() -> None:
    """Execute `test_per_module_benchmark_suite_passes`.

    中文：回归单元测试，验证 `test_per_module_benchmark_suite_passes` 对应的模块契约与数值/逻辑正确性。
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
