"""Offline benchmark harness for tiered_context_offloader practical use cases."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "measure_peak_memory_kb",
    "run_benchmarks",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = import_module(".bench_use_cases", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
