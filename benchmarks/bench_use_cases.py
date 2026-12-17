"""Honest offline benchmarks comparing tiered context offloading against sliding-window truncation.

Run via:
    python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
from typing import Any, TypeVar

from use_cases import (
    compliance_audit_session,
    incident_log_triage,
    multi_file_migration,
)
from use_cases._common import validate_strict_int

T = TypeVar("T")


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a non-empty ascending sequence."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_values[lo])
    weight = rank - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def _measure_peak_memory_with_mode(fn: Callable[[], T]) -> tuple[T, float, str]:
    """Measure local memory allocation in KiB and report which measurement mode was used.

    - ``traced_peak``: when ``tracemalloc`` is inactive at entry, starts tracing
      around ``fn()``, records true peak traced bytes (including transient buffers
      freed before return), and stops tracing cleanly in ``finally``.
    - ``retained_delta_fallback``: when ``tracemalloc`` is already active in the
      caller, preserves caller state without calling ``reset_peak()`` or ``stop()``,
      returning a conservative post-return retained-delta lower bound from filtered
      before/after snapshots while keeping the returned result alive.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        gc.collect()
        tracemalloc.start()
        try:
            result = fn()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return result, round(peak_bytes / 1024.0, 2), "traced_peak"

    tm_filter = (tracemalloc.Filter(False, tracemalloc.__file__),)
    snap_before = tracemalloc.take_snapshot().filter_traces(tm_filter)
    cur_before, _ = tracemalloc.get_traced_memory()
    result = fn()
    cur_after, _ = tracemalloc.get_traced_memory()
    snap_after = tracemalloc.take_snapshot().filter_traces(tm_filter)
    diffs = snap_after.compare_to(snap_before, "lineno")
    positive_diff_bytes = sum(stat.size_diff for stat in diffs if stat.size_diff > 0)
    live_delta_bytes = max(0, cur_after - cur_before)
    local_bytes = max(positive_diff_bytes, live_delta_bytes)
    return result, round(local_bytes / 1024.0, 2), "retained_delta_fallback"


def measure_peak_memory_kb(fn: Callable[[], T]) -> tuple[T, float]:
    """Measure local memory allocation in KiB without disturbing caller tracemalloc state.

    When ``tracemalloc`` is inactive at entry (``traced_peak`` mode), captures the
    true peak traced bytes around ``fn()`` (including transient allocations freed
    before return) and stops tracing cleanly in ``finally``.
    When ``tracemalloc`` is already active in the caller (``retained_delta_fallback``
    mode), never calls ``tracemalloc.reset_peak()`` or ``tracemalloc.stop()``; instead
    computes a caller-safe post-return retained-delta lower bound from filtered
    before/after snapshots while keeping the returned result alive.
    """
    result, peak_kb, _mode = _measure_peak_memory_with_mode(fn)
    return result, peak_kb


def _summarize_samples(
    samples_ms: Sequence[float],
    *,
    peak_memory_kb: float,
    memory_measurement_mode: str,
) -> dict[str, Any]:
    sorted_ms = sorted(samples_ms)
    mean_ms = sum(sorted_ms) / len(sorted_ms)
    p50_ms = _percentile(sorted_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(sorted_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": peak_memory_kb,
        "memory_measurement_mode": memory_measurement_mode,
    }


def _time_callable(fn: Callable[[], Any], runs: int) -> dict[str, Any]:
    """Execute ``fn`` for ``runs`` timed iterations and one memory-profiled pass."""
    # Single warm-up pass so module-level regex caches are steady before timing.
    _ = fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(elapsed_ms, 1e-6))

    _profiled_result, peak_memory_kb, memory_mode = _measure_peak_memory_with_mode(fn)
    return _summarize_samples(
        samples_ms,
        peak_memory_kb=peak_memory_kb,
        memory_measurement_mode=memory_mode,
    )


def _time_tiered_in_dir(fn_with_dir: Callable[[Path], Any], runs: int) -> dict[str, Any]:
    """Time disk-backed tiered runs with TemporaryDirectory create/cleanup factored outside perf_counter.

    Each iteration receives its own fresh, empty pre-created subdirectory so genuine
    ArtifactStore disk writes, SHA-256 deduplication, compression passes, and handle-scoped
    retrieval all execute inside the timed window while OS temp-directory teardown stays outside.
    """
    with tempfile.TemporaryDirectory(prefix="tco_uc_bench_") as bench_root:
        root_path = Path(bench_root)
        warmup_dir = root_path / "warmup"
        warmup_dir.mkdir()
        _ = fn_with_dir(warmup_dir)

        run_dirs: list[Path] = []
        for idx in range(runs):
            run_dir = root_path / f"run_{idx:04d}"
            run_dir.mkdir()
            run_dirs.append(run_dir)

        samples_ms: list[float] = []
        for run_dir in run_dirs:
            t0 = time.perf_counter()
            _ = fn_with_dir(run_dir)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            samples_ms.append(max(elapsed_ms, 1e-6))

        mem_dir = root_path / "mem"
        mem_dir.mkdir()
        _profiled_result, peak_memory_kb, memory_mode = _measure_peak_memory_with_mode(
            lambda: fn_with_dir(mem_dir)
        )

    return _summarize_samples(
        samples_ms,
        peak_memory_kb=peak_memory_kb,
        memory_measurement_mode=memory_mode,
    )


def run_benchmarks(*, runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Run offline wall-clock, memory, and quality benchmarks across all use cases."""
    validated_runs = validate_strict_int(runs, "runs", min_value=1, max_value=1000)
    validated_seed = validate_strict_int(seed, "seed", min_value=0)

    specs = (
        incident_log_triage.build_benchmark_spec(seed=validated_seed),
        multi_file_migration.build_benchmark_spec(seed=validated_seed),
        compliance_audit_session.build_benchmark_spec(seed=validated_seed),
    )

    entries: list[dict[str, Any]] = []
    for spec in specs:
        run_tiered_in_dir = spec.get("run_tiered_in_dir")
        if callable(run_tiered_in_dir):
            tiered_perf = _time_tiered_in_dir(run_tiered_in_dir, validated_runs)
        else:
            tiered_perf = _time_callable(spec["run_tiered"], validated_runs)
        baseline_perf = _time_callable(spec["run_baseline"], validated_runs)
        entries.append(
            {
                "slug": spec["slug"],
                "runs": validated_runs,
                "mean_ms": tiered_perf["mean_ms"],
                "p50_ms": tiered_perf["p50_ms"],
                "p95_ms": tiered_perf["p95_ms"],
                "ops_per_sec": tiered_perf["ops_per_sec"],
                "peak_memory_kb": tiered_perf["peak_memory_kb"],
                "memory_measurement_mode": tiered_perf["memory_measurement_mode"],
                "quality_metrics": dict(spec["quality_metrics"]),
                "baseline": {
                    "name": spec["baseline_name"],
                    "mean_ms": baseline_perf["mean_ms"],
                    "p50_ms": baseline_perf["p50_ms"],
                    "p95_ms": baseline_perf["p95_ms"],
                    "ops_per_sec": baseline_perf["ops_per_sec"],
                    "peak_memory_kb": baseline_perf["peak_memory_kb"],
                    "memory_measurement_mode": baseline_perf["memory_measurement_mode"],
                },
            }
        )

    return {"benchmarks": entries}


def _format_human_table(payload: dict[str, Any]) -> str:
    divider = "=" * 96
    lines = [
        divider,
        "TIERED CONTEXT OFFLOADER - OFFLINE USE-CASE BENCHMARKS",
        divider,
        f"{'Use Case':<26} {'Mean ms':>9} {'P50 ms':>9} {'P95 ms':>9} "
        f"{'Ops/s':>9} {'Peak KiB':>10} {'Base ms':>9}",
        "-" * 96,
    ]
    for item in payload["benchmarks"]:
        base = item["baseline"]
        lines.append(
            f"{item['slug']:<26} "
            f"{item['mean_ms']:>9.3f} "
            f"{item['p50_ms']:>9.3f} "
            f"{item['p95_ms']:>9.3f} "
            f"{item['ops_per_sec']:>9.1f} "
            f"{item['peak_memory_kb']:>10.2f} "
            f"{base['mean_ms']:>9.3f}"
        )
    lines.append(divider)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline timing, memory, and quality benchmarks for all use cases.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of timed iterations per use case (default: 20, range: 1-1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Non-negative integer seed for deterministic fixtures (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validated_runs = validate_strict_int(args.runs, "runs", min_value=1, max_value=1000)
        validated_seed = validate_strict_int(args.seed, "seed", min_value=0)
    except ValueError as exc:
        parser.error(str(exc))

    payload = run_benchmarks(runs=validated_runs, seed=validated_seed)
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_table(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
