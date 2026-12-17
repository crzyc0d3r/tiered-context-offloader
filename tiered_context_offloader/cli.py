"""Command-line interface for running the 30+ turn progressive compression simulation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import sys
from typing import Sequence

from .evals import EvalReport, run_evaluation
from .llm_adapter import build_default_summarizer


def format_eval_report(report: EvalReport, summarizer_name: str) -> str:
    """Render a human-readable summary of per-stage savings, needle recovery, and goal retention."""
    divider = "=" * 78
    subdiv = "-" * 78
    lines: list[str] = [
        divider,
        "TIERED CONTEXT OFFLOADER - 3-STAGE PROGRESSIVE COMPRESSION EVALUATION",
        divider,
        f"Summarizer Backend       : {summarizer_name}",
        f"Simulated Agent Turns    : {report.total_turns} turns ({report.raw_message_count} raw -> {report.final_message_count} active messages)",
        f"Raw Uncompressed Context : {report.raw_uncompressed_tokens:,} tokens",
        f"Configured Token Budget  : {report.configured_budget_tokens:,} tokens ({report.budget_ratio * 100:.1f}% of raw)",
        f"Final Active Context     : {report.final_compressed_tokens:,} tokens "
        f"({'WITHIN BUDGET' if report.within_token_budget else 'OVER BUDGET'})",
        f"Net Footprint Reduction  : {report.total_tokens_saved:,} tokens ({report.compression_savings_ratio * 100:.1f}% reduction)",
        "",
        subdiv,
        "PER-STAGE COMPRESSION & OFFLOADING METRICS",
        subdiv,
        f"  Stage 1 | Tool-Result Offload       : {report.stage1_offloads:>3} payloads offloaded | {report.stage1_tokens_saved:>7,} tokens saved",
        f"  Stage 2 | Historical Write Eviction : {report.stage2_evictions:>3} write-args evicted | {report.stage2_tokens_saved:>7,} tokens saved",
        f"  Stage 3 | Boundary-Safe Compaction  : {report.stage3_compactions:>3} compaction cycles  | {report.stage3_tokens_saved:>7,} tokens saved "
        f"({report.stage3_units_summarized} turns folded)",
        f"  Stage Ordering Guard                : Stage 2 absorbed pressure before Stage 3 = {report.stage2_absorbed_before_stage3}",
        "",
        subdiv,
        "NEEDLE-IN-THE-HAYSTACK ARTIFACT RECOVERY (HANDLE GREP + LINE-RANGE READ)",
        subdiv,
    ]

    for outcome in report.needle_outcomes:
        status = "PASS" if outcome.recovered else "FAIL"
        handle_str = outcome.matched_handle or "<missing>"
        line_str = f"L{outcome.matched_line}" if outcome.matched_line is not None else "L?"
        lines.append(
            f"  [{status}] {outcome.needle_id} {outcome.key:<24} -> {outcome.recovered_value or '<none>':<22} "
            f"({handle_str} @ {line_str})"
        )

    lines.extend(
        [
            f"  Needle Recovery Accuracy : {report.needles_recovered}/{report.needles_total} "
            f"({report.needle_recovery_accuracy * 100:.1f}%)",
            "",
            subdiv,
            "MULTI-CYCLE GOAL RETENTION & BOUNDARY INTEGRITY",
            subdiv,
            f"  Original Objective Retained : {'PASS' if report.objective_retained else 'FAIL'}",
            f"  Active Checklist Retained   : {'PASS' if report.checklist_retained else 'FAIL'}",
            f"  Artifact Handles Retained   : {report.retained_handles_count}/{report.expected_handles_count} "
            f"({report.handles_retained_ratio * 100:.1f}%)",
            f"  Tool-Call/Result Integrity  : {'PASS (0 orphaned pairs)' if report.tool_pair_integrity_valid else 'FAIL'}",
            divider,
            f"OVERALL VERDICT: {'PASS' if report.passed else 'FAIL'}",
            divider,
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiered_context_offloader",
        description=(
            "Simulate a 30+ turn tool-heavy agent trajectory under three-stage "
            "progressive context compression, needle-in-the-haystack recovery, "
            "and multi-cycle goal-drift verification."
        ),
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=42,
        help="Number of agent interaction turns to simulate (default: 42, min: 18).",
    )
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=0.16,
        help="Target active context budget as a fraction of raw trajectory tokens (default: 0.16).",
    )
    parser.add_argument(
        "--protected-turns",
        type=int,
        default=3,
        help="Number of recent atomic turns protected from Stage-2 eviction and initial Stage-3 compaction (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed for synthetic log generation (default: 42).",
    )
    parser.add_argument(
        "--store-dir",
        type=str,
        default=None,
        help="Optional directory to persist offloaded artifact files (uses temporary directory by default).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit evaluation report as formatted JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.protected_turns < 0:
        parser.error(f"--protected-turns must be >= 0, got {args.protected_turns}")
    if args.seed < 0:
        parser.error(f"--seed must be >= 0, got {args.seed}")
    if not math.isfinite(args.budget_ratio):
        parser.error(f"--budget-ratio must be finite, got {args.budget_ratio!r}")

    summarizer = build_default_summarizer()
    try:
        report = run_evaluation(
            num_turns=args.turns,
            budget_ratio=args.budget_ratio,
            protected_recent_turns=args.protected_turns,
            seed=args.seed,
            store_dir=args.store_dir,
            summarizer=summarizer,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.as_json:
        payload = asdict(report)
        payload["summarizer_backend"] = type(summarizer).__name__
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_eval_report(report, summarizer_name=type(summarizer).__name__))

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
