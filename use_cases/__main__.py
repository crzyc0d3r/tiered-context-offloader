"""CLI entry point for ``python -m use_cases``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import run_all_use_cases
from ._common import validate_strict_int


def _format_human_report(payload: dict[str, Any]) -> str:
    divider = "=" * 78
    subdiv = "-" * 78
    lines: list[str] = [
        divider,
        "TIERED CONTEXT OFFLOADER - PRACTICAL USE CASES",
        divider,
    ]
    for entry in payload["use_cases"]:
        metrics = entry["metrics"]
        result = entry["result"]
        status = "PASS" if result.get("passed") else "FAIL"
        lines.extend(
            [
                f"[{status}] {entry['title']} ({entry['slug']})",
                f"  Summary : {entry['summary']}",
                f"  Tokens  : {metrics['raw_tokens']:,} raw -> "
                f"{metrics['tiered_final_tokens']:,} active "
                f"({metrics['token_reduction_ratio'] * 100:.1f}% reduction, "
                f"budget={metrics['configured_budget_tokens']:,})",
                f"  Stages  : S1={metrics['stage1_offloads']} offloads, "
                f"S2={metrics.get('stage2_evictions', 0)} evictions, "
                f"S3={metrics['stage3_compactions']} compactions",
                subdiv,
            ]
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical real-world use cases for tiered_context_offloader.",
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
        validated_seed = validate_strict_int(args.seed, "seed", min_value=0)
    except ValueError as exc:
        parser.error(str(exc))

    payload = run_all_use_cases(seed=validated_seed)
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_report(payload))

    all_passed = all(bool(item["result"].get("passed")) for item in payload["use_cases"])
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
