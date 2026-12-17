"""Mutation-resistant unit tests for practical use cases, oracles, and offline benchmarks."""

from __future__ import annotations

import copy
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from unittest import mock

import benchmarks
from benchmarks.bench_use_cases import measure_peak_memory_kb, run_benchmarks
from tiered_context_offloader import (
    ArtifactStore,
    ChecklistItem,
    Message,
    ToolCall,
    estimate_context_tokens,
)
from use_cases import (
    AuditExhibitSpec,
    IncidentServiceSpec,
    MigrationModuleSpec,
    TriageFinding,
    default_audit_exhibits,
    default_incident_services,
    default_migration_modules,
    evaluate_compliance_oracle,
    evaluate_migration_oracle,
    evaluate_triage_oracle,
    prioritize_migration_modules,
    rank_audit_exhibits,
    rank_triage_findings,
    run_all_use_cases,
    run_compliance_audit_session,
    run_incident_log_triage,
    run_multi_file_migration,
)
from use_cases._common import (
    clamp_ratio,
    count_grounded_progress_bullets,
    run_sliding_window_baseline,
    validate_identifier,
    validate_non_empty_str,
    validate_record_sequence,
    validate_relative_path,
    validate_strict_float,
    validate_strict_int,
)
from use_cases.multi_file_migration import FINAL_GATE_TASK

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "PYTHONWARNINGS",
    ):
        env.pop(key, None)
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


class TestIncidentLogTriageUseCase(unittest.TestCase):
    """Verify Stage-1 offload, SHA-256 dedup, needle recovery, and severity ranking."""

    def test_quantitative_outcomes_and_baseline_advantage(self) -> None:
        out = run_incident_log_triage(seed=42)
        m = out["metrics"]
        r = out["result"]

        self.assertEqual(out["slug"], "incident_log_triage")
        self.assertTrue(r["passed"])
        self.assertEqual(m["expected_log_fetches"], 6)
        self.assertEqual(m["stage1_offloads"], 6)
        self.assertEqual(m["unique_artifacts_stored"], 4)
        self.assertEqual(m["deduplicated_payloads"], 2)
        self.assertGreaterEqual(m["stage3_compactions"], 1)
        self.assertTrue(m["progress_history_retained"])
        self.assertGreaterEqual(m["progress_bullets_count"], 1)
        self.assertGreaterEqual(m["grounded_progress_bullets_count"], 1)
        self.assertTrue(m["within_token_budget"])
        self.assertLessEqual(m["tiered_final_tokens"], m["configured_budget_tokens"])
        self.assertGreater(m["baseline_final_tokens"], 100)
        self.assertGreater(m["token_reduction_ratio"], 0.85)
        self.assertTrue(m["tool_pair_integrity_valid"])

        # Independent oracle comparison against fair sliding-window baseline.
        self.assertEqual(m["tiered_recovery_rate"], 1.0)
        self.assertEqual(m["baseline_recovery_rate"], 0.0)
        self.assertEqual(m["recovery_advantage"], 1.0)
        self.assertTrue(m["tiered_objective_retained"])
        self.assertFalse(m["baseline_objective_retained"])

        # Counter-lexicographic severity order verified end-to-end.
        self.assertEqual(
            r["ranked_service_ids"],
            [
                "svc-z-checkout-core",
                "svc-m-ledger-writer",
                "svc-d-fraud-scorer",
                "svc-a-promo-cache",
            ],
        )
        for finding in r["ranked_findings"]:
            self.assertTrue(finding["recovered"])
            self.assertFalse(finding["leaked_inline"])
            self.assertEqual(finding["recovered_value"], finding["expected_value"])
            self.assertIsNotNone(finding["artifact_handle"])
            self.assertTrue(finding["artifact_handle"].startswith("artifact://"))
            self.assertGreater(finding["matched_line"], 3)

    def test_counter_lexicographic_severity_ranking_and_tie_breaker(self) -> None:
        # Deliberately order IDs inverse to severity, plus a severity tie broken by error_rate_pct.
        fixtures = [
            TriageFinding("svc-a-low", 20, 0.5, "K1", "V-111", "V-111", "artifact://0000000000000001", 10, False, True),
            TriageFinding("svc-b-tie-lower-err", 75, 4.0, "K2", "V-222", "V-222", "artifact://0000000000000002", 10, False, True),
            TriageFinding("svc-y-tie-higher-err", 75, 9.5, "K3", "V-333", "V-333", "artifact://0000000000000003", 10, False, True),
            TriageFinding("svc-z-critical", 99, 12.0, "K4", "V-444", "V-444", "artifact://0000000000000004", 10, False, True),
        ]
        ranked = rank_triage_findings(fixtures)
        self.assertEqual(
            [f.service_id for f in ranked],
            ["svc-z-critical", "svc-y-tie-higher-err", "svc-b-tie-lower-err", "svc-a-low"],
        )

    def test_triage_oracle_negative_cases_detect_corruption_and_inline_leaks(self) -> None:
        specs = default_incident_services(seed=7)
        with tempfile.TemporaryDirectory(prefix="tco_test_neg_triage_") as tmp_dir:
            store = ArtifactStore(tmp_dir)
            # Empty store + missing objective -> recovery must fail cleanly.
            msgs = [
                Message(role="system", content="sre"),
                Message(role="user", content="unrelated prompt"),
            ]
            oracle_empty = evaluate_triage_oracle(
                msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            self.assertFalse(oracle_empty["passed"])
            self.assertEqual(oracle_empty["recovery_rate"], 0.0)
            self.assertFalse(oracle_empty["objective_retained"])

            # Inline secret leak must be flagged and rejected by store-backed oracle.
            leaked_spec = specs[0]
            rec = store.put(
                f"line1\n{leaked_spec.correlation_key}={leaked_spec.correlation_value}\nline3",
                tool_name="fetch_container_logs",
            )
            leaked_msgs = [
                Message(
                    role="user",
                    content=(
                        f"INCIDENT-SEV1-CHECKOUT handle={rec.handle} "
                        f"{leaked_spec.correlation_key}={leaked_spec.correlation_value}"
                    ),
                )
            ]
            oracle_leak = evaluate_triage_oracle(
                leaked_msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            leaked_entry = next(
                item for item in oracle_leak["ranked_findings"] if item["service_id"] == leaked_spec.service_id
            )
            self.assertTrue(leaked_entry["leaked_inline"])
            self.assertFalse(leaked_entry["recovered"])
            self.assertFalse(oracle_leak["passed"])

            # Handle-scope enforcement: store populated with ALL real artifacts, yet active_messages
            # omits every artifact:// handle -> oracle MUST NOT cheat via store.list_handles().
            stored_records = []
            for spec in specs:
                stored_records.append(
                    store.put(
                        f"header\n{spec.correlation_key}={spec.correlation_value}\nfooter",
                        tool_name="fetch_container_logs",
                    )
                )
            unreferenced_msgs = [
                Message(role="system", content="sre"),
                Message(role="user", content="INCIDENT-SEV1-CHECKOUT summary with no handles"),
            ]
            oracle_unref = evaluate_triage_oracle(
                unreferenced_msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            self.assertEqual(oracle_unref["recovery_rate"], 0.0)
            self.assertEqual(oracle_unref["needles_recovered"], 0)
            self.assertFalse(oracle_unref["passed"])

            # Partial-handle survival: store has all 4 real artifacts, active_messages keeps ONLY 1 of 4.
            partial_msgs = [
                Message(role="system", content="sre"),
                Message(
                    role="user",
                    content=f"INCIDENT-SEV1-CHECKOUT surviving handle={stored_records[0].handle}",
                ),
            ]
            oracle_partial = evaluate_triage_oracle(
                partial_msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            self.assertEqual(oracle_partial["needles_recovered"], 1)
            self.assertEqual(oracle_partial["recovery_rate"], 0.25)
            self.assertFalse(oracle_partial["passed"])
            recovered_ids = [
                item["service_id"] for item in oracle_partial["ranked_findings"] if item["recovered"]
            ]
            self.assertEqual(recovered_ids, [specs[0].service_id])

            # Checkpoint with generic ungrounded placeholder progress bullet MUST fail oracle.
            placeholder_bullet = "Generic placeholder progress entry unrelated to session"
            handle_lines = "\n".join(f"- {r.handle}" for r in stored_records)
            placeholder_ckpt_msgs = [
                Message(
                    role="user",
                    content=(
                        "[STRUCTURED_STATE_CHECKPOINT cycle=1]\n"
                        "## Original Objective\nINCIDENT-SEV1-CHECKOUT\n"
                        f"## Offloaded Artifact Handles\n{handle_lines}\n"
                        f"## Condensed Progress History\n- {placeholder_bullet}"
                    ),
                    metadata={
                        "is_checkpoint": True,
                        "checkpoint_state": {"progress_bullets": [placeholder_bullet]},
                    },
                )
            ]
            oracle_placeholder = evaluate_triage_oracle(
                placeholder_ckpt_msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            self.assertEqual(oracle_placeholder["progress_bullets_count"], 1)
            self.assertEqual(oracle_placeholder["grounded_progress_bullets_count"], 0)
            self.assertFalse(oracle_placeholder["progress_history_retained"])
            self.assertFalse(oracle_placeholder["passed"])

            # Checkpoint without Condensed Progress History bullets fails oracle.
            empty_ckpt_msgs = [
                Message(
                    role="user",
                    content="[STRUCTURED_STATE_CHECKPOINT cycle=1]\n## Original Objective\nINCIDENT-SEV1-CHECKOUT",
                    metadata={"is_checkpoint": True, "checkpoint_state": {"progress_bullets": []}},
                )
            ]
            oracle_empty_ckpt = evaluate_triage_oracle(
                empty_ckpt_msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            self.assertEqual(oracle_empty_ckpt["progress_bullets_count"], 0)
            self.assertEqual(oracle_empty_ckpt["grounded_progress_bullets_count"], 0)
            self.assertFalse(oracle_empty_ckpt["progress_history_retained"])
            self.assertFalse(oracle_empty_ckpt["passed"])

            # Orphaned tool message fails integrity check.
            orphan_msgs = [
                Message(role="user", content="INCIDENT-SEV1-CHECKOUT"),
                Message(role="tool", tool_call_id="orphan_call", tool_name="logs", content="x"),
            ]
            oracle_orphan = evaluate_triage_oracle(
                orphan_msgs,
                specs,
                expected_objective="INCIDENT-SEV1-CHECKOUT",
                max_context_tokens=1000,
                store=store,
            )
            self.assertFalse(oracle_orphan["tool_pair_integrity_valid"])
            self.assertEqual(oracle_orphan["recovery_rate"], 0.0)
            self.assertFalse(oracle_orphan["passed"])

    def test_short_numeric_correlation_value_does_not_false_positive_on_timestamps(self) -> None:
        services = [
            IncidentServiceSpec(
                service_id="svc-z-short-val",
                severity_score=90,
                error_rate_pct=10.0,
                correlation_key="SHORT_YEAR_TOKEN",
                correlation_value="2026",
                duplicate_polls=1,
                log_lines=40,
            ),
            IncidentServiceSpec(
                service_id="svc-a-peer",
                severity_score=40,
                error_rate_pct=2.0,
                correlation_key="PEER_TRACE_ID",
                correlation_value="PTI-4400-8800",
                duplicate_polls=1,
                log_lines=40,
            ),
        ]
        out = run_incident_log_triage(services=services, seed=42)
        self.assertTrue(out["result"]["passed"])
        finding = next(
            item for item in out["result"]["ranked_findings"] if item["service_id"] == "svc-z-short-val"
        )
        self.assertFalse(finding["leaked_inline"])
        self.assertTrue(finding["recovered"])
        self.assertEqual(finding["recovered_value"], "2026")


class TestMultiFileMigrationUseCase(unittest.TestCase):
    """Verify Stage-2 write-arg eviction, SHA-256 pointers, protected turns, and prioritization."""

    def test_stage2_eviction_sha256_verification_and_baseline_advantage(self) -> None:
        out = run_multi_file_migration(seed=42)
        m = out["metrics"]
        r = out["result"]

        self.assertEqual(out["slug"], "multi_file_migration")
        self.assertTrue(r["passed"])
        self.assertEqual(m["stage1_offloads"], 1)
        self.assertEqual(m["stage2_evictions"], 4)
        self.assertGreater(m["stage2_tokens_saved"], 1500)
        self.assertTrue(m["stage2_absorbed_before_stage3"])
        self.assertIsNotNone(m["first_stage2_eviction_turn"])
        self.assertIsNotNone(m["first_stage3_compaction_turn"])
        self.assertLess(m["first_stage2_eviction_turn"], m["first_stage3_compaction_turn"])
        self.assertEqual(r["first_stage2_eviction_turn"], m["first_stage2_eviction_turn"])
        self.assertEqual(r["first_stage3_compaction_turn"], m["first_stage3_compaction_turn"])
        self.assertTrue(m["protected_recent_preserved"])
        self.assertEqual(m["stage2_sha256_verified_count"], 4)
        self.assertEqual(m["final_context_sha256_verified_count"], 4)
        self.assertGreaterEqual(m["stage3_compactions"], 1)
        self.assertTrue(m["progress_history_retained"])
        self.assertGreaterEqual(m["progress_bullets_count"], 1)
        self.assertGreaterEqual(m["grounded_progress_bullets_count"], 1)
        self.assertTrue(m["within_token_budget"])
        self.assertTrue(m["tool_pair_integrity_valid"])

        # Independent oracle advantage over non-degenerate sliding-window baseline.
        self.assertGreater(m["baseline_final_tokens"], 100)
        self.assertEqual(m["tiered_file_pointer_retention_rate"], 1.0)
        self.assertGreater(m["baseline_file_pointer_retention_rate"], 0.0)
        self.assertLess(m["baseline_file_pointer_retention_rate"], 1.0)
        self.assertGreater(m["file_pointer_advantage"], 0.0)
        self.assertEqual(m["tiered_checklist_retention_rate"], 1.0)
        self.assertGreater(m["baseline_checklist_retention_rate"], 0.0)
        self.assertLess(m["baseline_checklist_retention_rate"], 1.0)
        self.assertGreater(m["checklist_advantage"], 0.0)
        self.assertTrue(m["tiered_regression_recovered"])
        self.assertFalse(m["baseline_regression_recovered"])
        self.assertTrue(m["tiered_objective_retained"])
        self.assertFalse(m["baseline_objective_retained"])

        # Counter-lexicographic priority execution order.
        self.assertEqual(
            r["prioritized_module_ids"],
            [
                "mod-z-auth-session",
                "mod-p-billing-client",
                "mod-h-cache-pool",
                "mod-b-metrics-sink",
            ],
        )
        self.assertEqual(len(r["sha256_verified_paths"]), 4)
        self.assertIsNotNone(r["regression_handle"])
        self.assertTrue(r["regression_handle"].startswith("artifact://"))

    def test_migration_parameter_sweeps_protected_windows_and_module_counts(self) -> None:
        # 4 default modules across all valid protected_recent_turns (1..4).
        for prot in (1, 2, 3, 4):
            with self.subTest(modules=4, protected_recent_turns=prot):
                out = run_multi_file_migration(protected_recent_turns=prot, seed=42)
                m = out["metrics"]
                self.assertTrue(out["result"]["passed"])
                self.assertTrue(m["stage2_absorbed_before_stage3"])
                self.assertLess(m["first_stage2_eviction_turn"], m["first_stage3_compaction_turn"])
                self.assertTrue(m["protected_recent_preserved"])
                self.assertGreaterEqual(m["stage3_compactions"], 1)
                self.assertTrue(m["within_token_budget"])
                self.assertTrue(m["progress_history_retained"])

        # Minimum valid 3-module input across protected_recent_turns (1..3).
        three_mods = default_migration_modules(42)[:3]
        for prot in (1, 2, 3):
            with self.subTest(modules=3, protected_recent_turns=prot):
                out = run_multi_file_migration(
                    modules=three_mods, protected_recent_turns=prot, seed=42
                )
                m = out["metrics"]
                self.assertTrue(out["result"]["passed"])
                self.assertTrue(m["stage2_absorbed_before_stage3"])
                self.assertLess(m["first_stage2_eviction_turn"], m["first_stage3_compaction_turn"])
                self.assertTrue(m["protected_recent_preserved"])
                self.assertGreaterEqual(m["stage3_compactions"], 1)

        # Larger 10-module migration batch.
        tools = (
            ("write_file", "content", "path"),
            ("edit_file", "new_text", "file_path"),
            ("patch_file", "patch", "target_path"),
        )
        ten_mods = [
            MigrationModuleSpec(
                module_id=f"mod-{chr(122 - i)}-{i:02d}",
                relative_path=f"services/batch_mod_{i:02d}.py",
                migration_priority=98 - i * 5,
                tool_name=tools[i % 3][0],
                payload_field=tools[i % 3][1],
                path_field=tools[i % 3][2],
                milestone_label=f"Migrate batch module {i:02d} to async client",
                line_count=44,
            )
            for i in range(10)
        ]
        out10 = run_multi_file_migration(modules=ten_mods, protected_recent_turns=2, seed=42)
        m10 = out10["metrics"]
        self.assertTrue(out10["result"]["passed"])
        self.assertTrue(m10["stage2_absorbed_before_stage3"])
        self.assertLess(m10["first_stage2_eviction_turn"], m10["first_stage3_compaction_turn"])
        self.assertTrue(m10["protected_recent_preserved"])
        self.assertGreaterEqual(m10["stage3_compactions"], 1)
        self.assertEqual(m10["stage2_sha256_verified_count"], 10)
        self.assertEqual(m10["final_context_sha256_verified_count"], 10)
        self.assertGreaterEqual(m10["grounded_progress_bullets_count"], 1)

        # High line_count + maximum protected_recent_turns=4 regressions (dynamic extra checks).
        for n_mod, lc in ((4, 120), (6, 120), (5, 110)):
            with self.subTest(modules=n_mod, protected_recent_turns=4, line_count=lc):
                heavy_mods = [
                    MigrationModuleSpec(
                        module_id=f"mod-{chr(122 - i)}-{i:02d}",
                        relative_path=f"services/heavy_mod_{i:02d}.py",
                        migration_priority=96 - i * 6,
                        tool_name=tools[i % 3][0],
                        payload_field=tools[i % 3][1],
                        path_field=tools[i % 3][2],
                        milestone_label=f"Migrate heavy module {i:02d} to async client",
                        line_count=lc,
                    )
                    for i in range(n_mod)
                ]
                out_heavy = run_multi_file_migration(
                    modules=heavy_mods, protected_recent_turns=4, seed=42
                )
                mh = out_heavy["metrics"]
                self.assertTrue(out_heavy["result"]["passed"])
                self.assertTrue(mh["stage2_absorbed_before_stage3"])
                self.assertLess(mh["first_stage2_eviction_turn"], mh["first_stage3_compaction_turn"])
                self.assertTrue(mh["protected_recent_preserved"])
                self.assertGreaterEqual(mh["stage3_compactions"], 1)
                self.assertTrue(mh["within_token_budget"])
                self.assertTrue(mh["progress_history_retained"])
                self.assertGreaterEqual(mh["grounded_progress_bullets_count"], 1)

    def test_migration_bracketed_relative_paths_retained(self) -> None:
        for variant, paths in (
            (
                "file_brackets",
                ["services/auth[v2].py", "services/bill[v2].py", "services/cache[v2].py"],
            ),
            (
                "dir_brackets",
                ["services/[v2]/auth.py", "services/[v2]/bill.py", "services/[v2]/cache.py"],
            ),
        ):
            with self.subTest(variant=variant):
                mods = [
                    MigrationModuleSpec(
                        "mod-z-1", paths[0], 95, "write_file", "content", "path", "Migrate auth"
                    ),
                    MigrationModuleSpec(
                        "mod-m-2", paths[1], 75, "edit_file", "new_text", "file_path", "Migrate bill"
                    ),
                    MigrationModuleSpec(
                        "mod-a-3", paths[2], 55, "patch_file", "patch", "target_path", "Migrate cache"
                    ),
                ]
                out = run_multi_file_migration(modules=mods, seed=42)
                self.assertTrue(out["result"]["passed"])
                self.assertEqual(out["metrics"]["tiered_file_pointer_retention_rate"], 1.0)
                self.assertEqual(out["result"]["retained_file_paths"], sorted(paths))
                self.assertEqual(out["metrics"]["final_context_sha256_verified_count"], 3)

    def test_counter_lexicographic_module_prioritization(self) -> None:
        modules = [
            MigrationModuleSpec("mod-a-low", "pkg/a.py", 15, "write_file", "content", "path", "Task A"),
            MigrationModuleSpec("mod-m-mid", "pkg/m.py", 55, "edit_file", "new_text", "file_path", "Task M"),
            MigrationModuleSpec("mod-z-top", "pkg/z.py", 92, "patch_file", "patch", "target_path", "Task Z"),
        ]
        ordered = prioritize_migration_modules(modules)
        self.assertEqual([m.module_id for m in ordered], ["mod-z-top", "mod-m-mid", "mod-a-low"])

    def test_migration_oracle_negative_cases_detect_bad_hash_and_checklist_mismatch(self) -> None:
        modules = prioritize_migration_modules(default_migration_modules(seed=42))
        bad_hashes = {m.relative_path: "0000000000000000" for m in modules}
        checklist = [ChecklistItem(task=m.milestone_label, completed=True) for m in modules]
        msgs = [
            Message(role="user", content="MIGRATION-ASYNC-2026"),
            Message(
                role="assistant",
                content=f"- [ ] {modules[0].milestone_label}",
                tool_calls=[
                    ToolCall(
                        call_id="c1",
                        name="write_file",
                        arguments={
                            "path": modules[0].relative_path,
                            "content": (
                                f'[EVICTED_WRITE_ARG path="{modules[0].relative_path}" '
                                'field="content" bytes=500 lines=20 sha256=aaaaaaaaaaaaaaaa]'
                            ),
                        },
                    )
                ],
            ),
            Message(role="tool", tool_call_id="c1", tool_name="write_file", content="ok"),
        ]
        oracle = evaluate_migration_oracle(
            msgs,
            modules,
            bad_hashes,
            checklist,
            expected_objective="MIGRATION-ASYNC-2026",
            regression_key="REGRESSION_CASE_ID",
            regression_value="REG-9999-9999",
            max_context_tokens=2000,
            evicted_pointers_observed={},
            store=None,
        )
        self.assertFalse(oracle["passed"])
        self.assertEqual(oracle["sha256_verified_count"], 0)
        self.assertEqual(oracle["checklist_retention_rate"], 0.0)
        self.assertFalse(oracle["regression_recovered"])

        # Handle-scope enforcement + non-dict checkpoint_state + partial handle + placeholder stub
        # + pre-compaction SHA-256 cache must never mask final-context digest loss.
        with tempfile.TemporaryDirectory(prefix="tco_test_neg_mig_") as tmp_dir:
            store = ArtifactStore(tmp_dir)
            other_rec = store.put(
                "PASSED test_alpha\nPASSED test_beta\nPASSED test_gamma",
                tool_name="run_verification_check",
            )
            reg_rec = store.put(
                "PASSED test_a\nFAILED REGRESSION_CASE_ID=REG-9999-9999\nPASSED test_z",
                tool_name="run_integration_tests",
            )
            corrupted_ckpt_msgs = [
                Message(
                    role="user",
                    content="[STRUCTURED_STATE_CHECKPOINT cycle=1]\n## Original Objective\nMIGRATION-ASYNC-2026",
                    metadata={"is_checkpoint": True, "checkpoint_state": "corrupted"},
                )
            ]
            oracle_corrupt = evaluate_migration_oracle(
                corrupted_ckpt_msgs,
                modules,
                bad_hashes,
                checklist,
                expected_objective="MIGRATION-ASYNC-2026",
                regression_key="REGRESSION_CASE_ID",
                regression_value="REG-9999-9999",
                max_context_tokens=2000,
                evicted_pointers_observed={},
                store=store,
            )
            self.assertFalse(oracle_corrupt["regression_recovered"])
            self.assertEqual(oracle_corrupt["progress_bullets_count"], 0)
            self.assertEqual(oracle_corrupt["grounded_progress_bullets_count"], 0)
            self.assertFalse(oracle_corrupt["progress_history_retained"])
            self.assertFalse(oracle_corrupt["passed"])

            # Partial-handle survival: active_messages keeps unrelated handle while omitting reg_rec.
            partial_mig_msgs = [
                Message(
                    role="user",
                    content=f"MIGRATION-ASYNC-2026 unrelated handle={other_rec.handle}",
                )
            ]
            oracle_partial_mig = evaluate_migration_oracle(
                partial_mig_msgs,
                modules,
                bad_hashes,
                checklist,
                expected_objective="MIGRATION-ASYNC-2026",
                regression_key="REGRESSION_CASE_ID",
                regression_value="REG-9999-9999",
                max_context_tokens=2000,
                store=store,
            )
            self.assertFalse(oracle_partial_mig["regression_recovered"])
            self.assertIsNone(oracle_partial_mig["regression_recovered_value"])
            self.assertIsNone(oracle_partial_mig["regression_handle"])
            self.assertFalse(oracle_partial_mig["passed"])

            # Pre-compaction evicted_pointers_observed cache MUST NOT mask missing SHA-256 digests
            # in final active_messages, and ungrounded placeholder bullets MUST fail oracle.
            good_hashes = {m.relative_path: f"{idx:016x}" for idx, m in enumerate(modules, start=1)}
            stale_cache = {m.relative_path: ("content", good_hashes[m.relative_path]) for m in modules}
            ck_lines = "\n".join(f"- [x] {m.milestone_label}" for m in modules)
            no_sha_ptrs = "\n".join(f"- {m.relative_path} [modified via write_file]" for m in modules)
            grounded_bullet = f"Turn 2: tool=run_integration_tests | handles={reg_rec.handle}"
            no_sha_ckpt = [
                Message(
                    role="user",
                    content=(
                        "[STRUCTURED_STATE_CHECKPOINT cycle=1]\n"
                        "## Original Objective\nMIGRATION-ASYNC-2026\n"
                        f"## Active Plan Checklist\n{ck_lines}\n"
                        f"## Offloaded Artifact Handles\n- {reg_rec.handle}\n"
                        f"## Workspace File Pointers\n{no_sha_ptrs}\n"
                        f"## Condensed Progress History\n- {grounded_bullet}"
                    ),
                    metadata={
                        "is_checkpoint": True,
                        "checkpoint_state": {"progress_bullets": [grounded_bullet]},
                    },
                )
            ]
            oracle_no_sha = evaluate_migration_oracle(
                no_sha_ckpt,
                modules,
                good_hashes,
                checklist,
                expected_objective="MIGRATION-ASYNC-2026",
                regression_key="REGRESSION_CASE_ID",
                regression_value="REG-9999-9999",
                max_context_tokens=2000,
                evicted_pointers_observed=stale_cache,
                store=store,
            )
            self.assertEqual(oracle_no_sha["sha256_verified_count"], 0)
            self.assertEqual(oracle_no_sha["final_context_sha256_verified_count"], 0)
            self.assertFalse(oracle_no_sha["passed"])

            placeholder_bullet = "Generic placeholder progress entry unrelated to session"
            sha_ptrs = "\n".join(
                f"- {m.relative_path} [bytes=1024, sha256={good_hashes[m.relative_path]}]"
                for m in modules
            )
            placeholder_mig_ckpt = [
                Message(
                    role="user",
                    content=(
                        "[STRUCTURED_STATE_CHECKPOINT cycle=1]\n"
                        "## Original Objective\nMIGRATION-ASYNC-2026\n"
                        f"## Active Plan Checklist\n{ck_lines}\n"
                        f"## Offloaded Artifact Handles\n- {reg_rec.handle}\n"
                        f"## Workspace File Pointers\n{sha_ptrs}\n"
                        f"## Condensed Progress History\n- {placeholder_bullet}"
                    ),
                    metadata={
                        "is_checkpoint": True,
                        "checkpoint_state": {"progress_bullets": [placeholder_bullet]},
                    },
                )
            ]
            oracle_placeholder_mig = evaluate_migration_oracle(
                placeholder_mig_ckpt,
                modules,
                good_hashes,
                checklist,
                expected_objective="MIGRATION-ASYNC-2026",
                regression_key="REGRESSION_CASE_ID",
                regression_value="REG-9999-9999",
                max_context_tokens=2000,
                store=store,
            )
            self.assertEqual(oracle_placeholder_mig["progress_bullets_count"], 1)
            self.assertEqual(oracle_placeholder_mig["grounded_progress_bullets_count"], 0)
            self.assertFalse(oracle_placeholder_mig["progress_history_retained"])
            self.assertFalse(oracle_placeholder_mig["passed"])


class TestComplianceAuditSessionUseCase(unittest.TestCase):
    """Verify multi-cycle Stage-3 compaction, goal/checklist fidelity, and risk ranking."""

    def test_multi_cycle_compaction_and_baseline_advantage(self) -> None:
        out = run_compliance_audit_session(seed=42)
        m = out["metrics"]
        r = out["result"]

        self.assertEqual(out["slug"], "compliance_audit_session")
        self.assertTrue(r["passed"])
        self.assertEqual(m["stage1_offloads"], 4)
        self.assertGreaterEqual(m["stage2_evictions"], 3)
        self.assertGreaterEqual(m["stage3_compactions"], 3)
        self.assertGreaterEqual(m["compaction_cycle"], 3)
        self.assertTrue(m["progress_history_retained"])
        self.assertGreaterEqual(m["progress_bullets_count"], 1)
        self.assertGreaterEqual(m["grounded_progress_bullets_count"], 1)
        self.assertTrue(m["exhibit_source_hints_retained"])
        self.assertEqual(m["exhibit_source_hints_count"], 4)
        self.assertEqual(m["handles_retained_ratio"], 1.0)
        self.assertTrue(m["within_token_budget"])
        self.assertGreater(m["baseline_final_tokens"], 100)
        self.assertTrue(m["tool_pair_integrity_valid"])
        self.assertGreater(m["token_reduction_ratio"], 0.85)

        # Independent oracle advantage over sliding-window baseline.
        self.assertEqual(m["tiered_clause_recovery_rate"], 1.0)
        self.assertEqual(m["baseline_clause_recovery_rate"], 0.0)
        self.assertEqual(m["clause_recovery_advantage"], 1.0)
        self.assertEqual(m["tiered_checklist_accuracy"], 1.0)
        self.assertLess(m["baseline_checklist_accuracy"], 1.0)
        self.assertGreater(m["checklist_retention_advantage"], 0.0)
        self.assertTrue(m["tiered_objective_retained"])
        self.assertFalse(m["baseline_objective_retained"])

        # Counter-lexicographic risk order and exact open vs. cleared split.
        self.assertEqual(
            r["ranked_exhibit_ids"],
            [
                "EXH-Z9-SUBPROCESSOR",
                "EXH-R4-BREACH-SLA",
                "EXH-K2-ENCRYPTION",
                "EXH-B1-RETENTION",
            ],
        )
        self.assertEqual(r["open_exception_ids"], ["EXH-Z9-SUBPROCESSOR", "EXH-R4-BREACH-SLA"])
        self.assertEqual(r["cleared_control_ids"], ["EXH-K2-ENCRYPTION", "EXH-B1-RETENTION"])

    def test_counter_lexicographic_exhibit_risk_ranking(self) -> None:
        exhibits = [
            AuditExhibitSpec("EXH-A1", "Domain A", 30, "CLAUSE_AAA", "AAA-100", True, "Item A"),
            AuditExhibitSpec("EXH-M5", "Domain M", 70, "CLAUSE_MMM", "MMM-200", False, "Item M"),
            AuditExhibitSpec("EXH-Z9", "Domain Z", 95, "CLAUSE_ZZZ", "ZZZ-300", False, "Item Z"),
        ]
        ranked = rank_audit_exhibits(exhibits)
        self.assertEqual([e.exhibit_id for e in ranked], ["EXH-Z9", "EXH-M5", "EXH-A1"])

    def test_compliance_oracle_negative_cases_detect_under_compaction_and_wrong_status(self) -> None:
        specs = default_audit_exhibits(seed=42)
        checklist = [ChecklistItem(task=s.checklist_item, completed=s.control_cleared) for s in specs]
        with tempfile.TemporaryDirectory(prefix="tco_test_neg_audit_") as tmp_dir:
            store = ArtifactStore(tmp_dir)
            # Inverted cleared status + insufficient compaction cycles must fail oracle.
            inverted_lines = "\n".join(
                f"- [{' ' if s.control_cleared else 'x'}] {s.checklist_item}" for s in specs
            )
            msgs = [
                Message(role="user", content="AUDIT-SOC2-2026-VENDOR-X\n" + inverted_lines),
            ]
            oracle = evaluate_compliance_oracle(
                msgs,
                specs,
                checklist,
                expected_objective="AUDIT-SOC2-2026-VENDOR-X",
                max_context_tokens=1200,
                min_compaction_cycles=3,
                observed_compaction_cycle=1,
                store=store,
            )
            self.assertFalse(oracle["passed"])
            self.assertFalse(oracle["met_cycle_target"])
            self.assertEqual(oracle["checklist_accuracy"], 0.0)
            self.assertEqual(oracle["clause_recovery_rate"], 0.0)

            # Handle-scope enforcement + non-dict checkpoint_state: store populated with all
            # real exhibit clauses while active_messages omits every artifact:// handle.
            stored_exhibits = []
            for spec in specs:
                stored_exhibits.append(
                    store.put(
                        f"SECTION DPA-3.1 {spec.clause_key}={spec.clause_code} status=OK",
                        tool_name="fetch_contract_exhibit",
                        source_hint=f"exhibits/{spec.exhibit_id}.txt",
                    )
                )
            corrupt_msgs = [
                Message(
                    role="user",
                    content="[STRUCTURED_STATE_CHECKPOINT cycle=3]\n## Original Objective\nAUDIT-SOC2-2026-VENDOR-X",
                    metadata={"is_checkpoint": True, "checkpoint_state": "corrupted"},
                )
            ]
            oracle_corrupt = evaluate_compliance_oracle(
                corrupt_msgs,
                specs,
                checklist,
                expected_objective="AUDIT-SOC2-2026-VENDOR-X",
                max_context_tokens=1200,
                min_compaction_cycles=3,
                observed_compaction_cycle=3,
                store=store,
            )
            self.assertEqual(oracle_corrupt["clause_recovery_rate"], 0.0)
            self.assertEqual(oracle_corrupt["clause_recovered_count"], 0)
            self.assertEqual(oracle_corrupt["progress_bullets_count"], 0)
            self.assertEqual(oracle_corrupt["grounded_progress_bullets_count"], 0)
            self.assertFalse(oracle_corrupt["progress_history_retained"])
            self.assertFalse(oracle_corrupt["exhibit_source_hints_retained"])
            self.assertFalse(oracle_corrupt["passed"])

            # Partial-handle survival: active_messages keeps ONLY 1 of 4 exhibit handles.
            valid_ck_lines = "\n".join(
                f"- [{'x' if s.control_cleared else ' '}] {s.checklist_item}" for s in specs
            )
            partial_audit_msgs = [
                Message(
                    role="user",
                    content=(
                        f"AUDIT-SOC2-2026-VENDOR-X\n{valid_ck_lines}\n"
                        f"handle={stored_exhibits[0].handle}"
                    ),
                )
            ]
            oracle_partial_audit = evaluate_compliance_oracle(
                partial_audit_msgs,
                specs,
                checklist,
                expected_objective="AUDIT-SOC2-2026-VENDOR-X",
                max_context_tokens=1200,
                min_compaction_cycles=3,
                observed_compaction_cycle=3,
                store=store,
            )
            self.assertEqual(oracle_partial_audit["clause_recovered_count"], 1)
            self.assertEqual(oracle_partial_audit["clause_recovery_rate"], 0.25)
            self.assertEqual(oracle_partial_audit["handles_retained_ratio"], 0.25)
            self.assertFalse(oracle_partial_audit["passed"])
            rec_exhs = [
                item["exhibit_id"]
                for item in oracle_partial_audit["ranked_findings"]
                if item["recovered"]
            ]
            self.assertEqual(rec_exhs, [specs[0].exhibit_id])

            # Ungrounded placeholder progress bullet fails compliance oracle even with valid handles/hints.
            placeholder_bullet = "Generic placeholder progress entry unrelated to session"
            hinted_handle_lines = "\n".join(
                f"- {rec.handle} (tool=fetch_contract_exhibit lines=44 hint=exhibits/{spec.exhibit_id}.txt)"
                for rec, spec in zip(stored_exhibits, specs)
            )
            placeholder_audit_ckpt = [
                Message(
                    role="user",
                    content=(
                        "[STRUCTURED_STATE_CHECKPOINT cycle=3]\n"
                        "## Original Objective\nAUDIT-SOC2-2026-VENDOR-X\n"
                        f"## Active Plan Checklist\n{valid_ck_lines}\n"
                        f"## Offloaded Artifact Handles\n{hinted_handle_lines}\n"
                        f"## Condensed Progress History\n- {placeholder_bullet}"
                    ),
                    metadata={
                        "is_checkpoint": True,
                        "checkpoint_state": {"progress_bullets": [placeholder_bullet]},
                    },
                )
            ]
            oracle_placeholder_audit = evaluate_compliance_oracle(
                placeholder_audit_ckpt,
                specs,
                checklist,
                expected_objective="AUDIT-SOC2-2026-VENDOR-X",
                max_context_tokens=1200,
                min_compaction_cycles=3,
                observed_compaction_cycle=3,
                store=store,
            )
            self.assertEqual(oracle_placeholder_audit["progress_bullets_count"], 1)
            self.assertEqual(oracle_placeholder_audit["grounded_progress_bullets_count"], 0)
            self.assertFalse(oracle_placeholder_audit["progress_history_retained"])
            self.assertTrue(oracle_placeholder_audit["exhibit_source_hints_retained"])
            self.assertFalse(oracle_placeholder_audit["passed"])

            # Missing exhibits/<exhibit_id>.txt source hints fails compliance oracle.
            grounded_audit_bullet = (
                f"Turn 2: tool=fetch_contract_exhibit | Checked {specs[0].exhibit_id}"
            )
            unhinted_handle_lines = "\n".join(
                f"- {rec.handle} (tool=fetch_contract_exhibit lines=44)"
                for rec in stored_exhibits
            )
            unhinted_audit_ckpt = [
                Message(
                    role="user",
                    content=(
                        "[STRUCTURED_STATE_CHECKPOINT cycle=3]\n"
                        "## Original Objective\nAUDIT-SOC2-2026-VENDOR-X\n"
                        f"## Active Plan Checklist\n{valid_ck_lines}\n"
                        f"## Offloaded Artifact Handles\n{unhinted_handle_lines}\n"
                        f"## Condensed Progress History\n- {grounded_audit_bullet}"
                    ),
                    metadata={
                        "is_checkpoint": True,
                        "checkpoint_state": {"progress_bullets": [grounded_audit_bullet]},
                    },
                )
            ]
            oracle_unhinted = evaluate_compliance_oracle(
                unhinted_audit_ckpt,
                specs,
                checklist,
                expected_objective="AUDIT-SOC2-2026-VENDOR-X",
                max_context_tokens=1200,
                min_compaction_cycles=3,
                observed_compaction_cycle=3,
                store=store,
            )
            self.assertEqual(oracle_unhinted["exhibit_source_hints_count"], 0)
            self.assertFalse(oracle_unhinted["exhibit_source_hints_retained"])
            self.assertTrue(oracle_unhinted["progress_history_retained"])
            self.assertFalse(oracle_unhinted["passed"])

    def test_multi_seed_consistency_across_all_use_cases(self) -> None:
        for seed in (1, 7, 42, 99):
            with self.subTest(seed=seed):
                bundle = run_all_use_cases(seed=seed)
                self.assertEqual(len(bundle["use_cases"]), 3)
                for entry in bundle["use_cases"]:
                    self.assertTrue(entry["result"]["passed"], f"{entry['slug']} failed for seed={seed}")
                    self.assertTrue(entry["metrics"]["within_token_budget"])
                    self.assertTrue(entry["metrics"]["tool_pair_integrity_valid"])


class TestValidationIsolationAndStoreEdgeCases(unittest.TestCase):
    """Exhaustive boundary validation, defensive copying, non-aliasing, and store edge checks."""

    def test_validators_reject_invalid_types_and_bounds(self) -> None:
        # Strict int rejects bool, float, None, str, and out-of-range.
        for bad_int in (True, False, 1.5, None, "42", 0, -5):
            with self.assertRaises(ValueError):
                validate_strict_int(bad_int, "count", min_value=1)

        # Strict float rejects bool, NaN, Inf, -Inf, None, and bounds.
        for bad_float in (True, False, float("nan"), float("inf"), float("-inf"), None, "0.5", -0.1):
            with self.assertRaises(ValueError):
                validate_strict_float(bad_float, "ratio", min_value=0.0, max_value=1.0)

        self.assertEqual(clamp_ratio(-0.2), 0.0)
        self.assertEqual(clamp_ratio(1.8), 1.0)
        self.assertEqual(clamp_ratio(0.45), 0.45)

        # Non-empty str & identifiers reject None, whitespace, traversal, and single-line control chars.
        for bad_str in (None, "", "   ", 123):
            with self.assertRaises(ValueError):
                validate_non_empty_str(bad_str, "field")
        for bad_single_line in (
            "line1\nline2",
            "line1\rline2",
            "tab\there",
            "ctrl\x07char",
            "next\x85line",
            "line\u2028sep",
            "para\u2029sep",
            "trail\u2028",
        ):
            with self.assertRaises(ValueError):
                validate_non_empty_str(bad_single_line, "field", single_line=True)

        # Grounded progress bullet checker rejects generic stubs and accepts session-grounded bullets.
        self.assertEqual(
            count_grounded_progress_bullets(
                ["Generic placeholder progress entry unrelated to session"],
                ["svc-z-checkout-core", "fetch_container_logs"],
            ),
            0,
        )
        self.assertEqual(
            count_grounded_progress_bullets(
                ["Turn 2: tool=fetch_container_logs | Pulling logs for svc-z-checkout-core"],
                ["svc-z-checkout-core", "fetch_container_logs"],
            ),
            1,
        )

        for bad_id in (None, "", "bad id", "../escape", "a/b", "a\\b", "!invalid", "ok-id\n"):
            with self.assertRaises(ValueError):
                validate_identifier(bad_id, "id")

        # Relative path rejects traversal, absolute, drive letters, backslashes, quotes, spaces, control chars.
        for bad_path in (
            None,
            "",
            "/etc/passwd",
            "../secret.py",
            "pkg/../../secret.py",
            "C:/windows/win.ini",
            "pkg\\module.py",
            "pkg//module.py",
            "pkg/./module.py",
            "pkg/bad\x00.py",
            'services/bad"quote.py',
            "services/bad'quote.py",
            "services/bad\nline.py",
            "services/bad space.py",
        ):
            with self.assertRaises(ValueError):
                validate_relative_path(bad_path, "relative_path")

        # Sequence validator rejects None, Mapping, str, bytes, bytearray, empty.
        for bad_seq in (None, {}, {"a": 1}, "abc", b"abc", bytearray(b"abc"), [], ()):
            with self.assertRaises(ValueError):
                validate_record_sequence(bad_seq, "records", min_len=1)

    def test_use_case_and_benchmark_api_validation(self) -> None:
        # Bool, negative, zero, NaN, Inf rejections on public entrypoints.
        for bad_seed in (True, False, -1, 1.5, None):
            with self.assertRaises(ValueError):
                run_incident_log_triage(seed=bad_seed)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_multi_file_migration(seed=bad_seed)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_compliance_audit_session(seed=bad_seed)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_benchmarks(runs=2, seed=bad_seed)  # type: ignore[arg-type]

        for bad_runs in (True, False, 0, -3, 2.5, None):
            with self.assertRaises(ValueError):
                run_benchmarks(runs=bad_runs, seed=42)  # type: ignore[arg-type]

        for bad_budget in (True, False, 0, -100, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                run_incident_log_triage(max_context_tokens=bad_budget)  # type: ignore[arg-type]

        for bad_ratio in (True, False, 0.0, -0.5, float("nan"), float("inf"), 1.5):
            with self.assertRaises(ValueError):
                run_multi_file_migration(stage2_trigger_ratio=bad_ratio)  # type: ignore[arg-type]

        # Reject mapping/str/bytes/empty collections for record inputs.
        for bad_items in ({}, {"service_id": "x"}, "svc-a", b"svc-a", []):
            with self.assertRaises(ValueError):
                run_incident_log_triage(services=bad_items)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_multi_file_migration(modules=bad_items)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run_compliance_audit_session(exhibits=bad_items)  # type: ignore[arg-type]

        # Duplicate service_id / module_id / exhibit_id rejected.
        svc = default_incident_services(seed=1)[0]
        with self.assertRaises(ValueError):
            run_incident_log_triage(services=[svc, svc])

        mod = default_migration_modules(seed=1)[0]
        with self.assertRaises(ValueError):
            run_multi_file_migration(modules=[mod, mod, mod])

        exh = default_audit_exhibits(seed=1)[0]
        with self.assertRaises(ValueError):
            run_compliance_audit_session(exhibits=[exh, exh, exh])

        # Non-bool control_cleared rejected (kills accidental truthy coercion).
        with self.assertRaises(ValueError):
            AuditExhibitSpec("EXH-X1", "Security", 50, "CLAUSE_KEY", "VAL-123", 1, "Check item")  # type: ignore[arg-type]

        # Path traversal, quotes, and embedded newlines rejected on domain specs.
        with self.assertRaises(ValueError):
            MigrationModuleSpec("mod-x", "../outside.py", 50, "write_file", "content", "path", "Milestone")
        with self.assertRaises(ValueError):
            MigrationModuleSpec("mod-x", 'services/bad"quote.py', 50, "write_file", "content", "path", "Milestone")
        with self.assertRaises(ValueError):
            MigrationModuleSpec("mod-x", "services/ok.py", 50, "write_file", "content", "path", "Line1\nLine2")
        with self.assertRaises(ValueError):
            AuditExhibitSpec("EXH-X1", "Sec\nDomain", 50, "CLAUSE_KEY", "VAL-123", True, "Check item")
        with self.assertRaises(ValueError):
            AuditExhibitSpec("EXH-X1", "Security", 50, "CLAUSE_KEY", "VAL-123", True, "Check\nItem")

        # Unicode line separators (NEL / LS / PS) rejected in single-line spec fields.
        for sep in ("\x85", "\u2028", "\u2029"):
            with self.assertRaises(ValueError):
                MigrationModuleSpec(
                    "mod-x", "services/ok.py", 50, "write_file", "content", "path", f"Line1{sep}Line2"
                )
            with self.assertRaises(ValueError):
                AuditExhibitSpec(
                    "EXH-X1", "Security", 50, "CLAUSE_KEY", "VAL-123", True, f"Check{sep}Item"
                )

        # Mixed-type unknown mapping keys raise ValueError (never TypeError).
        with self.assertRaises(ValueError):
            run_incident_log_triage(services=[{123: "a", "extra": "b"}, {123: "c", "extra": "d"}])
        with self.assertRaises(ValueError):
            run_multi_file_migration(
                modules=[{123: "a", "extra": "b"}, {123: "c", "extra": "d"}, {123: "e", "extra": "f"}]
            )
        with self.assertRaises(ValueError):
            run_compliance_audit_session(
                exhibits=[{123: "a", "extra": "b"}, {123: "c", "extra": "d"}, {123: "e", "extra": "f"}]
            )

        # Milestone colliding with FINAL_GATE_TASK (exact or normalized) raises ValueError.
        for colliding_label in (FINAL_GATE_TASK, f"  {FINAL_GATE_TASK.upper()}  "):
            colliding_mods = [
                MigrationModuleSpec(
                    "mod-z-1", "services/a.py", 95, "write_file", "content", "path", colliding_label
                ),
                MigrationModuleSpec(
                    "mod-m-2", "services/b.py", 75, "edit_file", "new_text", "file_path", "Task B"
                ),
                MigrationModuleSpec(
                    "mod-a-3", "services/c.py", 55, "patch_file", "patch", "target_path", "Task C"
                ),
            ]
            with self.assertRaises(ValueError):
                run_multi_file_migration(modules=colliding_mods, seed=42)

        # Invalid store argument raises ValueError consistently across all three oracles.
        with self.assertRaises(ValueError):
            evaluate_triage_oracle(
                [Message(role="user", content="OBJ")],
                default_incident_services(42),
                expected_objective="OBJ",
                max_context_tokens=1000,
                store="not_a_store",  # type: ignore[arg-type]
            )
        mig_mods = default_migration_modules(42)
        with self.assertRaises(ValueError):
            evaluate_migration_oracle(
                [Message(role="user", content="OBJ")],
                mig_mods,
                {m.relative_path: "0" * 16 for m in mig_mods},
                [ChecklistItem(task="T", completed=True)],
                expected_objective="OBJ",
                regression_key="REG_KEY",
                regression_value="REG-100",
                max_context_tokens=1000,
                store="not_a_store",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            evaluate_compliance_oracle(
                [Message(role="user", content="OBJ")],
                default_audit_exhibits(42),
                [ChecklistItem(task="T", completed=True)],
                expected_objective="OBJ",
                max_context_tokens=1000,
                min_compaction_cycles=1,
                observed_compaction_cycle=1,
                store="not_a_store",  # type: ignore[arg-type]
            )

        # TriageFinding & rank_triage_findings reject NaN, Inf, bool, and None with ValueError.
        for bad_err_rate in (float("nan"), float("inf"), float("-inf"), True, None):
            with self.assertRaises(ValueError):
                TriageFinding(
                    "svc-a", 50, bad_err_rate, "KEY_A", "VAL-100", None, None, None, False, False  # type: ignore[arg-type]
                )
        for bad_sev in (True, False, None, 0, 101, 50.5):
            with self.assertRaises(ValueError):
                TriageFinding(
                    "svc-a", bad_sev, 1.0, "KEY_A", "VAL-100", None, None, None, False, False  # type: ignore[arg-type]
                )
        with self.assertRaises(ValueError):
            TriageFinding(None, 50, 1.0, "KEY_A", "VAL-100", None, None, None, False, False)  # type: ignore[arg-type]

        # Bypassed TriageFinding with NaN/None also rejected cleanly by rank_triage_findings.
        bypassed_nan = object.__new__(TriageFinding)
        object.__setattr__(bypassed_nan, "service_id", "svc-nan")
        object.__setattr__(bypassed_nan, "severity_score", 50)
        object.__setattr__(bypassed_nan, "error_rate_pct", float("nan"))
        with self.assertRaises(ValueError):
            rank_triage_findings([bypassed_nan])

        bypassed_none = object.__new__(TriageFinding)
        object.__setattr__(bypassed_none, "service_id", None)
        object.__setattr__(bypassed_none, "severity_score", 50)
        object.__setattr__(bypassed_none, "error_rate_pct", 1.0)
        with self.assertRaises(ValueError):
            rank_triage_findings([bypassed_none])

    def test_defensive_copying_output_non_aliasing_and_zero_temp_leaks(self) -> None:
        caller_services = [
            {
                "service_id": "svc-z-alpha",
                "severity_score": 90,
                "error_rate_pct": 12.0,
                "correlation_key": "ALPHA_TRACE_ID",
                "correlation_value": "ATI-1001-2002",
                "duplicate_polls": 2,
                "log_lines": 40,
            },
            {
                "service_id": "svc-a-beta",
                "severity_score": 30,
                "error_rate_pct": 1.0,
                "correlation_key": "BETA_TRACE_ID",
                "correlation_value": "BTI-3003-4004",
                "duplicate_polls": 1,
                "log_lines": 40,
            },
        ]
        snapshot = copy.deepcopy(caller_services)

        # Hermetic per-test isolated temp root prevents concurrent-process flakes.
        with tempfile.TemporaryDirectory(prefix="tco_test_isolated_tmp_") as isolated_root:
            with mock.patch.object(tempfile, "tempdir", isolated_root):
                out1 = run_incident_log_triage(services=caller_services, seed=42)
                self.assertEqual(caller_services, snapshot, "Caller input was mutated")

                # Mutate returned output and confirm second call is completely independent.
                out1["metrics"]["raw_tokens"] = -999
                out1["result"]["ranked_service_ids"].append("corrupted")
                out2 = run_incident_log_triage(services=caller_services, seed=42)
                self.assertGreater(out2["metrics"]["raw_tokens"], 0)
                self.assertEqual(out2["result"]["ranked_service_ids"], ["svc-z-alpha", "svc-a-beta"])

                # Run full use-case suite and benchmarks and verify zero leaked temp directories.
                all_out = run_all_use_cases(seed=42)
                _bench_out = run_benchmarks(runs=2, seed=42)

            self.assertEqual(
                list(Path(isolated_root).iterdir()),
                [],
                "Leaked temporary artifact directory inside isolated temp root",
            )

            serialized = json.dumps(all_out)
            self.assertNotIn(isolated_root, serialized)
            self.assertNotIn("tco_uc_", serialized)

    def test_sliding_window_baseline_preserves_integrity_and_budget(self) -> None:
        sys_msg = Message(role="system", content="System instructions.")
        turns = [
            [
                Message(role="user", content="ORIGINAL_OBJECTIVE_MARKER"),
                Message(
                    role="assistant",
                    content="Turn 1 probe",
                    tool_calls=[ToolCall(call_id="c1", name="probe", arguments={"n": 1})],
                ),
                Message(
                    role="tool",
                    tool_call_id="c1",
                    tool_name="probe",
                    content="\n".join(f"log line {i} payload data" for i in range(1, 50)),
                ),
            ],
            [
                Message(
                    role="assistant",
                    content="Turn 2 check " + ("detail " * 60),
                    tool_calls=[ToolCall(call_id="c2", name="probe", arguments={"n": 2})],
                ),
                Message(role="tool", tool_call_id="c2", tool_name="probe", content="status=ok step=2"),
            ],
            [
                Message(
                    role="assistant",
                    content="Turn 3 check " + ("detail " * 60),
                    tool_calls=[ToolCall(call_id="c3", name="probe", arguments={"n": 3})],
                ),
                Message(role="tool", tool_call_id="c3", tool_name="probe", content="status=ok step=3"),
            ],
        ]
        res = run_sliding_window_baseline(
            sys_msg, turns, max_context_tokens=220, tool_clip_token_threshold=80
        )
        sys_only_tokens = estimate_context_tokens([sys_msg])
        self.assertTrue(res["tool_pair_integrity_valid"])
        self.assertTrue(res["within_token_budget"])
        self.assertGreaterEqual(res["clipped_outputs"], 1)
        self.assertGreaterEqual(res["dropped_units"], 1)
        # Baseline must retain recent turns rather than collapsing to empty system-only context.
        self.assertGreater(len(res["messages"]), 1)
        self.assertGreater(res["final_tokens"], sys_only_tokens)
        retained_text = "\n".join(m.content for m in res["messages"])
        self.assertIn("status=ok step=3", retained_text)

        # Single-line giant tool payload (no newlines) must still clip and stay within budget.
        giant_single_line = "X" * 8000
        single_line_turns = [
            [
                Message(
                    role="assistant",
                    content="Fetching minified JSON blob",
                    tool_calls=[ToolCall(call_id="c_giant", name="http_get", arguments={"path": "/blob"})],
                ),
                Message(
                    role="tool",
                    tool_call_id="c_giant",
                    tool_name="http_get",
                    content=giant_single_line,
                ),
            ]
        ]
        res_single = run_sliding_window_baseline(
            sys_msg, single_line_turns, max_context_tokens=220, tool_clip_token_threshold=80
        )
        self.assertTrue(res_single["tool_pair_integrity_valid"])
        self.assertTrue(res_single["within_token_budget"])
        self.assertGreaterEqual(res_single["clipped_outputs"], 1)
        self.assertGreater(len(res_single["messages"]), 1)

    def test_artifact_store_grep_zero_max_matches_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tco_test_grep0_") as tmp_dir:
            store = ArtifactStore(tmp_dir)
            rec = store.put("alpha\nNEEDLE=123\nomega", tool_name="dump")
            self.assertEqual(store.grep_artifacts("NEEDLE=", handle=rec.handle, max_matches=0), [])
            with self.assertRaises(KeyError):
                store.grep_artifacts(
                    "NEEDLE=", handle="artifact://0000000000000000", max_matches=0
                )

    def test_artifact_store_grep_enforces_handle_scope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tco_test_grep_scope_") as tmp_dir:
            store = ArtifactStore(tmp_dir)
            rec_a = store.put("alpha\nUNRELATED_LOG=000\nomega", tool_name="fetch_container_logs")
            rec_b = store.put("alpha\nTARGET_NEEDLE=VAL-9876\nomega", tool_name="fetch_container_logs")
            self.assertEqual(store.grep_artifacts(r"\bTARGET_NEEDLE=", handle=rec_a.handle), [])
            matches_b = store.grep_artifacts(r"\bTARGET_NEEDLE=", handle=rec_b.handle)
            self.assertEqual(len(matches_b), 1)
            self.assertEqual(matches_b[0].handle, rec_b.handle)


class TestBenchmarksTracemallocAndCLIDeterminism(unittest.TestCase):
    """Verify caller-safe tracemalloc watermark, schema, PYTHONHASHSEED determinism, and CLIs."""

    def test_caller_safe_tracemalloc_watermark(self) -> None:
        started_here = not tracemalloc.is_tracing()
        if started_here:
            tracemalloc.start()
        try:
            transient = bytearray(2 * 1024 * 1024)
            transient_peak = tracemalloc.get_traced_memory()[1]
            del transient
            gc.collect()
            live_caller_buffer = bytearray(512 * 1024)

            bench = run_benchmarks(runs=2, seed=42)

            # 1. Must NOT stop caller's tracemalloc session.
            self.assertTrue(tracemalloc.is_tracing())
            # 2. Must NOT reset caller's high-water peak.
            self.assertGreaterEqual(tracemalloc.get_traced_memory()[1], transient_peak)
            # Keep live_caller_buffer referenced until assertions complete.
            self.assertEqual(len(live_caller_buffer), 512 * 1024)

            # 3. Every benchmark entry must report local allocation strictly in (0, 500) KiB
            #    and explicitly tag retained_delta_fallback mode when caller tracemalloc is active.
            self.assertEqual(len(bench["benchmarks"]), 3)
            for entry in bench["benchmarks"]:
                self.assertEqual(entry["memory_measurement_mode"], "retained_delta_fallback")
                self.assertEqual(
                    entry["baseline"]["memory_measurement_mode"], "retained_delta_fallback"
                )
                self.assertGreater(entry["peak_memory_kb"], 0.0)
                self.assertLess(entry["peak_memory_kb"], 500.0)
                self.assertGreater(entry["baseline"]["peak_memory_kb"], 0.0)
                self.assertLess(entry["baseline"]["peak_memory_kb"], 500.0)
                for field in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec"):
                    self.assertTrue(math.isfinite(entry[field]))
                    self.assertGreater(entry[field], 0.0)
                    self.assertTrue(math.isfinite(entry["baseline"][field]))
                    self.assertGreater(entry["baseline"][field], 0.0)
                self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
                self.assertGreaterEqual(entry["baseline"]["p95_ms"], entry["baseline"]["p50_ms"])
        finally:
            if started_here and tracemalloc.is_tracing():
                tracemalloc.stop()

    def test_measure_peak_memory_leaves_untraced_caller_stopped(self) -> None:
        if tracemalloc.is_tracing():
            self.fail("Expected tracemalloc to be inactive outside watermark test")
        val, kb = measure_peak_memory_kb(lambda: {"data": [f"item-{i}" for i in range(400)]})
        self.assertEqual(len(val["data"]), 400)
        self.assertFalse(tracemalloc.is_tracing())
        self.assertGreater(kb, 0.0)
        self.assertLess(kb, 500.0)

        # Transient allocation freed before fn() returns MUST be captured in traced_peak mode.
        buf_len, transient_kb = measure_peak_memory_kb(lambda: len(bytearray(1024 * 1024)))
        self.assertEqual(buf_len, 1024 * 1024)
        self.assertFalse(tracemalloc.is_tracing())
        self.assertGreaterEqual(transient_kb, 900.0)

        # Benchmark runner reports traced_peak mode cleanly when invoked untraced.
        untraced_bench = run_benchmarks(runs=1, seed=42)
        self.assertFalse(tracemalloc.is_tracing())
        for entry in untraced_bench["benchmarks"]:
            self.assertEqual(entry["memory_measurement_mode"], "traced_peak")
            self.assertEqual(entry["baseline"]["memory_measurement_mode"], "traced_peak")

    def test_pythonhashseed_determinism_and_cli_json_contracts(self) -> None:
        # 0. Package-level lazy re-exports preserve benchmarks public API without runpy warnings.
        self.assertIs(benchmarks.run_benchmarks, run_benchmarks)
        self.assertIs(benchmarks.measure_peak_memory_kb, measure_peak_memory_kb)
        with self.assertRaises(AttributeError):
            _ = getattr(benchmarks, "nonexistent_benchmark_symbol")

        # 1. tiered_context_offloader --json passes cleanly under -W error with empty stderr.
        c1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "tiered_context_offloader",
                "--turns",
                "36",
                "--budget-ratio",
                "0.20",
                "--json",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_env(hash_seed="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(c1.returncode, 0, msg=c1.stderr)
        self.assertEqual(c1.stderr, "")
        parsed_core = json.loads(c1.stdout)
        self.assertTrue(parsed_core["passed"])

        # 2. use_cases --json must be byte-for-byte identical across PYTHONHASHSEED with -W error.
        p1 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_env(hash_seed="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_clean_env(hash_seed="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p1.returncode, 0, msg=p1.stderr)
        self.assertEqual(p2.returncode, 0, msg=p2.stderr)
        self.assertEqual(p1.stderr, "")
        self.assertEqual(p2.stderr, "")
        self.assertEqual(p1.stdout, p2.stdout)

        parsed_uc = json.loads(p1.stdout)
        self.assertEqual(
            [u["slug"] for u in parsed_uc["use_cases"]],
            ["incident_log_triage", "multi_file_migration", "compliance_audit_session"],
        )

        # 3. benchmarks.bench_use_cases --json and --help exit 0 with empty stderr under -W error.
        b_help = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--help"],
            cwd=str(REPO_ROOT),
            env=_clean_env(hash_seed="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(b_help.returncode, 0, msg=b_help.stderr)
        self.assertEqual(b_help.stderr, "")

        b1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_env(hash_seed="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        b2 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            env=_clean_env(hash_seed="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(b1.returncode, 0, msg=b1.stderr)
        self.assertEqual(b2.returncode, 0, msg=b2.stderr)
        self.assertEqual(b1.stderr, "")
        self.assertEqual(b2.stderr, "")
        parsed_b1 = json.loads(b1.stdout)
        parsed_b2 = json.loads(b2.stdout)
        self.assertEqual(len(parsed_b1["benchmarks"]), 3)
        self.assertEqual(
            [item["quality_metrics"] for item in parsed_b1["benchmarks"]],
            [item["quality_metrics"] for item in parsed_b2["benchmarks"]],
        )

        # 4. Invalid CLI arguments exit cleanly with code 2 and no uncaught tracebacks.
        for bad_cmd in (
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--runs", "-1"],
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--runs", "1001"],
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--seed", "-1"],
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--seed", "-1"],
            [sys.executable, "-B", "-W", "error", "-m", "tiered_context_offloader", "--turns", "5"],
            [sys.executable, "-B", "-W", "error", "-m", "tiered_context_offloader", "--budget-ratio", "2.0"],
            [sys.executable, "-B", "-W", "error", "-m", "tiered_context_offloader", "--budget-ratio", "nan"],
            [sys.executable, "-B", "-W", "error", "-m", "tiered_context_offloader", "--protected-turns", "-1"],
            [sys.executable, "-B", "-W", "error", "-m", "tiered_context_offloader", "--seed", "-1"],
        ):
            res = subprocess.run(
                bad_cmd,
                cwd=str(REPO_ROOT),
                env=_clean_env(hash_seed="42"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(res.returncode, 2, f"Expected exit code 2 for {bad_cmd}: {res.stderr}")
            self.assertNotIn("Traceback", res.stderr, f"Unexpected traceback for {bad_cmd}")
            self.assertNotIn("RuntimeWarning", res.stderr, f"Unexpected RuntimeWarning for {bad_cmd}")


if __name__ == "__main__":
    unittest.main()
