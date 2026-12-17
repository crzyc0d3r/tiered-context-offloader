"""Unit tests verifying stage ordering, needle recovery, goal-drift guards, and adapters."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

from tiered_context_offloader.cli import main as cli_main
from tiered_context_offloader.compressor import (
    ChecklistItem,
    CompressorConfig,
    EVICTED_ARG_PREFIX,
    Message,
    TieredContextCompressor,
    ToolCall,
    estimate_context_tokens,
    extract_checklist_items_from_message,
    verify_tool_call_integrity,
)
from tiered_context_offloader.evals import run_evaluation
from tiered_context_offloader.llm_adapter import (
    AnthropicSummarizer,
    DeterministicExtractiveSummarizer,
    OpenAISummarizer,
    TurnDigestInput,
    build_default_summarizer,
)
from tiered_context_offloader.offload_store import (
    ArtifactStore,
    extract_artifact_handles,
)


def _make_oversized_log(secret_line: str, total_lines: int = 90) -> str:
    midpoint = total_lines // 2
    lines: list[str] = []
    for idx in range(1, total_lines + 1):
        if idx == midpoint:
            lines.append(secret_line)
        else:
            lines.append(
                f"2026-04-02T09:15:{idx % 60:02d}Z INFO [shard-worker] "
                f"frame_seq={5000 + idx} ack_quorum=3/3 latency_ms={10 + (idx % 35)}"
            )
    return "\n".join(lines)


class TestArtifactStore(unittest.TestCase):
    """Tests for content-addressed artifact storage, grep search, and line-range reads."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="tco_test_store_")
        self.store = ArtifactStore(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_content_addressed_deduplication_and_disk_reload(self) -> None:
        payload = "\n".join(f"line-{i}: alpha beta gamma" for i in range(1, 51))
        rec1 = self.store.put(payload, tool_name="read_logs", call_id="c1", source_hint="node-a")
        rec2 = self.store.put(payload, tool_name="read_logs", call_id="c2", source_hint="node-b")

        self.assertEqual(rec1.handle, rec2.handle)
        self.assertEqual(rec1.sha256, rec2.sha256)
        self.assertTrue(Path(rec1.blob_path).is_file())

        # Reloading store from disk preserves records and verbatim payloads.
        reloaded = ArtifactStore(self._tmp.name)
        self.assertIn(rec1.handle, reloaded.list_handles())
        self.assertEqual(reloaded.read_raw(rec1.handle), payload)

    def test_read_artifact_line_ranges_and_clamping(self) -> None:
        payload = "\n".join(f"row-{i}" for i in range(1, 21))
        rec = self.store.put(payload, tool_name="dump")

        self.assertEqual(self.store.read_artifact(rec.handle, 5, 7), "row-5\nrow-6\nrow-7")
        self.assertEqual(self.store.read_artifact(rec.handle, -3, 2), "row-1\nrow-2")
        self.assertEqual(self.store.read_artifact(rec.handle, 19, 99), "row-19\nrow-20")
        self.assertEqual(self.store.read_artifact(rec.handle, 30, 40), "")

        numbered = self.store.read_artifact(rec.handle, 9, 10, include_line_numbers=True)
        self.assertIn(" 9 | row-9", numbered)
        self.assertIn("10 | row-10", numbered)

    def test_grep_artifacts_global_and_handle_scoped(self) -> None:
        rec_a = self.store.put("alpha\nSECRET_KEY=K99-FIRST\nomega", tool_name="t1")
        rec_b = self.store.put("intro\nSECRET_KEY=M77-SECOND\noutro", tool_name="t2")

        all_hits = self.store.grep_artifacts(r"SECRET_KEY=[A-Z0-9-]+")
        self.assertEqual(len(all_hits), 2)

        scoped_hits = self.store.grep_artifacts(
            r"secret_key=",
            handle=rec_b.handle,
            ignore_case=True,
            context_lines=1,
        )
        self.assertEqual(len(scoped_hits), 1)
        self.assertEqual(scoped_hits[0].handle, rec_b.handle)
        self.assertEqual(scoped_hits[0].line_number, 2)
        self.assertEqual(scoped_hits[0].context_before, ("intro",))
        self.assertEqual(scoped_hits[0].context_after, ("outro",))
        self.assertNotEqual(rec_a.handle, rec_b.handle)

        with self.assertRaises(KeyError):
            self.store.read_artifact("artifact://deadbeef00001111")


class TestStageOrderingAndBoundarySafety(unittest.TestCase):
    """Verify strict Stage 1 -> Stage 2 -> Stage 3 ordering and atomic tool-pair boundaries."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="tco_test_order_")
        self.store = ArtifactStore(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_stage1_offloads_immediately_below_overall_budget(self) -> None:
        config = CompressorConfig(
            max_context_tokens=20_000,
            stage1_tool_token_threshold=200,
            stage1_tool_byte_threshold=800,
            stage2_trigger_ratio=0.85,
            stage3_trigger_ratio=0.85,
        )
        compressor = TieredContextCompressor(self.store, config=config)

        big_output = _make_oversized_log("MARKER=STAGE1_ONLY", total_lines=70)
        small_output = "ok: 3 files checked, 0 warnings"

        messages = [
            Message(role="system", content="System guidance."),
            Message(role="user", content="Check service logs and lint status."),
            Message(
                role="assistant",
                content="Fetching logs and running lint.",
                tool_calls=[
                    ToolCall(call_id="c_big", name="fetch_logs", arguments={"service": "api"}),
                    ToolCall(call_id="c_small", name="run_lint", arguments={}),
                ],
            ),
            Message(role="tool", tool_call_id="c_big", tool_name="fetch_logs", content=big_output),
            Message(role="tool", tool_call_id="c_small", tool_name="run_lint", content=small_output),
        ]

        res = compressor.compress(messages)
        self.assertEqual(res.metrics.stage1_offloaded_count, 1)
        self.assertGreater(res.metrics.stage1_tokens_saved, 1000)
        self.assertFalse(res.metrics.stage2_triggered)
        self.assertFalse(res.metrics.stage3_triggered)

        # Oversized result was replaced with handle + head/tail preview; small result stayed verbatim.
        big_tool_msg = res.messages[3]
        small_tool_msg = res.messages[4]
        self.assertIn("OFFLOADED_TOOL_RESULT", big_tool_msg.content)
        self.assertNotIn("MARKER=STAGE1_ONLY", big_tool_msg.content)
        self.assertEqual(small_tool_msg.content, small_output)

        # Single-line giant JSON blob also compresses cleanly via character windowing.
        giant_json = json.dumps({"items": [f"entry_{i:04d}_payload" for i in range(200)]})
        single_line_msgs = [
            Message(role="user", content="Fetch payload"),
            Message(
                role="assistant",
                content="Calling endpoint",
                tool_calls=[ToolCall(call_id="c_json", name="http_get", arguments={"url": "/items"})],
            ),
            Message(role="tool", tool_call_id="c_json", tool_name="http_get", content=giant_json),
        ]
        res_json = compressor.compress(single_line_msgs)
        self.assertEqual(res_json.metrics.stage1_offloaded_count, 1)
        self.assertLess(len(res_json.messages[2].content), len(giant_json) // 3)

    def test_stage2_evicts_historical_write_args_before_stage3_triggers(self) -> None:
        # Construct conversation with bulky write_file calls in older turns plus recent protected turns.
        large_code_a = "\n".join(f"def handler_{i}(x: int) -> int:\n    return x + {i}" for i in range(45))
        large_code_b = "\n".join(f"def worker_{i}(y: int) -> int:\n    return y * {i}" for i in range(45))
        recent_code = "\n".join(f"def recent_{i}(z: int) -> int:\n    return z - {i}" for i in range(35))

        messages: list[Message] = [
            Message(role="system", content="You are a code refactoring assistant."),
            Message(role="user", content="Refactor handler, worker, and recent modules."),
            Message(
                role="assistant",
                content="Writing handler module.",
                tool_calls=[
                    ToolCall(
                        call_id="w1",
                        name="write_file",
                        arguments={"path": "pkg/handler.py", "content": large_code_a},
                    )
                ],
            ),
            Message(role="tool", tool_call_id="w1", tool_name="write_file", content="wrote pkg/handler.py"),
            Message(
                role="assistant",
                content="Writing worker module.",
                tool_calls=[
                    ToolCall(
                        call_id="w2",
                        name="edit_file",
                        arguments={"file_path": "pkg/worker.py", "new_text": large_code_b},
                    )
                ],
            ),
            Message(role="tool", tool_call_id="w2", tool_name="edit_file", content="edited pkg/worker.py"),
            # Protected recent turns (protected_recent_turns=2):
            Message(
                role="assistant",
                content="Writing recent module.",
                tool_calls=[
                    ToolCall(
                        call_id="w3",
                        name="write_file",
                        arguments={"path": "pkg/recent.py", "content": recent_code},
                    )
                ],
            ),
            Message(role="tool", tool_call_id="w3", tool_name="write_file", content="wrote pkg/recent.py"),
            Message(
                role="assistant",
                content="Running quick syntax check.",
                tool_calls=[ToolCall(call_id="t_chk", name="syntax_check", arguments={})],
            ),
            Message(role="tool", tool_call_id="t_chk", tool_name="syntax_check", content="all valid"),
        ]

        raw_tokens = estimate_context_tokens(messages)
        # Set budget so raw_tokens > 85% trigger, but evicting w1 & w2 drops context below 85% trigger!
        budget = int(raw_tokens * 0.92)
        config = CompressorConfig(
            max_context_tokens=budget,
            stage1_tool_token_threshold=500,
            stage2_trigger_ratio=0.85,
            stage2_min_arg_bytes=200,
            stage3_trigger_ratio=0.85,
            protected_recent_turns=2,
        )
        compressor = TieredContextCompressor(self.store, config=config)
        res = compressor.compress(messages)

        # Invariant: Stage 2 triggered and evicted the 2 historical write payloads,
        # bringing context back under budget so Stage 3 NEVER triggered!
        self.assertTrue(res.metrics.stage2_triggered)
        self.assertEqual(res.metrics.stage2_evicted_count, 2)
        self.assertFalse(res.metrics.stage3_triggered)
        self.assertEqual(res.metrics.stage3_summarized_units, 0)
        self.assertEqual(len(res.messages), len(messages))

        # Historical w1 & w2 have deterministic EVICTED_WRITE_ARG pointers with path + sha256:
        w1_arg = res.messages[2].tool_calls[0].arguments["content"]
        w2_arg = res.messages[4].tool_calls[0].arguments["new_text"]
        self.assertTrue(w1_arg.startswith(EVICTED_ARG_PREFIX))
        self.assertIn('path="pkg/handler.py"', w1_arg)
        self.assertIn("sha256=", w1_arg)
        self.assertTrue(w2_arg.startswith(EVICTED_ARG_PREFIX))
        self.assertIn('path="pkg/worker.py"', w2_arg)

        # Protected recent turn w3 still holds its full verbatim inline code!
        w3_arg = res.messages[6].tool_calls[0].arguments["content"]
        self.assertEqual(w3_arg, recent_code)

    def test_parallel_tool_call_pairs_never_orphaned_across_stage3_boundary(self) -> None:
        config = CompressorConfig(
            max_context_tokens=620,
            stage1_tool_token_threshold=400,
            stage2_trigger_ratio=0.85,
            stage3_trigger_ratio=0.85,
            protected_recent_turns=2,
            min_protected_turns=1,
        )
        compressor = TieredContextCompressor(self.store, config=config)

        convo: list[Message] = [
            Message(role="system", content="System monitor."),
            Message(role="user", content="Audit all shards using parallel probes."),
        ]
        for step in range(1, 10):
            ca, cb, cc = f"s{step}_a", f"s{step}_b", f"s{step}_c"
            convo.extend(
                [
                    Message(
                        role="assistant",
                        content=f"Dispatching 3 parallel probes for batch {step} across regional endpoints.",
                        tool_calls=[
                            ToolCall(call_id=ca, name="probe", arguments={"shard": "eu-1", "batch": step}),
                            ToolCall(call_id=cb, name="probe", arguments={"shard": "us-2", "batch": step}),
                            ToolCall(call_id=cc, name="probe", arguments={"shard": "ap-3", "batch": step}),
                        ],
                    ),
                    Message(role="tool", tool_call_id=ca, tool_name="probe", content=f"eu-1 ok step={step}"),
                    Message(role="tool", tool_call_id=cb, tool_name="probe", content=f"us-2 ok step={step}"),
                    Message(role="tool", tool_call_id=cc, tool_name="probe", content=f"ap-3 ok step={step}"),
                ]
            )
            res = compressor.compress(convo)
            convo = res.messages
            valid, errors = verify_tool_call_integrity(convo)
            self.assertTrue(valid, f"Integrity broken at step {step}: {errors}")

        self.assertGreaterEqual(compressor.cumulative.stage3_compactions, 2)

        # Negative check: confirm verify_tool_call_integrity catches an orphaned tool output.
        broken = [
            Message(role="system", content="sys"),
            Message(role="tool", tool_call_id="orphan_1", tool_name="probe", content="dangling"),
        ]
        valid_broken, errs_broken = verify_tool_call_integrity(broken)
        self.assertFalse(valid_broken)
        self.assertTrue(any("Orphaned" in e for e in errs_broken))


class TestNeedleInTheHaystackRecovery(unittest.TestCase):
    """Verify exact secret recovery via grep_artifacts + read_artifact under 20% and 15% budgets."""

    def test_needle_recovery_at_20_percent_and_15_percent_budgets(self) -> None:
        for ratio in (0.20, 0.15):
            with self.subTest(budget_ratio=ratio):
                report = run_evaluation(num_turns=36, budget_ratio=ratio, seed=99)
                self.assertTrue(report.passed)
                self.assertEqual(report.needles_recovered, report.needles_total)
                self.assertEqual(report.needle_recovery_accuracy, 1.0)
                self.assertTrue(report.within_token_budget)
                self.assertTrue(report.tool_pair_integrity_valid)
                self.assertTrue(report.stage2_absorbed_before_stage3)

                for outcome in report.needle_outcomes:
                    self.assertTrue(outcome.recovered)
                    self.assertEqual(outcome.recovered_value, outcome.expected_value)
                    self.assertTrue(outcome.handle_in_active_context)
                    self.assertFalse(
                        outcome.leaked_inline_in_context,
                        f"Needle {outcome.needle_id} leaked in head/tail preview!",
                    )


class TestGoalDriftGuardAcrossThreeCycles(unittest.TestCase):
    """Confirm objective, checklist, and artifact handles survive >= 3 Stage-3 compaction cycles."""

    def test_three_consecutive_stage3_compaction_cycles_preserve_state(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tco_test_drift_") as tmp_dir:
            store = ArtifactStore(tmp_dir)
            config = CompressorConfig(
                max_context_tokens=950,
                stage1_tool_token_threshold=260,
                stage1_tool_byte_threshold=1000,
                stage2_trigger_ratio=0.80,
                stage2_min_arg_bytes=200,
                stage3_trigger_ratio=0.80,
                protected_recent_turns=1,
                min_protected_turns=1,
                stage3_max_summary_bullets=5,
            )
            compressor = TieredContextCompressor(store, config=config)

            original_objective = (
                "OBJECTIVE-7741: Migrate billing ledger partitioner to zero-downtime "
                "double-buffering, preserve all 3 audit tokens, and verify rollback safety."
            )
            checklist_names = [
                "Dump pre-migration ledger audit snapshot",
                "Rewrite partition router with dual-write buffer",
                "Verify standby consumer lag and checksum parity",
                "Finalize cutover readiness manifest",
            ]

            active: list[Message] = [
                Message(role="system", content="Autonomous ledger migration agent."),
                Message(role="user", content=original_objective),
            ]

            expected_secrets = {
                1: ("AUDIT_TOKEN_ALPHA", "ATA-1109-XRAY"),
                2: ("AUDIT_TOKEN_BETA", "ATB-2204-YANK"),
                3: ("AUDIT_TOKEN_GAMMA", "ATG-3398-ZULU"),
            }
            created_handles: list[str] = []

            # Drive 3 distinct waves, each forcing at least one Stage-3 compaction cycle.
            for wave in (1, 2, 3):
                key, secret = expected_secrets[wave]
                big_log = _make_oversized_log(f"2026-04-02 ERROR {key}={secret}", total_lines=74)
                cid_log = f"w{wave}_log"

                checklist_md = "\n".join(
                    f"- [{'x' if idx <= wave else ' '}] {task}"
                    for idx, task in enumerate(checklist_names, start=1)
                )
                active.extend(
                    [
                        Message(
                            role="assistant",
                            content=f"Wave {wave}: capturing audit log and updating plan.\n{checklist_md}",
                            tool_calls=[
                                ToolCall(
                                    call_id=cid_log,
                                    name="dump_audit_log",
                                    arguments={"wave": wave},
                                )
                            ],
                        ),
                        Message(
                            role="tool",
                            tool_call_id=cid_log,
                            tool_name="dump_audit_log",
                            content=big_log,
                        ),
                    ]
                )
                res = compressor.compress(active)
                active = res.messages
                for h in store.list_handles():
                    if h not in created_handles:
                        created_handles.append(h)

                # Add verbose analysis turns in this wave until Stage 3 increments cycle >= wave.
                sub_step = 0
                while compressor.cumulative.stage3_compactions < wave:
                    sub_step += 1
                    cid_step = f"w{wave}_s{sub_step}"
                    active.extend(
                        [
                            Message(
                                role="assistant",
                                content=(
                                    f"Wave {wave} verification substep {sub_step}: checking ledger "
                                    f"partition ring balance, consumer watermarks, and write-ahead "
                                    f"journal sequence continuity across primary and shadow nodes."
                                ),
                                tool_calls=[
                                    ToolCall(
                                        call_id=cid_step,
                                        name="check_partition_ring",
                                        arguments={"wave": wave, "substep": sub_step},
                                    )
                                ],
                            ),
                            Message(
                                role="tool",
                                tool_call_id=cid_step,
                                tool_name="check_partition_ring",
                                content=(
                                    f"ring_status=balanced wave={wave} substep={sub_step} "
                                    f"lag_records=0 shadow_parity=ok journal_epoch={900 + wave * 10 + sub_step}"
                                ),
                            ),
                        ]
                    )
                    res = compressor.compress(active)
                    active = res.messages
                    self.assertLess(sub_step, 20, "Stage 3 failed to trigger within expected turns")

            self.assertGreaterEqual(compressor.cumulative.stage3_compactions, 3)

            # 1. Original user objective survived 3+ Stage-3 compaction cycles verbatim:
            combined_context = "\n".join(m.content for m in active)
            self.assertIn(original_objective, combined_context)

            # 2. All 4 checklist items survived with items 1..3 completed [x] and item 4 pending [ ]:
            ckpt_msgs = [m for m in active if m.metadata.get("is_checkpoint")]
            self.assertEqual(len(ckpt_msgs), 1)
            ckpt_state = ckpt_msgs[0].metadata["checkpoint_state"]
            self.assertGreaterEqual(ckpt_state["compaction_cycle"], 3)

            checklist_map: dict[str, bool] = {
                entry["task"]: bool(entry["completed"])
                for entry in ckpt_state["plan_checklist"]
            }
            for msg in active:
                for item in extract_checklist_items_from_message(msg):
                    checklist_map[item.task] = checklist_map.get(item.task, False) or item.completed

            self.assertEqual(
                checklist_map,
                {
                    checklist_names[0]: True,
                    checklist_names[1]: True,
                    checklist_names[2]: True,
                    checklist_names[3]: False,
                },
            )

            # 3. Every artifact handle from waves 1, 2, and 3 survived and recovers its exact secret:
            self.assertEqual(len(created_handles), 3)
            surviving_handles = set(extract_artifact_handles(combined_context))
            for handle in created_handles:
                self.assertIn(handle, surviving_handles)

            for _wave, (key, secret) in expected_secrets.items():
                hits = [
                    hit
                    for h in surviving_handles
                    for hit in store.grep_artifacts(rf"\b{key}=", handle=h)
                ]
                self.assertEqual(len(hits), 1)
                recovered_line = store.read_artifact(
                    hits[0].handle,
                    hits[0].line_number,
                    hits[0].line_number,
                )
                self.assertIn(f"{key}={secret}", recovered_line)


class TestSummarizerAdaptersAndCLI(unittest.TestCase):
    """Verify deterministic summarizer, mocked stdlib HTTP LLM adapters, and CLI entry point."""

    def test_deterministic_summarizer_deduplicates_and_caps_bullets(self) -> None:
        summarizer = DeterministicExtractiveSummarizer()
        entries = [
            TurnDigestInput(
                turn_index=1,
                role="assistant",
                content="Patched src/lease.py to fix split-brain epoch validation bug.",
                tool_summary="tool=write_file(src/lease.py)",
            ),
            TurnDigestInput(
                turn_index=2,
                role="assistant",
                content="Patched src/lease.py to fix split-brain epoch validation issue.",
                tool_summary="tool=write_file(src/lease.py)",
            ),
            TurnDigestInput(
                turn_index=3,
                role="assistant",
                content="Captured diagnostic artifact with root error token.",
                tool_summary="tool=fetch_logs(gateway)",
                artifact_handles=("artifact://1122334455667788",),
            ),
        ]
        bullets = summarizer.summarize_turns(entries, max_bullets=2)
        self.assertLessEqual(len(bullets), 2)
        self.assertTrue(any("artifact://1122334455667788" in b for b in bullets))

    def test_openai_and_anthropic_stdlib_adapters_with_mock_transport(self) -> None:
        sample_entries = [
            TurnDigestInput(
                turn_index=4,
                role="assistant",
                content="Verified WAL parity on replica-2.",
                tool_summary="tool=verify_wal(replica-2)",
            )
        ]

        captured_openai: dict[str, object] = {}

        def fake_openai_transport(req: urllib.request.Request, timeout: float) -> bytes:
            captured_openai["url"] = req.full_url
            captured_openai["auth"] = req.get_header("Authorization")
            captured_openai["timeout"] = timeout
            resp = {
                "choices": [
                    {
                        "message": {
                            "content": "- Turn 4: Verified WAL parity on replica-2\n- Checksum ok"
                        }
                    }
                ]
            }
            return json.dumps(resp).encode("utf-8")

        oa = OpenAISummarizer(
            api_key="sk-test-unit",
            model="gpt-4o-mini",
            transport=fake_openai_transport,
        )
        oa_bullets = oa.summarize_turns(sample_entries, max_bullets=4)
        self.assertEqual(len(oa_bullets), 2)
        self.assertEqual(captured_openai["auth"], "Bearer sk-test-unit")

        captured_anthropic: dict[str, object] = {}

        def fake_anthropic_transport(req: urllib.request.Request, timeout: float) -> bytes:
            captured_anthropic["url"] = req.full_url
            captured_anthropic["key"] = req.get_header("X-api-key")
            captured_anthropic["body"] = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            resp = {
                "content": [
                    {"type": "text", "text": "- Turn 4: Replica-2 WAL parity confirmed"}
                ]
            }
            return json.dumps(resp).encode("utf-8")

        an = AnthropicSummarizer(
            api_key="ak-test-unit",
            model="provider-summarizer-v1",
            transport=fake_anthropic_transport,
        )
        an_bullets = an.summarize_turns(sample_entries, max_bullets=4)
        self.assertEqual(an_bullets, ["Turn 4: Replica-2 WAL parity confirmed"])
        self.assertEqual(captured_anthropic["key"], "ak-test-unit")

        # Network error falls back cleanly to deterministic extractive summarizer:
        def failing_transport(req: urllib.request.Request, timeout: float) -> bytes:
            raise urllib.error.URLError("simulated offline environment")

        fallback_oa = OpenAISummarizer(
            api_key="sk-test-offline",
            transport=failing_transport,
            fallback_on_error=True,
        )
        fb_bullets = fallback_oa.summarize_turns(sample_entries, max_bullets=3)
        self.assertGreaterEqual(len(fb_bullets), 1)

        with mock.patch.dict(os.environ, {}, clear=True):
            default_sum = build_default_summarizer()
            self.assertIsInstance(default_sum, DeterministicExtractiveSummarizer)

    def test_cli_json_execution_succeeds(self) -> None:
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True):
            with contextlib.redirect_stdout(buf):
                exit_code = cli_main(["--turns", "34", "--budget-ratio", "0.18", "--json"])
        self.assertEqual(exit_code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["passed"])
        self.assertEqual(parsed["needle_recovery_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
