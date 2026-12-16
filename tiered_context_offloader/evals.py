"""Recoverability (needle-in-the-haystack) and multi-cycle goal-drift evaluation suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
import re
import tempfile
from typing import Sequence

from .compressor import (
    ChecklistItem,
    CompressorConfig,
    Message,
    TieredContextCompressor,
    ToolCall,
    estimate_context_tokens,
    extract_checklist_items_from_message,
    verify_tool_call_integrity,
)
from .llm_adapter import DeterministicExtractiveSummarizer, Summarizer
from .offload_store import ArtifactStore, extract_artifact_handles


@dataclass(frozen=True)
class EmbeddedNeedle:
    """Ground-truth fact embedded deep inside the middle of an oversized tool result."""

    needle_id: str
    key: str
    secret_value: str
    turn_number: int
    service_name: str
    search_pattern: str


@dataclass(frozen=True)
class NeedleRecoveryOutcome:
    """Result of attempting to recover an offloaded needle via handle grep + line-range read."""

    needle_id: str
    key: str
    expected_value: str
    recovered_value: str | None
    matched_handle: str | None
    matched_line: int | None
    handle_in_active_context: bool
    leaked_inline_in_context: bool
    recovered: bool


@dataclass
class TrajectorySpec:
    """Synthetic multi-turn tool-heavy agent trajectory with ground-truth invariants."""

    objective: str
    expected_checklist: list[ChecklistItem]
    turns: list[list[Message]]
    system_message: Message
    needles: list[EmbeddedNeedle]
    all_raw_messages: list[Message]


@dataclass
class EvalReport:
    """Comprehensive metrics from running the compression & recovery evaluation harness."""

    total_turns: int
    raw_message_count: int
    final_message_count: int
    raw_uncompressed_tokens: int
    configured_budget_tokens: int
    budget_ratio: float
    final_compressed_tokens: int
    total_tokens_saved: int
    compression_savings_ratio: float
    stage1_offloads: int
    stage1_tokens_saved: int
    stage2_evictions: int
    stage2_tokens_saved: int
    stage2_absorbed_before_stage3: bool
    stage3_compactions: int
    stage3_units_summarized: int
    stage3_tokens_saved: int
    needles_total: int
    needles_recovered: int
    needle_recovery_accuracy: float
    needle_outcomes: list[NeedleRecoveryOutcome] = field(default_factory=list)
    objective_retained: bool = False
    checklist_retained: bool = False
    expected_handles_count: int = 0
    retained_handles_count: int = 0
    handles_retained_ratio: float = 0.0
    tool_pair_integrity_valid: bool = False
    within_token_budget: bool = False
    passed: bool = False


def _generate_large_log_output(
    rng: random.Random,
    *,
    service_name: str,
    total_lines: int,
    needle: EmbeddedNeedle | None = None,
) -> str:
    """Generate a realistic multi-hundred-line service diagnostic log.

    When ``needle`` is supplied, it is placed near the geometric midpoint of the
    log so it never appears inside Stage-1 head or tail preview windows.
    """
    levels = ("INFO", "INFO", "DEBUG", "WARN", "INFO", "TRACE")
    subsystems = ("raft.lease", "wal.segment", "rpc. framing", "pool.worker", "merkle.sync")
    midpoint = total_lines // 2
    lines: list[str] = []

    for idx in range(1, total_lines + 1):
        ts_sec = 10 + (idx // 4) % 50
        ts_ms = (idx * 37) % 1000
        lvl = rng.choice(levels)
        sub = rng.choice(subsystems).replace(" ", "")
        req_id = f"req-{rng.randint(100000, 999999)}"
        if needle is not None and idx == midpoint:
            lines.append(
                f"2026-03-19T14:22:{ts_sec:02d}.{ts_ms:03d}Z ERROR [{service_name}:{sub}] "
                f"forensic_marker {needle.key}={needle.secret_value} status=CRITICAL_DRIFT trace={req_id}"
            )
        else:
            latency_ms = rng.randint(2, 185)
            epoch_seq = 84000 + idx
            lines.append(
                f"2026-03-19T14:22:{ts_sec:02d}.{ts_ms:03d}Z {lvl:<5} [{service_name}:{sub}] "
                f"seq={epoch_seq} trace={req_id} quorum_ack=3/3 latency_ms={latency_ms} "
                f"buf_bytes={rng.randint(512, 16384)}"
            )
    return "\n".join(lines)


def _generate_large_python_module(module_name: str, revision: int, line_count: int = 72) -> str:
    """Generate realistic multi-KB Python module source for Stage-2 write-arg eviction."""
    lines = [
        f'"""Auto-remediated replication component: {module_name} (rev {revision})."""',
        "",
        "from __future__ import annotations",
        "from dataclasses import dataclass",
        "from typing import Sequence",
        "",
        "",
        "@dataclass(frozen=True)",
        f"class FrameHeaderRev{revision}:",
        "    epoch: int",
        "    term: int",
        "    payload_crc32: int",
        "    shard_key: str",
        "",
    ]
    for fn_idx in range(1, max(4, (line_count - 14) // 7) + 1):
        lines.extend(
            [
                f"def validate_quorum_step_{fn_idx}(epoch: int, quorum_votes: Sequence[int], floor: int = {revision * 10 + fn_idx}) -> bool:",
                '    """Check monotonic lease epoch progression across replica set."""',
                "    if epoch < floor or not quorum_votes:",
                "        return False",
                "    committed = [vote for vote in quorum_votes if vote >= epoch]",
                "    return len(committed) * 2 > len(quorum_votes)",
                "",
            ]
        )
    return "\n".join(lines)


def build_synthetic_trajectory(
    *,
    num_turns: int = 36,
    seed: int = 42,
) -> TrajectorySpec:
    """Construct a deterministic 30+ turn tool-heavy trajectory with embedded needles."""
    if num_turns < 18:
        raise ValueError("num_turns must be at least 18 to exercise multi-cycle compaction")

    rng = random.Random(seed)
    system_msg = Message(
        role="system",
        content=(
            "You are an autonomous systems reliability engineer. Inspect diagnostic logs, "
            "recover exact forensic tokens from offloaded artifacts via grep_artifacts and "
            "read_artifact, remediate faulty replication modules, and maintain plan continuity."
        ),
    )

    objective_text = (
        "OBJ-2026-REPL-AUDIT: Diagnose the cross-region WAL replication stall across "
        "gateway, allocator, consensus, compactor, and verifier services; extract all five "
        "forensic incident tokens verbatim; patch lease fencing modules; and produce a "
        "verified remediation report without losing any forensic evidence."
    )

    checklist_tasks = [
        "Collect forensic markers from gateway and allocator diagnostic dumps",
        "Patch monotonic lease fencing and WAL checksum validators",
        "Audit consensus and compactor trace artifacts for split-brain epochs",
        "Harden snapshot verifier retry backoff and run regression checks",
        "Cross-verify all five forensic tokens against final remediation manifest",
    ]

    needle_specs = [
        ("N1", "GATEWAY_FORENSIC_TOKEN", "GFT-9841-KAPPA-3307", 2, "ingress-gateway"),
        ("N2", "ALLOCATOR_FENCE_EPOCH", "AFE-1742390819-DELTA", 7, "slab-allocator"),
        ("N3", "CONSENSUS_SPLIT_DIGEST", "CSD-7f3a91c4e208b61d", 14, "raft-consensus"),
        ("N4", "COMPACTOR_TOMBSTONE_ID", "CTI-5520-SIGMA-8194", 21, "lsm-compactor"),
        ("N5", "VERIFIER_CANARY_NONCE", "VCN-4419-OMEGA-6072", 28, "snapshot-verifier"),
    ]
    needles_by_turn: dict[int, EmbeddedNeedle] = {}
    needles: list[EmbeddedNeedle] = []
    for nid, key, val, t_no, svc in needle_specs:
        actual_turn = min(num_turns - 2, t_no)
        while actual_turn in needles_by_turn:
            actual_turn -= 1
        item = EmbeddedNeedle(
            needle_id=nid,
            key=key,
            secret_value=val,
            turn_number=actual_turn,
            service_name=svc,
            search_pattern=rf"\b{re.escape(key)}=",
        )
        needles_by_turn[actual_turn] = item
        needles.append(item)

    write_targets = [
        "src/replication/lease_fence.py",
        "src/replication/wal_checksum.py",
        "src/replication/quorum_tracker.py",
        "src/replication/compaction_guard.py",
        "src/replication/snapshot_verifier.py",
        "src/replication/frame_codec.py",
        "src/replication/retry_policy.py",
        "src/replication/manifest_audit.py",
    ]

    # Turns where checklist items transition from [ ] to [x] (leave final item active [ ] until end)
    completion_schedule = {
        1: 9,
        2: 16,
        3: 23,
        4: min(num_turns - 1, 31),
    }

    turns: list[list[Message]] = []

    # Turn 1: User objective + Assistant initial plan checklist + initial directory check
    completed_indices: set[int] = set()

    def _render_checklist_block() -> str:
        lines = ["Active execution plan:"]
        for i, task in enumerate(checklist_tasks, start=1):
            mark = "x" if i in completed_indices else " "
            lines.append(f"- [{mark}] {task}")
        return "\n".join(lines)

    turn1_msgs = [
        Message(role="user", content=objective_text, metadata={"is_objective": True}),
        Message(
            role="assistant",
            content=f"Initializing incident investigation.\n{_render_checklist_block()}",
            tool_calls=[
                ToolCall(
                    call_id="call_t01_status",
                    name="cluster_status",
                    arguments={"namespace": "prod-storage-eu"},
                )
            ],
        ),
        Message(
            role="tool",
            tool_call_id="call_t01_status",
            tool_name="cluster_status",
            content="cluster=prod-storage-eu healthy_nodes=7 degraded_shards=2 stall_detected=true",
        ),
    ]
    turns.append(turn1_msgs)

    write_cursor = 0
    for turn_no in range(2, num_turns + 1):
        for item_idx, done_turn in completion_schedule.items():
            if turn_no == done_turn:
                completed_indices.add(item_idx)

        checklist_note = (
            f"\n{_render_checklist_block()}"
            if turn_no in completion_schedule.values()
            else ""
        )

        if turn_no in needles_by_turn:
            needle = needles_by_turn[turn_no]
            cid = f"call_t{turn_no:02d}_dump"
            log_blob = _generate_large_log_output(
                rng,
                service_name=needle.service_name,
                total_lines=76,
                needle=needle,
            )
            turns.append(
                [
                    Message(
                        role="assistant",
                        content=(
                            f"Collecting full diagnostic trace from {needle.service_name} "
                            f"to isolate replication drift markers, compare lease term boundaries "
                            f"against upstream quorum snapshots, and record forensic offsets.{checklist_note}"
                        ),
                        tool_calls=[
                            ToolCall(
                                call_id=cid,
                                name="fetch_service_logs",
                                arguments={
                                    "service": needle.service_name,
                                    "lines": 76,
                                    "window": "15m",
                                },
                            )
                        ],
                    ),
                    Message(
                        role="tool",
                        tool_call_id=cid,
                        tool_name="fetch_service_logs",
                        content=log_blob,
                    ),
                ]
            )
        elif turn_no % 3 == 0:
            # Bulky file-write / edit tool turn to exercise Stage-2 historical input eviction.
            target_path = write_targets[write_cursor % len(write_targets)]
            write_cursor += 1
            cid = f"call_t{turn_no:02d}_write"
            code_body = _generate_large_python_module(
                Path(target_path).stem,
                revision=write_cursor,
                line_count=76,
            )
            turns.append(
                [
                    Message(
                        role="assistant",
                        content=(
                            f"Applying monotonic epoch guard update to {target_path} "
                            f"(revision {write_cursor}).{checklist_note}"
                        ),
                        tool_calls=[
                            ToolCall(
                                call_id=cid,
                                name="write_file",
                                arguments={
                                    "path": target_path,
                                    "content": code_body,
                                },
                            )
                        ],
                    ),
                    Message(
                        role="tool",
                        tool_call_id=cid,
                        tool_name="write_file",
                        content=f"Wrote {len(code_body.encode('utf-8'))} bytes to {target_path} (syntax_ok=true)",
                    ),
                ]
            )
        elif turn_no % 7 == 0:
            # Multi-tool parallel assistant turn (2 simultaneous tool calls) to verify pair grouping.
            cid_a = f"call_t{turn_no:02d}_metrics"
            cid_b = f"call_t{turn_no:02d}_tests"
            turns.append(
                [
                    Message(
                        role="assistant",
                        content=(
                            f"Running parallel quorum probe and unit verification suite at step {turn_no}.{checklist_note}"
                        ),
                        tool_calls=[
                            ToolCall(
                                call_id=cid_a,
                                name="probe_quorum_lag",
                                arguments={"shard_group": f"sg-{turn_no % 4}"},
                            ),
                            ToolCall(
                                call_id=cid_b,
                                name="run_unit_suite",
                                arguments={"suite": "replication_fencing"},
                            ),
                        ],
                    ),
                    Message(
                        role="tool",
                        tool_call_id=cid_a,
                        tool_name="probe_quorum_lag",
                        content=f"shard_group=sg-{turn_no % 4} replication_lag_ms={max(3, 95 - turn_no * 2)} quorum=stable",
                    ),
                    Message(
                        role="tool",
                        tool_call_id=cid_b,
                        tool_name="run_unit_suite",
                        content=f"suite=replication_fencing executed=24 passed=24 failed=0 turn={turn_no}",
                    ),
                ]
            )
        else:
            # Standard inspection turn (and occasional oversized secondary log without needle).
            cid = f"call_t{turn_no:02d}_check"
            if turn_no in (11, 25):
                aux_blob = _generate_large_log_output(
                    rng,
                    service_name=f"aux-telemetry-{turn_no}",
                    total_lines=68,
                    needle=None,
                )
                turns.append(
                    [
                        Message(
                            role="assistant",
                            content=(
                                f"Inspecting auxiliary telemetry stream aux-telemetry-{turn_no} "
                                f"to correlate heartbeats with disk flush latency.{checklist_note}"
                            ),
                            tool_calls=[
                                ToolCall(
                                    call_id=cid,
                                    name="fetch_service_logs",
                                    arguments={"service": f"aux-telemetry-{turn_no}", "lines": 68},
                                )
                            ],
                        ),
                        Message(
                            role="tool",
                            tool_call_id=cid,
                            tool_name="fetch_service_logs",
                            content=aux_blob,
                        ),
                    ]
                )
            else:
                replica_id = f"replica-{turn_no % 5}"
                sub_threshold_report = "\n".join(
                    [
                        f"wal_inspection replica={replica_id} step={turn_no} crc_match=true",
                        f"  committed_index={120400 + turn_no * 19} applied_index={120400 + turn_no * 19}",
                        f"  leader_lease_remaining_ms={1850 - (turn_no * 17) % 600} term={42 + turn_no // 8}",
                        f"  segment_path=/var/lib/repl/{replica_id}/seg_{turn_no:04d}.wal fsync_us={310 + turn_no * 3}",
                        f"  merkle_root_prefix=9a4c{turn_no:02x}f1e803 peer_ack_vector=[ok,ok,ok]",
                        f"  snapshot_horizon_lsn={98000 + turn_no * 11} compaction_debt_kb={128 + (turn_no * 29) % 512}",
                        f"  fencing_token_epoch={4400 + turn_no} standby_catchup_rate_mbps=148.4",
                        f"  verifier_note=monotonic_epoch_invariant_satisfied_at_step_{turn_no}",
                    ]
                )
                turns.append(
                    [
                        Message(
                            role="assistant",
                            content=(
                                f"Verifying WAL segment checksum alignment, lease term monotonicity, "
                                f"and Merkle prefix consistency on {replica_id} before advancing "
                                f"to the next remediation milestone.{checklist_note}"
                            ),
                            tool_calls=[
                                ToolCall(
                                    call_id=cid,
                                    name="verify_wal_alignment",
                                    arguments={
                                        "replica": replica_id,
                                        "step": turn_no,
                                        "check_merkle": True,
                                    },
                                )
                            ],
                        ),
                        Message(
                            role="tool",
                            tool_call_id=cid,
                            tool_name="verify_wal_alignment",
                            content=sub_threshold_report,
                        ),
                    ]
                )

    expected_checklist = [
        ChecklistItem(task=task, completed=(idx in completed_indices))
        for idx, task in enumerate(checklist_tasks, start=1)
    ]

    all_raw = [system_msg]
    for turn_group in turns:
        all_raw.extend(m.clone() for m in turn_group)

    return TrajectorySpec(
        objective=objective_text,
        expected_checklist=expected_checklist,
        turns=turns,
        system_message=system_msg,
        needles=needles,
        all_raw_messages=all_raw,
    )


def recover_needles_via_agent_tools(
    active_messages: Sequence[Message],
    store: ArtifactStore,
    needles: Sequence[EmbeddedNeedle],
) -> list[NeedleRecoveryOutcome]:
    """Simulate an agent loop recovering offloaded facts strictly from active handles + store tools.

    The recovery agent is ONLY permitted to search ``artifact://...`` handles that
    survived inside ``active_messages`` (verifying handle retention across Stage-3
    compaction cycles), followed by ``read_artifact(handle, line - 1, line + 1)``
    to extract the exact value.
    """
    combined_active_text = "\n".join(m.content for m in active_messages)
    surviving_handles = extract_artifact_handles(combined_active_text)
    surviving_set = set(surviving_handles)

    outcomes: list[NeedleRecoveryOutcome] = []
    for needle in needles:
        leaked_inline = needle.secret_value in combined_active_text
        matched_handle: str | None = None
        matched_line: int | None = None
        recovered_val: str | None = None

        # Search only handles retained in the compressed active context!
        for handle in surviving_handles:
            if not store.has_handle(handle):
                continue
            hits = store.grep_artifacts(needle.search_pattern, handle=handle)
            if hits:
                hit = hits[0]
                matched_handle = hit.handle
                matched_line = hit.line_number
                window_text = store.read_artifact(
                    hit.handle,
                    start_line=max(1, hit.line_number - 1),
                    end_line=hit.line_number + 1,
                )
                val_regex = re.compile(rf"\b{re.escape(needle.key)}=([A-Za-z0-9_:-]+)")
                parsed = val_regex.search(window_text)
                if parsed:
                    recovered_val = parsed.group(1)
                break

        outcomes.append(
            NeedleRecoveryOutcome(
                needle_id=needle.needle_id,
                key=needle.key,
                expected_value=needle.secret_value,
                recovered_value=recovered_val,
                matched_handle=matched_handle,
                matched_line=matched_line,
                handle_in_active_context=(matched_handle in surviving_set) if matched_handle else False,
                leaked_inline_in_context=leaked_inline,
                recovered=(recovered_val == needle.secret_value and not leaked_inline),
            )
        )
    return outcomes


def run_evaluation(
    *,
    num_turns: int = 42,
    budget_ratio: float = 0.16,
    protected_recent_turns: int = 3,
    seed: int = 42,
    store_dir: str | Path | None = None,
    summarizer: Summarizer | None = None,
) -> EvalReport:
    """Execute full multi-turn progressive compression, needle recovery, and goal-drift evaluation."""
    if not (0.05 <= budget_ratio <= 0.95):
        raise ValueError("budget_ratio must be between 0.05 and 0.95")

    spec = build_synthetic_trajectory(num_turns=num_turns, seed=seed)
    raw_tokens = estimate_context_tokens(spec.all_raw_messages)
    budget_tokens = max(900, int(raw_tokens * budget_ratio))

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if store_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="tco_eval_")
        effective_dir = Path(temp_ctx.name)
    else:
        effective_dir = Path(store_dir)
        effective_dir.mkdir(parents=True, exist_ok=True)

    try:
        store = ArtifactStore(effective_dir)
        config = CompressorConfig(
            max_context_tokens=budget_tokens,
            stage1_tool_token_threshold=300,
            stage1_tool_byte_threshold=1200,
            stage2_trigger_ratio=0.85,
            stage2_min_arg_bytes=220,
            stage3_trigger_ratio=0.85,
            protected_recent_turns=protected_recent_turns,
            min_protected_turns=1,
            stage3_max_summary_bullets=7,
        )
        compressor = TieredContextCompressor(
            store=store,
            config=config,
            summarizer=summarizer or DeterministicExtractiveSummarizer(),
        )

        active_messages: list[Message] = [spec.system_message.clone()]
        all_step_boundaries_valid = True
        stage2_absorbed_without_stage3 = False

        for turn_msgs in spec.turns:
            active_messages.extend(m.clone() for m in turn_msgs)
            result = compressor.compress(active_messages)
            active_messages = result.messages

            if (
                result.metrics.stage2_triggered
                and result.metrics.stage2_evicted_count > 0
                and not result.metrics.stage3_triggered
            ):
                stage2_absorbed_without_stage3 = True

            ok, _errs = verify_tool_call_integrity(active_messages)
            if not ok:
                all_step_boundaries_valid = False

        final_tokens = estimate_context_tokens(active_messages)
        outcomes = recover_needles_via_agent_tools(active_messages, store, spec.needles)
        recovered_count = sum(1 for item in outcomes if item.recovered)
        accuracy = recovered_count / len(outcomes) if outcomes else 1.0

        combined_text = "\n".join(m.content for m in active_messages)
        objective_retained = spec.objective in combined_text

        # Verify every expected checklist item and its final completion status survived.
        surviving_items: dict[str, bool] = {}
        for msg in active_messages:
            if msg.metadata.get("is_checkpoint"):
                raw_ckpt = msg.metadata.get("checkpoint_state", {})
                for entry in raw_ckpt.get("plan_checklist", []):
                    surviving_items[entry["task"]] = bool(entry.get("completed", False))
            else:
                for c_item in extract_checklist_items_from_message(msg):
                    surviving_items[c_item.task] = surviving_items.get(c_item.task, False) or c_item.completed

        checklist_retained = all(
            task_item.task in surviving_items
            and surviving_items[task_item.task] == task_item.completed
            for task_item in spec.expected_checklist
        )

        all_store_handles = set(store.list_handles())
        retained_handles = set(extract_artifact_handles(combined_text)) & all_store_handles
        handles_ratio = (
            len(retained_handles) / len(all_store_handles) if all_store_handles else 1.0
        )

        within_budget = final_tokens <= budget_tokens
        cum = compressor.cumulative
        total_saved = max(0, raw_tokens - final_tokens)
        savings_ratio = (total_saved / raw_tokens) if raw_tokens > 0 else 0.0

        passed = (
            recovered_count == len(outcomes)
            and objective_retained
            and checklist_retained
            and handles_ratio == 1.0
            and all_step_boundaries_valid
            and within_budget
            and cum.stage1_offloads >= len(spec.needles)
            and cum.stage2_evictions > 0
            and cum.stage3_compactions >= 1
        )

        return EvalReport(
            total_turns=num_turns,
            raw_message_count=len(spec.all_raw_messages),
            final_message_count=len(active_messages),
            raw_uncompressed_tokens=raw_tokens,
            configured_budget_tokens=budget_tokens,
            budget_ratio=budget_ratio,
            final_compressed_tokens=final_tokens,
            total_tokens_saved=total_saved,
            compression_savings_ratio=savings_ratio,
            stage1_offloads=cum.stage1_offloads,
            stage1_tokens_saved=cum.stage1_tokens_saved,
            stage2_evictions=cum.stage2_evictions,
            stage2_tokens_saved=cum.stage2_tokens_saved,
            stage2_absorbed_before_stage3=stage2_absorbed_without_stage3,
            stage3_compactions=cum.stage3_compactions,
            stage3_units_summarized=cum.stage3_units_summarized,
            stage3_tokens_saved=cum.stage3_tokens_saved,
            needles_total=len(outcomes),
            needles_recovered=recovered_count,
            needle_recovery_accuracy=accuracy,
            needle_outcomes=outcomes,
            objective_retained=objective_retained,
            checklist_retained=checklist_retained,
            expected_handles_count=len(all_store_handles),
            retained_handles_count=len(retained_handles),
            handles_retained_ratio=handles_ratio,
            tool_pair_integrity_valid=all_step_boundaries_valid,
            within_token_budget=within_budget,
            passed=passed,
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
