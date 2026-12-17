"""Use Case 2: Multi-File Codebase Refactoring & Migration Session.

Demonstrates Stage-1 offloading of verbose integration-test failures, Stage-2
historical write/edit/patch tool-call argument eviction with cryptographic
SHA-256 pointer verification, protected recent-turn preservation, Stage-2
pressure absorption ahead of Stage-3 summarization, and Stage-3 checkpoint
continuity of workspace file pointers and migration checklists.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re
import tempfile
from typing import Any

from tiered_context_offloader import (
    ArtifactStore,
    ChecklistItem,
    CompressorConfig,
    DeterministicExtractiveSummarizer,
    Message,
    TieredContextCompressor,
    ToolCall,
    estimate_context_tokens,
    extract_artifact_handles,
    partition_conversation,
    verify_tool_call_integrity,
)
from tiered_context_offloader.compressor import (
    EVICTED_ARG_PREFIX,
    extract_checklist_items_from_message,
)
from tiered_context_offloader.offload_store import (
    ArtifactRecord,
    build_offload_preview,
    estimate_text_tokens,
)

from ._common import (
    clamp_ratio,
    count_grounded_progress_bullets,
    parse_rendered_checkpoint,
    run_sliding_window_baseline,
    validate_identifier,
    validate_non_empty_str,
    validate_record_sequence,
    validate_relative_path,
    validate_strict_float,
    validate_strict_int,
)

SLUG = "multi_file_migration"
TITLE = "Multi-File Codebase Refactoring & Migration Session"
SUMMARY = (
    "Evicts historical write/edit/patch tool-call payloads to SHA-256 path pointers "
    "before summarization, keeps recent edits verbatim, and preserves workspace file "
    "pointers, migration checklists, and test-failure handles across compaction."
)

ALLOWED_WRITE_TOOLS = frozenset({"write_file", "edit_file", "patch_file"})
ALLOWED_PAYLOAD_FIELDS = frozenset({"content", "new_text", "patch"})
ALLOWED_PATH_FIELDS = frozenset({"path", "file_path", "target_path"})
FINAL_GATE_TASK = "Sign off async cutover canary after all integration checks pass"

_EVICTED_POINTER_RE = re.compile(
    r'^\[EVICTED_WRITE_ARG path="(?P<path>[^"]+)" field="(?P<field>[^"]+)" '
    r"bytes=(?P<bytes>\d+) lines=(?P<lines>\d+) sha256=(?P<sha256>[0-9a-f]{16})\]$"
)
_CHECKPOINT_SHA256_RE = re.compile(r"\bsha256=([0-9a-f]{16})\b")


@dataclass(frozen=True)
class MigrationModuleSpec:
    """Validated specification for a module migrated during a multi-file refactoring session."""

    module_id: str
    relative_path: str
    migration_priority: int
    tool_name: str
    payload_field: str
    path_field: str
    milestone_label: str
    line_count: int = 44

    def __post_init__(self) -> None:
        object.__setattr__(self, "module_id", validate_identifier(self.module_id, "module_id"))
        object.__setattr__(
            self,
            "relative_path",
            validate_relative_path(self.relative_path, "relative_path"),
        )
        object.__setattr__(
            self,
            "migration_priority",
            validate_strict_int(self.migration_priority, "migration_priority", min_value=1, max_value=100),
        )
        tool = validate_non_empty_str(self.tool_name, "tool_name", single_line=True).lower()
        if tool not in ALLOWED_WRITE_TOOLS:
            raise ValueError(
                f"tool_name must be one of {sorted(ALLOWED_WRITE_TOOLS)}, got {tool!r}"
            )
        object.__setattr__(self, "tool_name", tool)

        pfield = validate_non_empty_str(self.payload_field, "payload_field", single_line=True)
        if pfield not in ALLOWED_PAYLOAD_FIELDS:
            raise ValueError(
                f"payload_field must be one of {sorted(ALLOWED_PAYLOAD_FIELDS)}, got {pfield!r}"
            )
        object.__setattr__(self, "payload_field", pfield)

        path_f = validate_non_empty_str(self.path_field, "path_field", single_line=True)
        if path_f not in ALLOWED_PATH_FIELDS:
            raise ValueError(
                f"path_field must be one of {sorted(ALLOWED_PATH_FIELDS)}, got {path_f!r}"
            )
        object.__setattr__(self, "path_field", path_f)

        object.__setattr__(
            self,
            "milestone_label",
            validate_non_empty_str(self.milestone_label, "milestone_label", single_line=True),
        )
        object.__setattr__(
            self,
            "line_count",
            validate_strict_int(self.line_count, "line_count", min_value=24, max_value=120),
        )


def _coerce_module_specs(
    modules: Sequence[MigrationModuleSpec | Mapping[str, Any]],
) -> list[MigrationModuleSpec]:
    items = validate_record_sequence(modules, "modules", min_len=3)
    parsed: list[MigrationModuleSpec] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    seen_milestones: set[str] = set()
    norm_final_gate = " ".join(FINAL_GATE_TASK.lower().split())
    for idx, entry in enumerate(items):
        if isinstance(entry, MigrationModuleSpec):
            spec = entry
        elif isinstance(entry, Mapping):
            allowed = {
                "module_id",
                "relative_path",
                "migration_priority",
                "tool_name",
                "payload_field",
                "path_field",
                "milestone_label",
                "line_count",
            }
            unknown = set(entry.keys()) - allowed
            if unknown:
                raise ValueError(
                    f"modules[{idx}] has unexpected fields: {sorted(unknown, key=repr)}"
                )
            required = {
                "module_id",
                "relative_path",
                "migration_priority",
                "tool_name",
                "payload_field",
                "path_field",
                "milestone_label",
            }
            missing = required - set(entry.keys())
            if missing:
                raise ValueError(f"modules[{idx}] missing required fields: {sorted(missing)}")
            spec = MigrationModuleSpec(
                module_id=entry["module_id"],
                relative_path=entry["relative_path"],
                migration_priority=entry["migration_priority"],
                tool_name=entry["tool_name"],
                payload_field=entry["payload_field"],
                path_field=entry["path_field"],
                milestone_label=entry["milestone_label"],
                line_count=entry.get("line_count", 44),
            )
        else:
            raise ValueError(
                f"modules[{idx}] must be MigrationModuleSpec or mapping, got {type(entry).__name__}"
            )

        if spec.module_id in seen_ids:
            raise ValueError(f"Duplicate module_id detected: {spec.module_id!r}")
        if spec.relative_path in seen_paths:
            raise ValueError(f"Duplicate relative_path detected: {spec.relative_path!r}")
        norm_milestone = " ".join(spec.milestone_label.lower().split())
        if norm_milestone == norm_final_gate:
            raise ValueError(
                f"milestone_label collides with reserved final gate task: {spec.milestone_label!r}"
            )
        if norm_milestone in seen_milestones:
            raise ValueError(f"Duplicate milestone_label detected: {spec.milestone_label!r}")
        seen_ids.add(spec.module_id)
        seen_paths.add(spec.relative_path)
        seen_milestones.add(norm_milestone)
        parsed.append(spec)
    return parsed


def default_migration_modules(seed: int = 42) -> list[MigrationModuleSpec]:
    """Return realistic migration modules with IDs counter-lexicographic to migration_priority."""
    _ = validate_strict_int(seed, "seed", min_value=0)
    return [
        MigrationModuleSpec(
            module_id="mod-h-cache-pool",
            relative_path="services/cache_pool.py",
            migration_priority=65,
            tool_name="patch_file",
            payload_field="patch",
            path_field="target_path",
            milestone_label="Migrate cache pool connector to bounded async semaphore",
            line_count=44,
        ),
        MigrationModuleSpec(
            module_id="mod-z-auth-session",
            relative_path="services/auth_session.py",
            migration_priority=95,
            tool_name="write_file",
            payload_field="content",
            path_field="path",
            milestone_label="Migrate auth session token verifier to async HTTP client",
            line_count=46,
        ),
        MigrationModuleSpec(
            module_id="mod-b-metrics-sink",
            relative_path="services/metrics_sink.py",
            migration_priority=40,
            tool_name="edit_file",
            payload_field="new_text",
            path_field="file_path",
            milestone_label="Migrate telemetry metrics sink to non-blocking batch flusher",
            line_count=44,
        ),
        MigrationModuleSpec(
            module_id="mod-p-billing-client",
            relative_path="services/billing_client.py",
            migration_priority=82,
            tool_name="write_file",
            payload_field="content",
            path_field="path",
            milestone_label="Migrate billing ledger client with idempotency retry guard",
            line_count=46,
        ),
    ]


def prioritize_migration_modules(
    modules: Sequence[MigrationModuleSpec],
) -> list[MigrationModuleSpec]:
    """Order migration modules strictly by descending migration_priority, then module_id."""
    specs = _coerce_module_specs(modules)
    return sorted(specs, key=lambda m: (-m.migration_priority, m.module_id))


def _render_module_source(spec: MigrationModuleSpec, seed: int) -> str:
    """Generate deterministic multi-line Python module source for a write/edit/patch tool call."""
    class_stem = "".join(part.capitalize() for part in spec.module_id.split("-"))
    lines = [
        f'"""Async migration target: {spec.relative_path} (priority={spec.migration_priority}, seed={seed})."""',
        "",
        "from __future__ import annotations",
        "from dataclasses import dataclass",
        "from typing import Sequence",
        "",
        "@dataclass(frozen=True)",
        f"class {class_stem}Config:",
        f"    priority: int = {spec.migration_priority}",
        f"    timeout_ms: int = {250 + (seed % 100)}",
        "    max_retries: int = 3",
        "",
    ]
    fn_idx = 1
    while len(lines) < spec.line_count:
        lines.extend(
            [
                f"def execute_async_step_{fn_idx}(payload: Sequence[str], ceiling: int = {spec.migration_priority + fn_idx}) -> int:",
                f'    """Validate migrated batch invariant for {spec.module_id} step {fn_idx}."""',
                "    accepted = [item for item in payload if item and len(item) <= ceiling]",
                "    return len(accepted)",
                "",
            ]
        )
        fn_idx += 1
    return "\n".join(lines[: spec.line_count])


def _render_regression_log(regression_key: str, regression_val: str, rng: random.Random) -> str:
    """Generate a 46-line integration test report with a buried midpoint regression failure."""
    total_lines = 46
    midpoint = total_lines // 2
    lines: list[str] = []
    for i in range(1, total_lines + 1):
        dur_ms = rng.randint(12, 240)
        if i == midpoint:
            lines.append(
                f"FAILED tests/integration/test_async_cutover.py::test_timeout_fence "
                f"{regression_key}={regression_val} status=REGRESSION_BLOCKER elapsed_ms={dur_ms}"
            )
        else:
            lines.append(
                f"PASSED tests/integration/test_suite_{i:02d}.py::test_case_{rng.randint(100, 999)} "
                f"assertions={rng.randint(3, 18)} elapsed_ms={dur_ms}"
            )
    return "\n".join(lines)


def _extract_evicted_pointers(messages: Sequence[Message]) -> dict[str, tuple[str, str]]:
    """Return {path: (source, sha256_prefix)} for Stage-2 evicted payloads in messages or checkpoints."""
    found: dict[str, tuple[str, str]] = {}
    for msg in messages:
        if msg.metadata.get("is_checkpoint"):
            parsed_ckpt = parse_rendered_checkpoint(msg)
            for path, desc in parsed_ckpt["file_pointers"].items():
                m_ckpt = _CHECKPOINT_SHA256_RE.search(desc)
                if m_ckpt:
                    found[path] = ("checkpoint_file_pointer", m_ckpt.group(1))
        if msg.role != "assistant":
            continue
        for tc in msg.tool_calls:
            for field_name, val in tc.arguments.items():
                if isinstance(val, str) and val.startswith(EVICTED_ARG_PREFIX):
                    m = _EVICTED_POINTER_RE.match(val)
                    if m:
                        found[m.group("path")] = (field_name, m.group("sha256"))
    return found


def evaluate_migration_oracle(
    active_messages: Sequence[Message],
    prioritized_modules: Sequence[MigrationModuleSpec],
    expected_code_hashes: Mapping[str, str],
    expected_checklist: Sequence[ChecklistItem],
    *,
    expected_objective: str,
    regression_key: str,
    regression_value: str,
    max_context_tokens: int,
    evicted_pointers_observed: Mapping[str, tuple[str, str]] | None = None,
    store: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Independent ground-truth oracle checking file pointers, SHA-256 digests, checklist, and recovery."""
    msg_list = validate_record_sequence(active_messages, "active_messages", min_len=1)
    for idx, msg in enumerate(msg_list):
        if not isinstance(msg, Message):
            raise ValueError(f"active_messages[{idx}] must be a Message instance")
    modules = _coerce_module_specs(prioritized_modules)
    if not isinstance(expected_code_hashes, Mapping) or not expected_code_hashes:
        raise ValueError("expected_code_hashes must be a non-empty mapping")
    checklist_items = validate_record_sequence(expected_checklist, "expected_checklist", min_len=1)
    for idx, item in enumerate(checklist_items):
        if not isinstance(item, ChecklistItem):
            raise ValueError(f"expected_checklist[{idx}] must be a ChecklistItem")
    objective = validate_non_empty_str(expected_objective, "expected_objective")
    reg_key = validate_non_empty_str(regression_key, "regression_key", single_line=True)
    reg_val = validate_non_empty_str(regression_value, "regression_value", single_line=True)
    budget = validate_strict_int(max_context_tokens, "max_context_tokens", min_value=200)
    if store is not None and not isinstance(store, ArtifactStore):
        raise ValueError(
            f"store must be an ArtifactStore instance or None, got {type(store).__name__}"
        )
    _ = evicted_pointers_observed  # Preserved for signature compatibility; final context verified directly.

    combined_text = "\n".join(m.content for m in msg_list)
    surviving_handles = extract_artifact_handles(combined_text)
    surviving_handle_set = set(surviving_handles)
    final_tokens = estimate_context_tokens(msg_list)
    pair_ok, pair_errors = verify_tool_call_integrity(msg_list)
    objective_retained = objective in combined_text

    # 1. File pointer retention, checklist, and condensed progress parsed from LLM-visible text.
    retained_paths: set[str] = set()
    surviving_checklist: dict[str, bool] = {}
    has_checkpoint = False
    progress_bullets_count = 0
    verified_progress_bullets: list[str] = []

    for msg in msg_list:
        if msg.metadata.get("is_checkpoint"):
            has_checkpoint = True
            parsed_ckpt = parse_rendered_checkpoint(msg)
            retained_paths.update(parsed_ckpt["file_pointers"].keys())
            for task_text, completed in parsed_ckpt["checklist"].items():
                surviving_checklist[task_text] = (
                    surviving_checklist.get(task_text, False) or completed
                )
            progress_bullets_count = max(
                progress_bullets_count, parsed_ckpt["progress_bullets_count"]
            )
            for bullet in parsed_ckpt["verified_progress_bullets"]:
                if bullet not in verified_progress_bullets:
                    verified_progress_bullets.append(bullet)
        else:
            for item in extract_checklist_items_from_message(msg):
                surviving_checklist[item.task] = (
                    surviving_checklist.get(item.task, False) or item.completed
                )
        for tc in msg.tool_calls:
            for key in ALLOWED_PATH_FIELDS:
                val = tc.arguments.get(key)
                if isinstance(val, str) and val.strip():
                    retained_paths.add(val.strip())

    progress_expected_tokens = [
        *(m.relative_path for m in modules),
        *(m.module_id for m in modules),
        *(m.tool_name for m in modules),
        *surviving_handles,
        "list_migration_targets",
        "run_integration_tests",
        "run_verification_check",
    ]
    grounded_progress_bullets_count = (
        count_grounded_progress_bullets(verified_progress_bullets, progress_expected_tokens)
        if has_checkpoint
        else 0
    )
    progress_history_retained = (
        (progress_bullets_count >= 1 and grounded_progress_bullets_count >= 1)
        if has_checkpoint
        else False
    )

    expected_paths = {m.relative_path for m in modules}
    matched_paths = sorted(expected_paths & retained_paths)
    file_pointer_retention_rate = clamp_ratio(len(matched_paths) / len(expected_paths))

    # 2. Cryptographic SHA-256 verification strictly from final active_messages (checkpoint
    #    Workspace File Pointers and any remaining Stage-2 evicted tool-call arguments).
    final_context_ptrs = _extract_evicted_pointers(msg_list)
    sha256_verified_paths: list[str] = []
    for path in sorted(expected_paths):
        expected_hash = expected_code_hashes.get(path)
        observed = final_context_ptrs.get(path)
        if expected_hash and observed and observed[1] == expected_hash:
            sha256_verified_paths.append(path)
    final_context_sha256_verified_count = len(sha256_verified_paths)

    # 3. Checklist retention and exact completed/pending accuracy.
    checklist_matches = sum(
        1
        for item in checklist_items
        if item.task in surviving_checklist and surviving_checklist[item.task] == item.completed
    )
    checklist_retention_rate = clamp_ratio(checklist_matches / len(checklist_items))

    # 4. Regression ID recovery via surviving artifact handles (tiered) or active text (baseline).
    leaked_inline = f"{reg_key}={reg_val}" in combined_text
    recovered_val: str | None = None
    matched_handle: str | None = None
    matched_line: int | None = None
    val_re = re.compile(rf"\b{re.escape(reg_key)}=([A-Za-z0-9._:-]+)")

    if store is not None:
        for handle in surviving_handles:
            if not store.has_handle(handle):
                continue
            raw_hits = store.grep_artifacts(rf"\b{re.escape(reg_key)}=", handle=handle)
            hits = [
                hit
                for hit in raw_hits
                if hit.handle == handle and hit.handle in surviving_handle_set
            ]
            if hits:
                hit = hits[0]
                matched_handle = hit.handle
                matched_line = hit.line_number
                window = store.read_artifact(
                    hit.handle,
                    start_line=max(1, hit.line_number - 1),
                    end_line=hit.line_number + 1,
                )
                m = val_re.search(window)
                if m:
                    recovered_val = m.group(1)
                break
        regression_recovered = (recovered_val == reg_val) and (not leaked_inline)
    else:
        m = val_re.search(combined_text)
        if m:
            recovered_val = m.group(1)
        regression_recovered = recovered_val == reg_val

    within_budget = final_tokens <= budget
    return {
        "final_tokens": final_tokens,
        "within_token_budget": within_budget,
        "tool_pair_integrity_valid": pair_ok,
        "tool_pair_errors": list(pair_errors),
        "objective_retained": objective_retained,
        "retained_file_paths": matched_paths,
        "file_pointer_retention_rate": round(file_pointer_retention_rate, 4),
        "sha256_verified_paths": sha256_verified_paths,
        "sha256_verified_count": final_context_sha256_verified_count,
        "final_context_sha256_verified_count": final_context_sha256_verified_count,
        "checklist_matches": checklist_matches,
        "checklist_total": len(checklist_items),
        "checklist_retention_rate": round(checklist_retention_rate, 4),
        "progress_bullets_count": progress_bullets_count,
        "grounded_progress_bullets_count": grounded_progress_bullets_count,
        "progress_history_retained": progress_history_retained,
        "regression_recovered": regression_recovered,
        "regression_recovered_value": recovered_val,
        "regression_handle": matched_handle,
        "regression_line": matched_line,
        "regression_leaked_inline": leaked_inline,
        "passed": (
            within_budget
            and pair_ok
            and objective_retained
            and file_pointer_retention_rate == 1.0
            and checklist_retention_rate == 1.0
            and regression_recovered
            and (progress_history_retained if has_checkpoint else True)
            and (final_context_sha256_verified_count >= 1 if (store is not None and has_checkpoint) else True)
        ),
    }


def _estimate_stage1_offloaded_turn_tokens(turn_msgs: Sequence[Message]) -> int:
    """Measure exact post-Stage-1 token count for a single turn without touching disk."""
    simulated: list[Message] = []
    for msg in turn_msgs:
        cloned = msg.clone()
        if cloned.role == "tool":
            raw_bytes = cloned.content.encode("utf-8")
            tok_est = estimate_text_tokens(cloned.content)
            if tok_est > 180 or len(raw_bytes) > 700:
                digest = hashlib.sha256(raw_bytes).hexdigest()
                rec = ArtifactRecord(
                    handle=f"artifact://{digest[:16]}",
                    artifact_id=digest[:16],
                    sha256=digest,
                    tool_name=cloned.tool_name or "tool",
                    call_id=cloned.tool_call_id or "",
                    byte_size=len(raw_bytes),
                    line_count=len(cloned.content.splitlines()),
                    token_estimate=tok_est,
                    blob_path="",
                )
                cloned.content = build_offload_preview(
                    rec,
                    cloned.content,
                    head_lines=3,
                    tail_lines=3,
                    max_line_chars=140,
                )
        simulated.append(cloned)
    return estimate_context_tokens(simulated)


def _estimate_stage2_evicted_write_turn_tokens(
    turn_msgs: Sequence[Message],
    spec: MigrationModuleSpec,
    source_code: str,
) -> int:
    """Measure exact post-Stage-2 token count for a module write turn."""
    cloned_turn = [m.clone() for m in turn_msgs]
    raw_bytes = source_code.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    pointer = (
        f'{EVICTED_ARG_PREFIX}path="{spec.relative_path}" field="{spec.payload_field}" '
        f"bytes={len(raw_bytes)} lines={len(source_code.splitlines())} sha256={digest[:16]}]"
    )
    for msg in cloned_turn:
        if msg.role == "assistant":
            for tc in msg.tool_calls:
                if spec.payload_field in tc.arguments:
                    tc.arguments[spec.payload_field] = pointer
    return estimate_context_tokens(cloned_turn)


def _make_verification_turn(
    v_idx: int,
    check_name: str,
    cmd: str,
    out_summary: str,
    seed: int,
) -> list[Message]:
    cid = f"mig_v{v_idx:02d}_{check_name}"
    verbose_diag = (
        f"check={check_name} cmd={cmd} result=PASS {out_summary} "
        f"worker_pool=async-v2 heartbeat_epoch={7100 + v_idx * 13} "
        f"memory_mb={64 + v_idx * 3} gc_pauses=0 canary_gate=open "
        f"audit_trace=mig-ver-{seed}-{v_idx:02d} latency_budget_ms=120"
    )
    return [
        Message(
            role="assistant",
            content=(
                f"Executing post-migration verification step {v_idx} ({check_name}) "
                f"to confirm migrated async services preserve latency, backpressure, "
                f"and idempotency SLAs before canary sign-off."
            ),
            tool_calls=[
                ToolCall(
                    call_id=cid,
                    name="run_verification_check",
                    arguments={"check": check_name, "command": cmd},
                )
            ],
        ),
        Message(
            role="tool",
            tool_call_id=cid,
            tool_name="run_verification_check",
            content=verbose_diag,
        ),
    ]


def _build_migration_scenario(
    prioritized: Sequence[MigrationModuleSpec],
    *,
    protected: int = 2,
    trigger_ratio: float,
    explicit_budget: int | None,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed + 202)
    regression_key = "REGRESSION_CASE_ID"
    regression_value = f"REG-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
    final_gate_task = FINAL_GATE_TASK

    objective = (
        "MIGRATION-ASYNC-2026: Refactor prioritized service modules to typed async I/O "
        "in priority order, preserve workspace file pointers and exact SHA-256 edit "
        "digests, resolve the buried baseline regression failure, and track sign-off."
    )
    system_msg = Message(
        role="system",
        content=(
            "You are a senior refactoring engineer migrating modules to async I/O. "
            "Use write_file/edit_file/patch_file, track checklist milestones, and preserve handles."
        ),
    )

    all_tasks = [m.milestone_label for m in prioritized] + [final_gate_task]

    def _render_checklist(done_count: int) -> str:
        rows = ["Migration checklist:"]
        for i, label in enumerate(all_tasks, start=1):
            mark = "x" if i <= done_count else " "
            rows.append(f"- [{mark}] {label}")
        return "\n".join(rows)

    turns: list[list[Message]] = [
        [
            Message(role="user", content=objective, metadata={"is_objective": True}),
            Message(
                role="assistant",
                content=f"Starting prioritized async client migration.\n{_render_checklist(0)}",
                tool_calls=[
                    ToolCall(
                        call_id="mig_t01_inventory",
                        name="list_migration_targets",
                        arguments={"targets": [m.relative_path for m in prioritized]},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="mig_t01_inventory",
                tool_name="list_migration_targets",
                content=f"discovered={len(prioritized)} baseline_status=sync_legacy",
            ),
        ]
    ]

    reg_log = _render_regression_log(regression_key, regression_value, rng)
    turns.append(
        [
            Message(
                role="assistant",
                content="Running baseline integration test suite before modifying service modules.",
                tool_calls=[
                    ToolCall(
                        call_id="mig_t02_baseline_tests",
                        name="run_integration_tests",
                        arguments={"suite": "async_cutover_baseline"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="mig_t02_baseline_tests",
                tool_name="run_integration_tests",
                content=reg_log,
            ),
        ]
    )

    expected_code_hashes: dict[str, str] = {}
    generated_sources: dict[str, str] = {}
    write_turn_indices: list[int] = []
    evicted_write_tokens: list[int] = []
    for idx, spec in enumerate(prioritized, start=1):
        source_code = _render_module_source(spec, seed)
        generated_sources[spec.relative_path] = source_code
        expected_code_hashes[spec.relative_path] = hashlib.sha256(
            source_code.encode("utf-8")
        ).hexdigest()[:16]
        cid = f"mig_w{idx:02d}_{spec.module_id}"
        write_turn_indices.append(len(turns))
        write_turn = [
            Message(
                role="assistant",
                content=(
                    f"Applying priority-{spec.migration_priority} migration to "
                    f"{spec.relative_path} via {spec.tool_name}.\n"
                    f"- [x] {spec.milestone_label}"
                ),
                tool_calls=[
                    ToolCall(
                        call_id=cid,
                        name=spec.tool_name,
                        arguments={
                            spec.path_field: spec.relative_path,
                            spec.payload_field: source_code,
                        },
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id=cid,
                tool_name=spec.tool_name,
                content=(
                    f"updated {spec.relative_path} bytes={len(source_code.encode('utf-8'))} "
                    f"syntax_ok=true"
                ),
            ),
        ]
        turns.append(write_turn)
        evicted_write_tokens.append(
            _estimate_stage2_evicted_write_turn_tokens(write_turn, spec, source_code)
        )

    verify_checks = (
        ("typecheck_strict", "mypy --strict services/", f"strict_errors=0 checked_modules={len(prioritized)}"),
        ("lint_async_rules", "ruff check services/ --select ASYNC", "violations=0 warnings=0"),
        ("contract_schema_diff", "verify_openapi_contracts --mode async", "breaking_changes=0 schemas=12"),
        ("connection_pool_soak", "soak_test_pool --concurrency 64", "leaked_sockets=0 p99_ms=14.2"),
        ("retry_idempotency_check", "verify_idempotency_keys --retries 3", "duplicates=0 ack_rate=1.000"),
        ("circuit_breaker_chaos", "chaos_probe --fault timeout_50ms", "fallback_ok=true error_pct=0.00"),
        ("trace_context_audit", "verify_otel_propagation --hops 5", "orphaned_spans=0 propagation=100pct"),
        ("canary_rollout_dryrun", "canary_check --region us-west-2", "error_budget_burn=0.01 ready=pending_signoff"),
    )
    for v_idx, (check_name, cmd, out_summary) in enumerate(verify_checks, start=1):
        turns.append(_make_verification_turn(v_idx, check_name, cmd, out_summary, seed))

    if explicit_budget is None:
        # Turn 0 yields 2 atomic units ([user], [assistant+tool]); Turn 1 yields 1 unit;
        # Turn 2 (W1) is unit index 3. At turn index k = 2 + protected, W1 is the very first
        # write turn to slide outside the trailing `protected` atomic turn window.
        t_prefix_0 = estimate_context_tokens([system_msg, *turns[0]])
        t_prefix_1 = _estimate_stage1_offloaded_turn_tokens(turns[1])
        first_eligible_turn_idx = 2 + protected
        t_before_k = t_prefix_0 + t_prefix_1 + sum(
            estimate_context_tokens(turns[i]) for i in range(2, first_eligible_turn_idx)
        )
        t_at_k = t_before_k + estimate_context_tokens(turns[first_eligible_turn_idx])
        savings_w1 = estimate_context_tokens(turns[2]) - evicted_write_tokens[0]
        t_after_evict_w1 = t_at_k - savings_w1

        lower_thresh = max(t_before_k, t_after_evict_w1)
        upper_thresh = max(lower_thresh, t_at_k - 1)
        target_threshold = min(
            upper_thresh,
            lower_thresh + max(1, (upper_thresh - lower_thresh) // 3),
        )
        budget = max(800, math.ceil(target_threshold / trigger_ratio))
        while budget > 800 and int(budget * trigger_ratio) >= t_at_k:
            budget -= 1

        # Ensure post-write verification turns cleanly push non-evictable context past the
        # Stage-3 threshold AFTER Stage 2 has evicted historical writes, for any module count
        # or protected window size.
        stage3_threshold = int(budget * trigger_ratio)
        first_verify_idx = 2 + len(prioritized)
        non_evictable_tokens = (
            t_prefix_0
            + t_prefix_1
            + sum(evicted_write_tokens)
            + sum(estimate_context_tokens(turns[i]) for i in range(first_verify_idx, len(turns)))
        )
        extra_v_idx = len(verify_checks)
        sample_extra_turn = _make_verification_turn(
            extra_v_idx + 1,
            f"canary_shard_soak_{extra_v_idx + 1:02d}",
            f"canary_soak --shard {extra_v_idx + 1:02d} --modules {len(prioritized)}",
            f"checked_modules={len(prioritized)} error_budget_burn=0.01 ready=pending_signoff",
            seed,
        )
        per_check_tokens = max(1, estimate_context_tokens(sample_extra_turn))
        deficit_tokens = max(0, (stage3_threshold + 180) - non_evictable_tokens)
        needed_for_tokens = math.ceil(deficit_tokens / per_check_tokens) + 4
        needed_for_protected = max(0, (protected + 1) - (len(turns) - first_verify_idx))
        max_extra_checks = max(
            80,
            needed_for_tokens,
            needed_for_protected,
            int((stage3_threshold + 600) // 75) + 16,
        )
        while (
            (non_evictable_tokens <= stage3_threshold + 180 or (len(turns) - first_verify_idx) < protected + 1)
            and extra_v_idx < len(verify_checks) + max_extra_checks
        ):
            extra_v_idx += 1
            extra_turn = _make_verification_turn(
                extra_v_idx,
                f"canary_shard_soak_{extra_v_idx:02d}",
                f"canary_soak --shard {extra_v_idx:02d} --modules {len(prioritized)}",
                f"checked_modules={len(prioritized)} error_budget_burn=0.01 ready=pending_signoff",
                seed,
            )
            turns.append(extra_turn)
            non_evictable_tokens += estimate_context_tokens(extra_turn)
    else:
        budget = explicit_budget

    expected_checklist = [
        ChecklistItem(task=m.milestone_label, completed=True) for m in prioritized
    ] + [ChecklistItem(task=final_gate_task, completed=False)]

    return {
        "objective": objective,
        "system_msg": system_msg,
        "turns": turns,
        "budget": budget,
        "expected_code_hashes": expected_code_hashes,
        "generated_sources": generated_sources,
        "write_turn_indices": write_turn_indices,
        "expected_checklist": expected_checklist,
        "regression_key": regression_key,
        "regression_value": regression_value,
    }


def _execute_migration_tiered_in_store(
    prioritized: Sequence[MigrationModuleSpec],
    scenario: Mapping[str, Any],
    *,
    store_dir: str | Path,
    protected: int,
    trigger_ratio: float,
) -> dict[str, Any]:
    budget = scenario["budget"]
    turns = scenario["turns"]
    system_msg = scenario["system_msg"]
    generated_sources = scenario["generated_sources"]

    stage2_absorbed_before_stage3 = False
    first_stage2_eviction_turn: int | None = None
    first_stage3_compaction_turn: int | None = None
    protected_writes_checked_events = 0
    protected_recent_violated = False

    store = ArtifactStore(store_dir)
    config = CompressorConfig(
        max_context_tokens=budget,
        stage1_tool_token_threshold=180,
        stage1_tool_byte_threshold=700,
        stage1_preview_head_lines=3,
        stage1_preview_tail_lines=3,
        stage2_trigger_ratio=trigger_ratio,
        stage2_min_arg_bytes=200,
        stage3_trigger_ratio=trigger_ratio,
        protected_recent_turns=protected,
        min_protected_turns=1,
        stage3_max_summary_bullets=5,
    )
    compressor = TieredContextCompressor(
        store=store,
        config=config,
        summarizer=DeterministicExtractiveSummarizer(),
    )

    active: list[Message] = [system_msg.clone()]
    for turn_idx, turn_msgs in enumerate(turns):
        turn_number = turn_idx + 1
        active.extend(m.clone() for m in turn_msgs)
        res = compressor.compress(active)
        active = res.messages

        if res.metrics.stage3_triggered and first_stage3_compaction_turn is None:
            first_stage3_compaction_turn = turn_number

        if res.metrics.stage2_triggered and res.metrics.stage2_evicted_count > 0:
            if first_stage2_eviction_turn is None:
                first_stage2_eviction_turn = turn_number

            if not res.metrics.stage3_triggered and compressor.cumulative.stage3_compactions == 0:
                stage2_absorbed_before_stage3 = True

            # Verify every write-tool call inside the full trailing `protected` atomic turn
            # window (using the exact same partition_conversation boundary logic as Stage 2)
            # still holds its verbatim generated source payload.
            _sys, _ckpt, active_units = partition_conversation(active)
            protected_units = active_units[-protected:] if protected > 0 else []
            protected_writes_in_pass = 0
            for unit in protected_units:
                for msg in unit.messages:
                    if msg.role != "assistant" or not msg.tool_calls:
                        continue
                    for tc in msg.tool_calls:
                        if tc.name.lower() not in ALLOWED_WRITE_TOOLS:
                            continue
                        target_path: str | None = None
                        for pkey in ALLOWED_PATH_FIELDS:
                            pval = tc.arguments.get(pkey)
                            if isinstance(pval, str) and pval.strip():
                                target_path = pval.strip()
                                break
                        if target_path is None or target_path not in generated_sources:
                            continue
                        expected_verbatim = generated_sources[target_path]
                        for fkey in ALLOWED_PAYLOAD_FIELDS:
                            if fkey in tc.arguments:
                                protected_writes_in_pass += 1
                                if tc.arguments[fkey] != expected_verbatim:
                                    protected_recent_violated = True
            if protected_writes_in_pass > 0:
                protected_writes_checked_events += 1

    protected_recent_preserved = (
        protected_writes_checked_events > 0 and not protected_recent_violated
    )

    tiered_oracle = evaluate_migration_oracle(
        active,
        prioritized,
        scenario["expected_code_hashes"],
        scenario["expected_checklist"],
        expected_objective=scenario["objective"],
        regression_key=scenario["regression_key"],
        regression_value=scenario["regression_value"],
        max_context_tokens=budget,
        store=store,
    )

    return {
        "oracle": tiered_oracle,
        "cumulative": compressor.cumulative,
        "stage2_absorbed_before_stage3": stage2_absorbed_before_stage3,
        "first_stage2_eviction_turn": first_stage2_eviction_turn,
        "first_stage3_compaction_turn": first_stage3_compaction_turn,
        "protected_recent_preserved": protected_recent_preserved,
        "protected_writes_checked_events": protected_writes_checked_events,
    }


def _execute_migration_tiered(
    prioritized: Sequence[MigrationModuleSpec],
    scenario: Mapping[str, Any],
    *,
    protected: int,
    trigger_ratio: float,
    store_dir: str | Path | None = None,
) -> dict[str, Any]:
    if store_dir is not None:
        return _execute_migration_tiered_in_store(
            prioritized,
            scenario,
            store_dir=store_dir,
            protected=protected,
            trigger_ratio=trigger_ratio,
        )
    with tempfile.TemporaryDirectory(prefix="tco_uc_migration_") as tmp_dir:
        return _execute_migration_tiered_in_store(
            prioritized,
            scenario,
            store_dir=tmp_dir,
            protected=protected,
            trigger_ratio=trigger_ratio,
        )


def _execute_migration_baseline(
    prioritized: Sequence[MigrationModuleSpec],
    scenario: Mapping[str, Any],
) -> dict[str, Any]:
    budget = scenario["budget"]
    baseline_run = run_sliding_window_baseline(
        scenario["system_msg"],
        scenario["turns"],
        max_context_tokens=budget,
        tool_clip_token_threshold=180,
        clip_head_lines=3,
        clip_tail_lines=3,
    )
    baseline_oracle = evaluate_migration_oracle(
        baseline_run["messages"],
        prioritized,
        scenario["expected_code_hashes"],
        scenario["expected_checklist"],
        expected_objective=scenario["objective"],
        regression_key=scenario["regression_key"],
        regression_value=scenario["regression_value"],
        max_context_tokens=budget,
        evicted_pointers_observed={},
        store=None,
    )
    return {
        "oracle": baseline_oracle,
        "dropped_units": baseline_run["dropped_units"],
    }


def build_benchmark_spec(*, seed: int = 42) -> dict[str, Any]:
    """Prepare matched tiered and sliding-window callables for offline benchmarking."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    protected = 2
    trigger_ratio = 0.80
    prioritized = prioritize_migration_modules(default_migration_modules(seed=validated_seed))
    scenario = _build_migration_scenario(
        prioritized,
        protected=protected,
        trigger_ratio=trigger_ratio,
        explicit_budget=None,
        seed=validated_seed,
    )
    summary = run_multi_file_migration(
        prioritized,
        protected_recent_turns=protected,
        stage2_trigger_ratio=trigger_ratio,
        seed=validated_seed,
    )
    return {
        "slug": SLUG,
        "baseline_name": "sliding_window_truncation",
        "quality_metrics": dict(summary["metrics"]),
        "run_tiered": lambda: _execute_migration_tiered(
            prioritized,
            scenario,
            protected=protected,
            trigger_ratio=trigger_ratio,
        ),
        "run_tiered_in_dir": lambda store_dir: _execute_migration_tiered(
            prioritized,
            scenario,
            protected=protected,
            trigger_ratio=trigger_ratio,
            store_dir=store_dir,
        ),
        "run_baseline": lambda: _execute_migration_baseline(prioritized, scenario),
    }


def run_multi_file_migration(
    modules: Sequence[MigrationModuleSpec | Mapping[str, Any]] | None = None,
    *,
    protected_recent_turns: int = 2,
    stage2_trigger_ratio: float = 0.80,
    max_context_tokens: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the multi-file refactoring session and compare tiered offloading vs. sliding window."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    protected = validate_strict_int(protected_recent_turns, "protected_recent_turns", min_value=1, max_value=4)
    trigger_ratio = validate_strict_float(
        stage2_trigger_ratio,
        "stage2_trigger_ratio",
        min_value=0.50,
        max_value=0.95,
    )
    if max_context_tokens is not None:
        explicit_budget: int | None = validate_strict_int(
            max_context_tokens, "max_context_tokens", min_value=800, max_value=50000
        )
    else:
        explicit_budget = None

    raw_specs = (
        default_migration_modules(seed=validated_seed)
        if modules is None
        else _coerce_module_specs(modules)
    )
    prioritized = prioritize_migration_modules(raw_specs)

    scenario = _build_migration_scenario(
        prioritized,
        protected=protected,
        trigger_ratio=trigger_ratio,
        explicit_budget=explicit_budget,
        seed=validated_seed,
    )
    budget = scenario["budget"]
    raw_messages = [scenario["system_msg"], *(m for turn in scenario["turns"] for m in turn)]
    raw_tokens = estimate_context_tokens(raw_messages)

    tiered_exec = _execute_migration_tiered(
        prioritized,
        scenario,
        protected=protected,
        trigger_ratio=trigger_ratio,
    )
    tiered_oracle = tiered_exec["oracle"]
    stage2_absorbed_before_stage3 = tiered_exec["stage2_absorbed_before_stage3"]
    first_stage2_eviction_turn = tiered_exec["first_stage2_eviction_turn"]
    first_stage3_compaction_turn = tiered_exec["first_stage3_compaction_turn"]
    protected_recent_preserved = tiered_exec["protected_recent_preserved"]
    cum = tiered_exec["cumulative"]

    baseline_exec = _execute_migration_baseline(prioritized, scenario)
    baseline_oracle = baseline_exec["oracle"]

    token_reduction = clamp_ratio(
        (raw_tokens - tiered_oracle["final_tokens"]) / raw_tokens if raw_tokens > 0 else 0.0
    )
    pointer_advantage = round(
        tiered_oracle["file_pointer_retention_rate"]
        - baseline_oracle["file_pointer_retention_rate"],
        4,
    )
    checklist_advantage = round(
        tiered_oracle["checklist_retention_rate"]
        - baseline_oracle["checklist_retention_rate"],
        4,
    )

    stage2_preceded_stage3 = (
        first_stage2_eviction_turn is not None
        and first_stage3_compaction_turn is not None
        and first_stage2_eviction_turn < first_stage3_compaction_turn
    )
    min_required_evictions = max(1, len(prioritized) - protected)

    metrics = {
        "raw_tokens": raw_tokens,
        "configured_budget_tokens": budget,
        "tiered_final_tokens": tiered_oracle["final_tokens"],
        "baseline_final_tokens": baseline_oracle["final_tokens"],
        "token_reduction_ratio": round(token_reduction, 4),
        "stage1_offloads": cum.stage1_offloads,
        "stage2_evictions": cum.stage2_evictions,
        "stage2_tokens_saved": cum.stage2_tokens_saved,
        "stage2_absorbed_before_stage3": stage2_absorbed_before_stage3,
        "first_stage2_eviction_turn": first_stage2_eviction_turn,
        "first_stage3_compaction_turn": first_stage3_compaction_turn,
        "stage2_sha256_verified_count": tiered_oracle["sha256_verified_count"],
        "final_context_sha256_verified_count": tiered_oracle["final_context_sha256_verified_count"],
        "protected_recent_preserved": protected_recent_preserved,
        "stage3_compactions": cum.stage3_compactions,
        "progress_bullets_count": tiered_oracle["progress_bullets_count"],
        "grounded_progress_bullets_count": tiered_oracle["grounded_progress_bullets_count"],
        "progress_history_retained": tiered_oracle["progress_history_retained"],
        "tiered_file_pointer_retention_rate": tiered_oracle["file_pointer_retention_rate"],
        "baseline_file_pointer_retention_rate": baseline_oracle["file_pointer_retention_rate"],
        "file_pointer_advantage": pointer_advantage,
        "tiered_checklist_retention_rate": tiered_oracle["checklist_retention_rate"],
        "baseline_checklist_retention_rate": baseline_oracle["checklist_retention_rate"],
        "checklist_advantage": checklist_advantage,
        "tiered_regression_recovered": tiered_oracle["regression_recovered"],
        "baseline_regression_recovered": baseline_oracle["regression_recovered"],
        "tiered_objective_retained": tiered_oracle["objective_retained"],
        "baseline_objective_retained": baseline_oracle["objective_retained"],
        "tool_pair_integrity_valid": tiered_oracle["tool_pair_integrity_valid"],
        "within_token_budget": tiered_oracle["within_token_budget"],
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "prioritized_module_ids": [m.module_id for m in prioritized],
            "retained_file_paths": list(tiered_oracle["retained_file_paths"]),
            "sha256_verified_paths": list(tiered_oracle["sha256_verified_paths"]),
            "first_stage2_eviction_turn": first_stage2_eviction_turn,
            "first_stage3_compaction_turn": first_stage3_compaction_turn,
            "regression_handle": tiered_oracle["regression_handle"],
            "regression_line": tiered_oracle["regression_line"],
            "baseline_dropped_units": baseline_exec["dropped_units"],
            "passed": bool(
                tiered_oracle["passed"]
                and stage2_absorbed_before_stage3
                and stage2_preceded_stage3
                and protected_recent_preserved
                and cum.stage2_evictions >= min_required_evictions
                and tiered_oracle["final_context_sha256_verified_count"] >= min_required_evictions
                and cum.stage3_compactions >= 1
            ),
        },
    }
