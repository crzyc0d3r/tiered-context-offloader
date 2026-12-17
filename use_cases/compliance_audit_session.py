"""Use Case 3: Long-Horizon Compliance & Contract Audit Under Multi-Cycle Compaction.

Demonstrates multi-cycle Stage-3 boundary-safe compaction (3+ consecutive
compaction cycles) combined with Stage-1 contract exhibit offloading, Stage-2
exception-memo write eviction, and parallel multi-tool atomic turns. Verifies
that the original regulatory audit mandate, exact open/cleared compliance
checklist items, and all exhibit artifact handles survive without goal drift,
compared against a fair sliding-window truncation baseline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    verify_tool_call_integrity,
)
from tiered_context_offloader.compressor import extract_checklist_items_from_message

from ._common import (
    KEY_PATTERN,
    VALUE_PATTERN,
    clamp_ratio,
    count_grounded_progress_bullets,
    parse_rendered_checkpoint,
    run_sliding_window_baseline,
    validate_identifier,
    validate_non_empty_str,
    validate_record_sequence,
    validate_strict_int,
)

SLUG = "compliance_audit_session"
TITLE = "Long-Horizon Compliance & Contract Audit Under Multi-Cycle Compaction"
SUMMARY = (
    "Sustains 3+ consecutive Stage-3 compaction cycles over multi-wave vendor "
    "contract exhibits and parallel control checks while preserving the audit "
    "mandate, open/cleared checklist states, and 100% clause-evidence recovery."
)


@dataclass(frozen=True)
class AuditExhibitSpec:
    """Validated specification for a vendor contract exhibit audited for compliance."""

    exhibit_id: str
    control_domain: str
    risk_weight: int
    clause_key: str
    clause_code: str
    control_cleared: bool
    checklist_item: str
    exhibit_lines: int = 44

    def __post_init__(self) -> None:
        object.__setattr__(self, "exhibit_id", validate_identifier(self.exhibit_id, "exhibit_id"))
        object.__setattr__(
            self,
            "control_domain",
            validate_non_empty_str(self.control_domain, "control_domain", single_line=True),
        )
        object.__setattr__(
            self,
            "risk_weight",
            validate_strict_int(self.risk_weight, "risk_weight", min_value=1, max_value=100),
        )
        object.__setattr__(
            self,
            "clause_key",
            validate_identifier(self.clause_key, "clause_key", pattern=KEY_PATTERN),
        )
        object.__setattr__(
            self,
            "clause_code",
            validate_identifier(self.clause_code, "clause_code", pattern=VALUE_PATTERN),
        )
        if not isinstance(self.control_cleared, bool):
            raise ValueError(
                f"control_cleared must be a bool, got {type(self.control_cleared).__name__}"
            )
        object.__setattr__(
            self,
            "checklist_item",
            validate_non_empty_str(self.checklist_item, "checklist_item", single_line=True),
        )
        object.__setattr__(
            self,
            "exhibit_lines",
            validate_strict_int(self.exhibit_lines, "exhibit_lines", min_value=24, max_value=160),
        )


def _coerce_exhibit_specs(
    exhibits: Sequence[AuditExhibitSpec | Mapping[str, Any]],
) -> list[AuditExhibitSpec]:
    items = validate_record_sequence(exhibits, "exhibits", min_len=3)
    parsed: list[AuditExhibitSpec] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    seen_tasks: set[str] = set()
    for idx, entry in enumerate(items):
        if isinstance(entry, AuditExhibitSpec):
            spec = entry
        elif isinstance(entry, Mapping):
            allowed = {
                "exhibit_id",
                "control_domain",
                "risk_weight",
                "clause_key",
                "clause_code",
                "control_cleared",
                "checklist_item",
                "exhibit_lines",
            }
            unknown = set(entry.keys()) - allowed
            if unknown:
                raise ValueError(
                    f"exhibits[{idx}] has unexpected fields: {sorted(unknown, key=repr)}"
                )
            required = {
                "exhibit_id",
                "control_domain",
                "risk_weight",
                "clause_key",
                "clause_code",
                "control_cleared",
                "checklist_item",
            }
            missing = required - set(entry.keys())
            if missing:
                raise ValueError(f"exhibits[{idx}] missing required fields: {sorted(missing)}")
            spec = AuditExhibitSpec(
                exhibit_id=entry["exhibit_id"],
                control_domain=entry["control_domain"],
                risk_weight=entry["risk_weight"],
                clause_key=entry["clause_key"],
                clause_code=entry["clause_code"],
                control_cleared=entry["control_cleared"],
                checklist_item=entry["checklist_item"],
                exhibit_lines=entry.get("exhibit_lines", 44),
            )
        else:
            raise ValueError(
                f"exhibits[{idx}] must be AuditExhibitSpec or mapping, got {type(entry).__name__}"
            )

        if spec.exhibit_id in seen_ids:
            raise ValueError(f"Duplicate exhibit_id detected: {spec.exhibit_id!r}")
        if spec.clause_key in seen_keys:
            raise ValueError(f"Duplicate clause_key detected: {spec.clause_key!r}")
        norm_task = " ".join(spec.checklist_item.lower().split())
        if norm_task in seen_tasks:
            raise ValueError(f"Duplicate checklist_item detected: {spec.checklist_item!r}")
        seen_ids.add(spec.exhibit_id)
        seen_keys.add(spec.clause_key)
        seen_tasks.add(norm_task)
        parsed.append(spec)
    return parsed


def default_audit_exhibits(seed: int = 42) -> list[AuditExhibitSpec]:
    """Build deterministic compliance exhibits with IDs counter-lexicographic to risk_weight."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    rng = random.Random(validated_seed)

    def _code(prefix: str) -> str:
        return f"{prefix}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"

    return [
        AuditExhibitSpec(
            exhibit_id="EXH-K2-ENCRYPTION",
            control_domain="Data-at-Rest Encryption",
            risk_weight=74,
            clause_key="CLAUSE_KMS_ROTATION",
            clause_code=_code("KMS"),
            control_cleared=True,
            checklist_item="Confirm KMS customer-managed key rotation policy in Exhibit K2",
            exhibit_lines=44,
        ),
        AuditExhibitSpec(
            exhibit_id="EXH-Z9-SUBPROCESSOR",
            control_domain="Subprocessor Governance",
            risk_weight=96,
            clause_key="CLAUSE_SUBPROC_NOTICE",
            clause_code=_code("SUB"),
            control_cleared=False,
            checklist_item="Resolve 30-day subprocessor objection gap in Exhibit Z9",
            exhibit_lines=46,
        ),
        AuditExhibitSpec(
            exhibit_id="EXH-B1-RETENTION",
            control_domain="Log Retention & Deletion",
            risk_weight=52,
            clause_key="CLAUSE_PURGE_WINDOW",
            clause_code=_code("PRG"),
            control_cleared=True,
            checklist_item="Verify 90-day post-termination data purge SLA in Exhibit B1",
            exhibit_lines=44,
        ),
        AuditExhibitSpec(
            exhibit_id="EXH-R4-BREACH-SLA",
            control_domain="Incident Notification SLA",
            risk_weight=88,
            clause_key="CLAUSE_BREACH_HOURS",
            clause_code=_code("BRH"),
            control_cleared=False,
            checklist_item="Escalate 72-hour breach disclosure exception in Exhibit R4",
            exhibit_lines=46,
        ),
    ]


def rank_audit_exhibits(exhibits: Sequence[AuditExhibitSpec]) -> list[AuditExhibitSpec]:
    """Rank compliance exhibits strictly by descending risk_weight, then exhibit_id."""
    specs = _coerce_exhibit_specs(exhibits)
    return sorted(specs, key=lambda e: (-e.risk_weight, e.exhibit_id))


def _render_contract_exhibit(spec: AuditExhibitSpec, rng: random.Random) -> str:
    """Generate a deterministic multi-line vendor contract exhibit with buried clause citation."""
    midpoint = spec.exhibit_lines // 2
    sections = ("DPA-3.1", "DPA-4.2", "SOC2-CC6.1", "ISO27001-A12", "MSA-11.4")
    lines: list[str] = []
    for idx in range(1, spec.exhibit_lines + 1):
        sec = sections[rng.randrange(len(sections))]
        para = f"{idx:02d}.{rng.randint(1, 9)}"
        if idx == midpoint:
            status = "CLEARED" if spec.control_cleared else "EXCEPTION_OPEN"
            lines.append(
                f"SECTION {sec} PARA {para} [{spec.exhibit_id}] FINDING "
                f"{spec.clause_key}={spec.clause_code} risk_weight={spec.risk_weight} "
                f"status={status} domain={spec.control_domain}"
            )
        else:
            lines.append(
                f"SECTION {sec} PARA {para} [{spec.exhibit_id}] Standard vendor covenant "
                f"article={200 + idx} review_ref=REV-{rng.randint(1000, 9999)} "
                f"jurisdiction=US-EU-DPA attestation_quarter=2026Q3"
            )
    return "\n".join(lines)


def _render_exception_memo(spec: AuditExhibitSpec, seed: int) -> str:
    """Generate a structured compliance finding memo written to workspace (Stage-2 target)."""
    status = "CLEARED" if spec.control_cleared else "OPEN_EXCEPTION"
    lines = [
        f"# Compliance Review Memo: {spec.exhibit_id}",
        f"- Domain: {spec.control_domain}",
        f"- Risk Weight: {spec.risk_weight}/100",
        f"- Status: {status}",
        f"- Audit Seed: {seed}",
        "",
    ]
    for step in range(1, 14):
        lines.append(
            f"Control observation {step:02d}: Audited {spec.exhibit_id} ({spec.control_domain}) "
            f"evidence packet against SOC2 Trust Services Criteria and enterprise DPA annex."
        )
    return "\n".join(lines)


def evaluate_compliance_oracle(
    active_messages: Sequence[Message],
    exhibits: Sequence[AuditExhibitSpec],
    expected_checklist: Sequence[ChecklistItem],
    *,
    expected_objective: str,
    max_context_tokens: int,
    min_compaction_cycles: int,
    observed_compaction_cycle: int,
    store: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Independent ground-truth oracle checking multi-cycle goal/checklist/handle/clause retention."""
    msg_list = validate_record_sequence(active_messages, "active_messages", min_len=1)
    for idx, msg in enumerate(msg_list):
        if not isinstance(msg, Message):
            raise ValueError(f"active_messages[{idx}] must be a Message instance")
    specs = _coerce_exhibit_specs(exhibits)
    checklist_items = validate_record_sequence(expected_checklist, "expected_checklist", min_len=1)
    for idx, item in enumerate(checklist_items):
        if not isinstance(item, ChecklistItem):
            raise ValueError(f"expected_checklist[{idx}] must be a ChecklistItem")
    objective = validate_non_empty_str(expected_objective, "expected_objective")
    budget = validate_strict_int(max_context_tokens, "max_context_tokens", min_value=300)
    min_cycles = validate_strict_int(min_compaction_cycles, "min_compaction_cycles", min_value=1)
    obs_cycle = validate_strict_int(observed_compaction_cycle, "observed_compaction_cycle", min_value=0)
    if store is not None and not isinstance(store, ArtifactStore):
        raise ValueError(
            f"store must be an ArtifactStore instance or None, got {type(store).__name__}"
        )

    combined_text = "\n".join(m.content for m in msg_list)
    surviving_handles = extract_artifact_handles(combined_text)
    surviving_handle_set = set(surviving_handles)
    final_tokens = estimate_context_tokens(msg_list)
    pair_ok, pair_errors = verify_tool_call_integrity(msg_list)
    objective_retained = objective in combined_text

    # 1. Checklist survival, open/cleared fidelity, source hints, and condensed progress.
    surviving_checklist: dict[str, bool] = {}
    has_checkpoint = False
    progress_bullets_count = 0
    verified_progress_bullets: list[str] = []
    rendered_handle_lines: list[str] = []
    for msg in msg_list:
        if msg.metadata.get("is_checkpoint"):
            has_checkpoint = True
            parsed_ckpt = parse_rendered_checkpoint(msg)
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
            rendered_handle_lines.extend(
                parsed_ckpt["sections"].get("Offloaded Artifact Handles", [])
            )
        else:
            for item in extract_checklist_items_from_message(msg):
                surviving_checklist[item.task] = (
                    surviving_checklist.get(item.task, False) or item.completed
                )

    progress_expected_tokens = [
        *(spec.exhibit_id for spec in specs),
        *(spec.clause_key for spec in specs),
        *(f"exhibits/{spec.exhibit_id}.txt" for spec in specs),
        *(f"audit/memos/{spec.exhibit_id.lower()}.md" for spec in specs),
        *surviving_handles,
        "load_audit_scope",
        "fetch_contract_exhibit",
        "verify_control_evidence",
        "query_vendor_attestation",
        "check_signoff_gate",
        "write_file",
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
    exhibit_source_hints_count = (
        sum(
            1
            for spec in specs
            if any(
                f"hint=exhibits/{spec.exhibit_id}.txt" in line
                for line in rendered_handle_lines
            )
        )
        if has_checkpoint
        else 0
    )
    exhibit_source_hints_retained = (
        exhibit_source_hints_count == len(specs) if has_checkpoint else False
    )

    checklist_matches = sum(
        1
        for item in checklist_items
        if item.task in surviving_checklist and surviving_checklist[item.task] == item.completed
    )
    checklist_accuracy = clamp_ratio(checklist_matches / len(checklist_items))

    # 2. Clause citation recovery strictly from surviving handles (tiered) or active text (baseline).
    ranked_specs = rank_audit_exhibits(specs)
    clause_outcomes: list[dict[str, Any]] = []
    for spec in ranked_specs:
        leaked_inline = f"{spec.clause_key}={spec.clause_code}" in combined_text
        recovered_val: str | None = None
        matched_handle: str | None = None
        matched_line: int | None = None
        val_re = re.compile(rf"\b{re.escape(spec.clause_key)}=([A-Za-z0-9._:-]+)")

        if store is not None:
            for handle in surviving_handles:
                if not store.has_handle(handle):
                    continue
                raw_hits = store.grep_artifacts(rf"\b{re.escape(spec.clause_key)}=", handle=handle)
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
            recovered = (recovered_val == spec.clause_code) and (not leaked_inline)
        else:
            m = val_re.search(combined_text)
            if m:
                recovered_val = m.group(1)
            recovered = recovered_val == spec.clause_code

        clause_outcomes.append(
            {
                "exhibit_id": spec.exhibit_id,
                "control_domain": spec.control_domain,
                "risk_weight": spec.risk_weight,
                "control_cleared": spec.control_cleared,
                "clause_key": spec.clause_key,
                "expected_code": spec.clause_code,
                "recovered_code": recovered_val,
                "artifact_handle": matched_handle,
                "matched_line": matched_line,
                "leaked_inline": leaked_inline,
                "recovered": recovered,
            }
        )

    recovered_count = sum(1 for item in clause_outcomes if item["recovered"])
    clause_recovery_rate = clamp_ratio(recovered_count / len(clause_outcomes))

    handles_retained_ratio = 0.0
    if store is not None:
        all_store_handles = set(store.list_handles())
        retained_known = set(surviving_handles) & all_store_handles
        handles_retained_ratio = clamp_ratio(
            len(retained_known) / len(all_store_handles) if all_store_handles else 0.0
        )

    within_budget = final_tokens <= budget
    met_cycle_target = obs_cycle >= min_cycles
    return {
        "final_tokens": final_tokens,
        "within_token_budget": within_budget,
        "tool_pair_integrity_valid": pair_ok,
        "tool_pair_errors": list(pair_errors),
        "objective_retained": objective_retained,
        "checklist_matches": checklist_matches,
        "checklist_total": len(checklist_items),
        "checklist_accuracy": round(checklist_accuracy, 4),
        "progress_bullets_count": progress_bullets_count,
        "grounded_progress_bullets_count": grounded_progress_bullets_count,
        "progress_history_retained": progress_history_retained,
        "exhibit_source_hints_count": exhibit_source_hints_count,
        "exhibit_source_hints_retained": exhibit_source_hints_retained,
        "clause_recovered_count": recovered_count,
        "clause_total": len(clause_outcomes),
        "clause_recovery_rate": round(clause_recovery_rate, 4),
        "handles_retained_ratio": round(handles_retained_ratio, 4),
        "compaction_cycle": obs_cycle,
        "met_cycle_target": met_cycle_target,
        "ranked_exhibit_ids": [item["exhibit_id"] for item in clause_outcomes],
        "ranked_findings": clause_outcomes,
        "passed": (
            within_budget
            and pair_ok
            and objective_retained
            and checklist_accuracy == 1.0
            and clause_recovery_rate == 1.0
            and (handles_retained_ratio == 1.0 if store is not None else True)
            and (met_cycle_target if store is not None else True)
            and (progress_history_retained if has_checkpoint else True)
            and (exhibit_source_hints_retained if (store is not None and has_checkpoint) else True)
        ),
    }


def _build_compliance_scenario(
    specs: Sequence[AuditExhibitSpec],
    *,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed + 303)
    objective = (
        "AUDIT-SOC2-2026-VENDOR-X: Audit every vendor DPA exhibit across multi-cycle "
        "compaction, verify buried compliance clause codes via artifact handles, "
        "separate cleared controls from open legal exceptions, and rank risks."
    )
    system_msg = Message(
        role="system",
        content=(
            "You are a compliance audit agent. Inspect contract exhibits, draft finding "
            "memos, run parallel control checks, and preserve audit checklist fidelity."
        ),
    )

    cleared_ids: set[str] = set()

    def _render_checklist() -> str:
        rows = ["Compliance sign-off checklist:"]
        for spec in specs:
            mark = "x" if spec.exhibit_id in cleared_ids else " "
            rows.append(f"- [{mark}] {spec.checklist_item}")
        return "\n".join(rows)

    turns: list[list[Message]] = [
        [
            Message(role="user", content=objective, metadata={"is_objective": True}),
            Message(
                role="assistant",
                content=f"Initiating SOC2 & DPA multi-exhibit vendor review.\n{_render_checklist()}",
                tool_calls=[
                    ToolCall(
                        call_id="aud_t01_scope",
                        name="load_audit_scope",
                        arguments={"vendor": "vendor-x", "exhibits": [s.exhibit_id for s in specs]},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="aud_t01_scope",
                tool_name="load_audit_scope",
                content=f"vendor=vendor-x framework=SOC2-GDPR exhibits={len(specs)} status=active",
            ),
        ]
    ]

    for idx, spec in enumerate(specs, start=1):
        exhibit_text = _render_contract_exhibit(spec, rng)
        cid_exh = f"aud_w{idx}_exhibit"
        turns.append(
            [
                Message(
                    role="assistant",
                    content=(
                        f"Wave {idx}: retrieving full contract text for {spec.exhibit_id} "
                        f"({spec.control_domain}, risk_weight={spec.risk_weight})."
                    ),
                    tool_calls=[
                        ToolCall(
                            call_id=cid_exh,
                            name="fetch_contract_exhibit",
                            arguments={
                                "exhibit_id": spec.exhibit_id,
                                "path": f"exhibits/{spec.exhibit_id}.txt",
                                "lines": spec.exhibit_lines,
                            },
                        )
                    ],
                ),
                Message(
                    role="tool",
                    tool_call_id=cid_exh,
                    tool_name="fetch_contract_exhibit",
                    content=exhibit_text,
                ),
            ]
        )

        if spec.control_cleared:
            cleared_ids.add(spec.exhibit_id)
            checklist_update = f"\n- [x] {spec.checklist_item}"
        else:
            checklist_update = (
                f"\nOpen exception logged for {spec.exhibit_id}; checklist control remains pending."
            )

        cid_a = f"aud_w{idx}_ctrl"
        cid_b = f"aud_w{idx}_attest"
        turns.append(
            [
                Message(
                    role="assistant",
                    content=(
                        f"Wave {idx}: running parallel control verification and vendor attestation "
                        f"checks for {spec.exhibit_id}.{checklist_update}"
                    ),
                    tool_calls=[
                        ToolCall(
                            call_id=cid_a,
                            name="verify_control_evidence",
                            arguments={"exhibit_id": spec.exhibit_id, "domain": spec.control_domain},
                        ),
                        ToolCall(
                            call_id=cid_b,
                            name="query_vendor_attestation",
                            arguments={"exhibit_id": spec.exhibit_id, "quarter": "2026Q3"},
                        ),
                    ],
                ),
                Message(
                    role="tool",
                    tool_call_id=cid_a,
                    tool_name="verify_control_evidence",
                    content=(
                        f"exhibit={spec.exhibit_id} cleared={str(spec.control_cleared).lower()} "
                        f"risk_weight={spec.risk_weight} reviewer=sec-compliance-bot"
                    ),
                ),
                Message(
                    role="tool",
                    tool_call_id=cid_b,
                    tool_name="query_vendor_attestation",
                    content=(
                        f"exhibit={spec.exhibit_id} soc2_bridge_letter=valid "
                        f"remediation_required={str(not spec.control_cleared).lower()}"
                    ),
                ),
            ]
        )

        memo_path = f"audit/memos/{spec.exhibit_id.lower()}.md"
        memo_body = _render_exception_memo(spec, seed)
        cid_memo = f"aud_w{idx}_memo"
        turns.append(
            [
                Message(
                    role="assistant",
                    content=(
                        f"Wave {idx}: recording formal audit memo for {spec.exhibit_id} "
                        f"at {memo_path} prior to regulatory cross-check."
                    ),
                    tool_calls=[
                        ToolCall(
                            call_id=cid_memo,
                            name="write_file",
                            arguments={"path": memo_path, "content": memo_body},
                        )
                    ],
                ),
                Message(
                    role="tool",
                    tool_call_id=cid_memo,
                    tool_name="write_file",
                    content=f"wrote {memo_path} bytes={len(memo_body.encode('utf-8'))}",
                ),
            ]
        )

    turns.append(
        [
            Message(
                role="assistant",
                content=(
                    "Completed all exhibit reviews and memo filings; checking final legal sign-off "
                    "queue status."
                ),
                tool_calls=[
                    ToolCall(
                        call_id="aud_final_signoff",
                        name="check_signoff_gate",
                        arguments={"vendor": "vendor-x", "exhibits_reviewed": len(specs)},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="aud_final_signoff",
                tool_name="check_signoff_gate",
                content=(
                    f"vendor=vendor-x reviewed={len(specs)} cleared={len(cleared_ids)} "
                    f"open_exceptions={len(specs) - len(cleared_ids)}"
                ),
            ),
        ]
    )

    expected_checklist = [
        ChecklistItem(task=spec.checklist_item, completed=spec.control_cleared) for spec in specs
    ]
    return {
        "objective": objective,
        "system_msg": system_msg,
        "turns": turns,
        "expected_checklist": expected_checklist,
    }


def _execute_compliance_tiered_in_store(
    specs: Sequence[AuditExhibitSpec],
    scenario: Mapping[str, Any],
    *,
    store_dir: str | Path,
    budget: int,
    min_cycles: int,
) -> dict[str, Any]:
    system_msg = scenario["system_msg"]
    turns = scenario["turns"]
    store = ArtifactStore(store_dir)
    config = CompressorConfig(
        max_context_tokens=budget,
        stage1_tool_token_threshold=180,
        stage1_tool_byte_threshold=700,
        stage1_preview_head_lines=3,
        stage1_preview_tail_lines=3,
        stage2_trigger_ratio=0.80,
        stage2_min_arg_bytes=200,
        stage3_trigger_ratio=0.80,
        protected_recent_turns=1,
        min_protected_turns=1,
        stage3_max_summary_bullets=4,
    )
    compressor = TieredContextCompressor(
        store=store,
        config=config,
        summarizer=DeterministicExtractiveSummarizer(),
    )

    active: list[Message] = [system_msg.clone()]
    max_cycle_seen = 0
    all_step_boundaries_valid = True

    for turn_msgs in turns:
        active.extend(m.clone() for m in turn_msgs)
        res = compressor.compress(active)
        active = res.messages
        if res.checkpoint_state is not None:
            max_cycle_seen = max(max_cycle_seen, res.checkpoint_state.compaction_cycle)
        step_ok, _errs = verify_tool_call_integrity(active)
        if not step_ok:
            all_step_boundaries_valid = False

    tiered_oracle = evaluate_compliance_oracle(
        active,
        specs,
        scenario["expected_checklist"],
        expected_objective=scenario["objective"],
        max_context_tokens=budget,
        min_compaction_cycles=min_cycles,
        observed_compaction_cycle=max_cycle_seen,
        store=store,
    )

    return {
        "oracle": tiered_oracle,
        "cumulative": compressor.cumulative,
        "max_cycle_seen": max_cycle_seen,
        "all_step_boundaries_valid": all_step_boundaries_valid,
    }


def _execute_compliance_tiered(
    specs: Sequence[AuditExhibitSpec],
    scenario: Mapping[str, Any],
    *,
    budget: int,
    min_cycles: int,
    store_dir: str | Path | None = None,
) -> dict[str, Any]:
    if store_dir is not None:
        return _execute_compliance_tiered_in_store(
            specs,
            scenario,
            store_dir=store_dir,
            budget=budget,
            min_cycles=min_cycles,
        )
    with tempfile.TemporaryDirectory(prefix="tco_uc_audit_") as tmp_dir:
        return _execute_compliance_tiered_in_store(
            specs,
            scenario,
            store_dir=tmp_dir,
            budget=budget,
            min_cycles=min_cycles,
        )


def _execute_compliance_baseline(
    specs: Sequence[AuditExhibitSpec],
    scenario: Mapping[str, Any],
    *,
    budget: int,
    min_cycles: int,
) -> dict[str, Any]:
    baseline_run = run_sliding_window_baseline(
        scenario["system_msg"],
        scenario["turns"],
        max_context_tokens=budget,
        tool_clip_token_threshold=180,
        clip_head_lines=3,
        clip_tail_lines=3,
    )
    baseline_oracle = evaluate_compliance_oracle(
        baseline_run["messages"],
        specs,
        scenario["expected_checklist"],
        expected_objective=scenario["objective"],
        max_context_tokens=budget,
        min_compaction_cycles=min_cycles,
        observed_compaction_cycle=0,
        store=None,
    )
    return {
        "oracle": baseline_oracle,
        "dropped_units": baseline_run["dropped_units"],
    }


def build_benchmark_spec(*, seed: int = 42) -> dict[str, Any]:
    """Prepare matched tiered and sliding-window callables for offline benchmarking."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    budget = 1180
    min_cycles = 3
    specs = default_audit_exhibits(seed=validated_seed)
    scenario = _build_compliance_scenario(specs, seed=validated_seed)
    summary = run_compliance_audit_session(
        specs,
        max_context_tokens=budget,
        min_compaction_cycles=min_cycles,
        seed=validated_seed,
    )
    return {
        "slug": SLUG,
        "baseline_name": "sliding_window_truncation",
        "quality_metrics": dict(summary["metrics"]),
        "run_tiered": lambda: _execute_compliance_tiered(
            specs, scenario, budget=budget, min_cycles=min_cycles
        ),
        "run_tiered_in_dir": lambda store_dir: _execute_compliance_tiered(
            specs, scenario, budget=budget, min_cycles=min_cycles, store_dir=store_dir
        ),
        "run_baseline": lambda: _execute_compliance_baseline(
            specs, scenario, budget=budget, min_cycles=min_cycles
        ),
    }


def run_compliance_audit_session(
    exhibits: Sequence[AuditExhibitSpec | Mapping[str, Any]] | None = None,
    *,
    max_context_tokens: int = 1180,
    min_compaction_cycles: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the multi-cycle compliance audit session and compare tiered vs. sliding window."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    budget = validate_strict_int(max_context_tokens, "max_context_tokens", min_value=650, max_value=20000)
    min_cycles = validate_strict_int(min_compaction_cycles, "min_compaction_cycles", min_value=1, max_value=8)

    specs = (
        default_audit_exhibits(seed=validated_seed)
        if exhibits is None
        else _coerce_exhibit_specs(exhibits)
    )

    scenario = _build_compliance_scenario(specs, seed=validated_seed)
    raw_messages = [scenario["system_msg"], *(m for turn in scenario["turns"] for m in turn)]
    raw_tokens = estimate_context_tokens(raw_messages)

    tiered_exec = _execute_compliance_tiered(
        specs,
        scenario,
        budget=budget,
        min_cycles=min_cycles,
    )
    tiered_oracle = tiered_exec["oracle"]
    cum = tiered_exec["cumulative"]
    max_cycle_seen = tiered_exec["max_cycle_seen"]
    all_step_boundaries_valid = tiered_exec["all_step_boundaries_valid"]

    baseline_exec = _execute_compliance_baseline(
        specs,
        scenario,
        budget=budget,
        min_cycles=min_cycles,
    )
    baseline_oracle = baseline_exec["oracle"]

    token_reduction = clamp_ratio(
        (raw_tokens - tiered_oracle["final_tokens"]) / raw_tokens if raw_tokens > 0 else 0.0
    )
    clause_advantage = round(
        tiered_oracle["clause_recovery_rate"] - baseline_oracle["clause_recovery_rate"], 4
    )
    checklist_advantage = round(
        tiered_oracle["checklist_accuracy"] - baseline_oracle["checklist_accuracy"], 4
    )

    metrics = {
        "raw_tokens": raw_tokens,
        "configured_budget_tokens": budget,
        "tiered_final_tokens": tiered_oracle["final_tokens"],
        "baseline_final_tokens": baseline_oracle["final_tokens"],
        "token_reduction_ratio": round(token_reduction, 4),
        "stage1_offloads": cum.stage1_offloads,
        "stage2_evictions": cum.stage2_evictions,
        "stage3_compactions": cum.stage3_compactions,
        "compaction_cycle": max_cycle_seen,
        "progress_bullets_count": tiered_oracle["progress_bullets_count"],
        "grounded_progress_bullets_count": tiered_oracle["grounded_progress_bullets_count"],
        "progress_history_retained": tiered_oracle["progress_history_retained"],
        "exhibit_source_hints_count": tiered_oracle["exhibit_source_hints_count"],
        "exhibit_source_hints_retained": tiered_oracle["exhibit_source_hints_retained"],
        "handles_retained_ratio": tiered_oracle["handles_retained_ratio"],
        "tiered_clause_recovery_rate": tiered_oracle["clause_recovery_rate"],
        "baseline_clause_recovery_rate": baseline_oracle["clause_recovery_rate"],
        "clause_recovery_advantage": clause_advantage,
        "tiered_checklist_accuracy": tiered_oracle["checklist_accuracy"],
        "baseline_checklist_accuracy": baseline_oracle["checklist_accuracy"],
        "checklist_retention_advantage": checklist_advantage,
        "tiered_objective_retained": tiered_oracle["objective_retained"],
        "baseline_objective_retained": baseline_oracle["objective_retained"],
        "tool_pair_integrity_valid": bool(
            all_step_boundaries_valid and tiered_oracle["tool_pair_integrity_valid"]
        ),
        "within_token_budget": tiered_oracle["within_token_budget"],
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "ranked_exhibit_ids": list(tiered_oracle["ranked_exhibit_ids"]),
            "ranked_findings": [dict(item) for item in tiered_oracle["ranked_findings"]],
            "open_exception_ids": [
                item["exhibit_id"]
                for item in tiered_oracle["ranked_findings"]
                if not item["control_cleared"]
            ],
            "cleared_control_ids": [
                item["exhibit_id"]
                for item in tiered_oracle["ranked_findings"]
                if item["control_cleared"]
            ],
            "baseline_dropped_units": baseline_exec["dropped_units"],
            "passed": bool(
                tiered_oracle["passed"]
                and all_step_boundaries_valid
                and cum.stage1_offloads == len(specs)
                and cum.stage3_compactions >= min_cycles
            ),
        },
    }
