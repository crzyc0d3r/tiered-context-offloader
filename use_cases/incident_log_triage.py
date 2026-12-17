"""Use Case 1: Production Incident Forensics & Multi-Service Log Triage.

Demonstrates Stage-1 immediate offloading of verbose multi-service crash-loop
logs, SHA-256 content-addressed deduplication of flapping-pod dumps, handle-
scoped regex grep + line-range artifact recovery under Stage-3 compaction, and
counter-lexicographic severity-ranked SRE triage compared against a fair
sliding-window truncation baseline.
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
    CompressorConfig,
    DeterministicExtractiveSummarizer,
    Message,
    TieredContextCompressor,
    ToolCall,
    estimate_context_tokens,
    extract_artifact_handles,
    verify_tool_call_integrity,
)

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
    validate_strict_float,
    validate_strict_int,
)

SLUG = "incident_log_triage"
TITLE = "Production Incident Forensics & Multi-Service Log Triage"
SUMMARY = (
    "Offloads oversized multi-service crash-loop logs with SHA-256 deduplication, "
    "recovers buried correlation IDs via handle-scoped grep and line-range reads, "
    "and ranks triage findings by incident severity."
)


@dataclass(frozen=True)
class IncidentServiceSpec:
    """Validated specification for a service emitting diagnostic logs during an incident."""

    service_id: str
    severity_score: int
    error_rate_pct: float
    correlation_key: str
    correlation_value: str
    duplicate_polls: int = 1
    log_lines: int = 48

    def __post_init__(self) -> None:
        object.__setattr__(self, "service_id", validate_identifier(self.service_id, "service_id"))
        object.__setattr__(
            self,
            "severity_score",
            validate_strict_int(self.severity_score, "severity_score", min_value=1, max_value=100),
        )
        object.__setattr__(
            self,
            "error_rate_pct",
            round(
                validate_strict_float(
                    self.error_rate_pct, "error_rate_pct", min_value=0.0, max_value=100.0
                ),
                2,
            ),
        )
        object.__setattr__(
            self,
            "correlation_key",
            validate_identifier(self.correlation_key, "correlation_key", pattern=KEY_PATTERN),
        )
        object.__setattr__(
            self,
            "correlation_value",
            validate_identifier(self.correlation_value, "correlation_value", pattern=VALUE_PATTERN),
        )
        object.__setattr__(
            self,
            "duplicate_polls",
            validate_strict_int(self.duplicate_polls, "duplicate_polls", min_value=1, max_value=4),
        )
        object.__setattr__(
            self,
            "log_lines",
            validate_strict_int(self.log_lines, "log_lines", min_value=24, max_value=200),
        )


@dataclass(frozen=True)
class TriageFinding:
    """Verified incident finding for a single microservice."""

    service_id: str
    severity_score: int
    error_rate_pct: float
    correlation_key: str
    expected_value: str
    recovered_value: str | None
    artifact_handle: str | None
    matched_line: int | None
    leaked_inline: bool
    recovered: bool

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "service_id",
            validate_non_empty_str(self.service_id, "service_id", single_line=True),
        )
        object.__setattr__(
            self,
            "severity_score",
            validate_strict_int(self.severity_score, "severity_score", min_value=1, max_value=100),
        )
        object.__setattr__(
            self,
            "error_rate_pct",
            validate_strict_float(
                self.error_rate_pct, "error_rate_pct", min_value=0.0, max_value=100.0
            ),
        )
        object.__setattr__(
            self,
            "correlation_key",
            validate_non_empty_str(self.correlation_key, "correlation_key", single_line=True),
        )
        object.__setattr__(
            self,
            "expected_value",
            validate_non_empty_str(self.expected_value, "expected_value", single_line=True),
        )
        if self.recovered_value is not None:
            object.__setattr__(
                self,
                "recovered_value",
                validate_non_empty_str(self.recovered_value, "recovered_value", single_line=True),
            )
        if self.artifact_handle is not None:
            object.__setattr__(
                self,
                "artifact_handle",
                validate_non_empty_str(self.artifact_handle, "artifact_handle", single_line=True),
            )
        if self.matched_line is not None:
            object.__setattr__(
                self,
                "matched_line",
                validate_strict_int(self.matched_line, "matched_line", min_value=1),
            )
        if not isinstance(self.leaked_inline, bool):
            raise ValueError(
                f"leaked_inline must be a bool, got {type(self.leaked_inline).__name__}"
            )
        if not isinstance(self.recovered, bool):
            raise ValueError(f"recovered must be a bool, got {type(self.recovered).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "service_id": self.service_id,
            "severity_score": self.severity_score,
            "error_rate_pct": self.error_rate_pct,
            "correlation_key": self.correlation_key,
            "expected_value": self.expected_value,
            "recovered_value": self.recovered_value,
            "artifact_handle": self.artifact_handle,
            "matched_line": self.matched_line,
            "leaked_inline": self.leaked_inline,
            "recovered": self.recovered,
        }


def _coerce_service_specs(
    services: Sequence[IncidentServiceSpec | Mapping[str, Any]],
) -> list[IncidentServiceSpec]:
    items = validate_record_sequence(services, "services", min_len=2)
    parsed: list[IncidentServiceSpec] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    for idx, entry in enumerate(items):
        if isinstance(entry, IncidentServiceSpec):
            spec = entry
        elif isinstance(entry, Mapping):
            allowed = {
                "service_id",
                "severity_score",
                "error_rate_pct",
                "correlation_key",
                "correlation_value",
                "duplicate_polls",
                "log_lines",
            }
            unknown = set(entry.keys()) - allowed
            if unknown:
                raise ValueError(
                    f"services[{idx}] has unexpected fields: {sorted(unknown, key=repr)}"
                )
            required = {
                "service_id",
                "severity_score",
                "error_rate_pct",
                "correlation_key",
                "correlation_value",
            }
            missing = required - set(entry.keys())
            if missing:
                raise ValueError(f"services[{idx}] missing required fields: {sorted(missing)}")
            spec = IncidentServiceSpec(
                service_id=entry["service_id"],
                severity_score=entry["severity_score"],
                error_rate_pct=entry["error_rate_pct"],
                correlation_key=entry["correlation_key"],
                correlation_value=entry["correlation_value"],
                duplicate_polls=entry.get("duplicate_polls", 1),
                log_lines=entry.get("log_lines", 48),
            )
        else:
            raise ValueError(
                f"services[{idx}] must be IncidentServiceSpec or mapping, "
                f"got {type(entry).__name__}"
            )

        if spec.service_id in seen_ids:
            raise ValueError(f"Duplicate service_id detected: {spec.service_id!r}")
        if spec.correlation_key in seen_keys:
            raise ValueError(f"Duplicate correlation_key detected: {spec.correlation_key!r}")
        seen_ids.add(spec.service_id)
        seen_keys.add(spec.correlation_key)
        parsed.append(spec)
    return parsed


def default_incident_services(seed: int = 42) -> list[IncidentServiceSpec]:
    """Build deterministic multi-service incident fixtures with counter-lexicographic severity.

    Service IDs are deliberately inverse to severity rank and inserted out of
    order so triage prioritization genuinely depends on severity_score and
    error_rate_pct rather than lexicographic ID or insertion order.
    """
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    rng = random.Random(validated_seed)

    def _tok(prefix: str) -> str:
        return f"{prefix}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"

    return [
        IncidentServiceSpec(
            service_id="svc-d-fraud-scorer",
            severity_score=68,
            error_rate_pct=4.25,
            correlation_key="FRAUD_TIMEOUT_TRACE",
            correlation_value=_tok("FTT"),
            duplicate_polls=1,
            log_lines=46,
        ),
        IncidentServiceSpec(
            service_id="svc-z-checkout-core",
            severity_score=97,
            error_rate_pct=18.60,
            correlation_key="CHECKOUT_DEADLOCK_ID",
            correlation_value=_tok("CDI"),
            duplicate_polls=2,
            log_lines=48,
        ),
        IncidentServiceSpec(
            service_id="svc-a-promo-cache",
            severity_score=42,
            error_rate_pct=1.30,
            correlation_key="PROMO_EVICTION_KEY",
            correlation_value=_tok("PEK"),
            duplicate_polls=1,
            log_lines=44,
        ),
        IncidentServiceSpec(
            service_id="svc-m-ledger-writer",
            severity_score=85,
            error_rate_pct=11.40,
            correlation_key="LEDGER_LOCK_EPOCH",
            correlation_value=_tok("LLE"),
            duplicate_polls=2,
            log_lines=48,
        ),
    ]


def rank_triage_findings(findings: Sequence[TriageFinding]) -> list[TriageFinding]:
    """Rank incident triage findings strictly by descending severity, then error rate, then ID."""
    items = validate_record_sequence(findings, "findings", min_len=1)
    for idx, item in enumerate(items):
        if not isinstance(item, TriageFinding):
            raise ValueError(f"findings[{idx}] must be a TriageFinding instance")
        validate_non_empty_str(item.service_id, f"findings[{idx}].service_id", single_line=True)
        validate_strict_int(
            item.severity_score, f"findings[{idx}].severity_score", min_value=1, max_value=100
        )
        validate_strict_float(
            item.error_rate_pct, f"findings[{idx}].error_rate_pct", min_value=0.0, max_value=100.0
        )
    return sorted(
        items,
        key=lambda f: (-f.severity_score, -f.error_rate_pct, f.service_id),
    )


def _render_crash_loop_log(spec: IncidentServiceSpec, rng: random.Random) -> str:
    """Generate a deterministic multi-line container crash log with a buried midpoint needle."""
    subsystems = ("http.ingress", "pg.pool", "grpc.client", "circuit.breaker", "retry.queue")
    midpoint = spec.log_lines // 2
    lines: list[str] = []
    for line_no in range(1, spec.log_lines + 1):
        sec = (line_no * 3) % 60
        ms = (line_no * 41) % 1000
        sub = subsystems[rng.randrange(len(subsystems))]
        req_id = f"trace-{rng.randint(10000, 99999)}"
        if line_no == midpoint:
            lines.append(
                f"2026-08-14T19:04:{sec:02d}.{ms:03d}Z ERROR [{spec.service_id}:{sub}] "
                f"root_cause {spec.correlation_key}={spec.correlation_value} "
                f"severity={spec.severity_score} err_pct={spec.error_rate_pct:.2f} req={req_id}"
            )
        else:
            lvl = "WARN" if line_no % 5 == 0 else "INFO"
            lat = rng.randint(8, 340)
            lines.append(
                f"2026-08-14T19:04:{sec:02d}.{ms:03d}Z {lvl:<4} [{spec.service_id}:{sub}] "
                f"pod_seq={4000 + line_no} req={req_id} p99_ms={lat} inflight={rng.randint(4, 96)}"
            )
    return "\n".join(lines)


def _build_triage_trajectory(
    services: Sequence[IncidentServiceSpec],
    *,
    seed: int,
) -> tuple[str, Message, list[list[Message]], int]:
    rng = random.Random(seed + 101)
    objective = (
        "INCIDENT-SEV1-CHECKOUT: Triage cascading checkout latency across all degraded "
        "microservices, deduplicate repeated crash-loop dumps, recover every buried "
        "correlation ID verbatim, and produce a severity-ranked root-cause brief."
    )
    system_msg = Message(
        role="system",
        content=(
            "You are an SRE incident responder. Collect service crash logs, rely on "
            "artifact:// handles for forensic lookup, and preserve incident scope."
        ),
    )

    turns: list[list[Message]] = [
        [
            Message(role="user", content=objective, metadata={"is_objective": True}),
            Message(
                role="assistant",
                content=(
                    "Starting SEV1 incident forensics.\n"
                    "- [ ] Gather crash-loop logs from all impacted microservices\n"
                    "- [ ] Recover buried root-cause correlation IDs from offloaded artifacts\n"
                    "- [ ] Rank root-cause findings by severity and error rate"
                ),
                tool_calls=[
                    ToolCall(
                        call_id="t01_cluster_health",
                        name="check_cluster_health",
                        arguments={"region": "us-east-1"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id="t01_cluster_health",
                tool_name="check_cluster_health",
                content=f"region=us-east-1 degraded_services={len(services)} p99_checkout_ms=4820",
            ),
        ]
    ]

    expected_log_fetches = 0
    step = 2
    for spec in services:
        # Identical payload across duplicate_polls models flapping pod crash-loop restarts.
        payload = _render_crash_loop_log(spec, rng)
        for poll_idx in range(1, spec.duplicate_polls + 1):
            expected_log_fetches += 1
            cid = f"t{step:02d}_logs_{spec.service_id}_{poll_idx}"
            turns.append(
                [
                    Message(
                        role="assistant",
                        content=(
                            f"Pulling container log dump #{poll_idx} for {spec.service_id} "
                            f"(severity={spec.severity_score}, err_rate={spec.error_rate_pct:.2f}%)."
                        ),
                        tool_calls=[
                            ToolCall(
                                call_id=cid,
                                name="fetch_container_logs",
                                arguments={
                                    "service": spec.service_id,
                                    "poll": poll_idx,
                                    "lines": spec.log_lines,
                                },
                            )
                        ],
                    ),
                    Message(
                        role="tool",
                        tool_call_id=cid,
                        tool_name="fetch_container_logs",
                        content=payload,
                    ),
                ]
            )
            step += 1

        # Follow-up metric probe turn between services to create realistic rolling context.
        probe_cid = f"t{step:02d}_probe_{spec.service_id}"
        turns.append(
            [
                Message(
                    role="assistant",
                    content=(
                        f"Recording saturation telemetry for {spec.service_id} and checking "
                        f"connection pool wait queues before inspecting the next dependency."
                    ),
                    tool_calls=[
                        ToolCall(
                            call_id=probe_cid,
                            name="query_service_metrics",
                            arguments={"service": spec.service_id, "window": "5m"},
                        )
                    ],
                ),
                Message(
                    role="tool",
                    tool_call_id=probe_cid,
                    tool_name="query_service_metrics",
                    content=(
                        f"service={spec.service_id} err_pct={spec.error_rate_pct:.2f} "
                        f"severity={spec.severity_score} db_wait_ms={120 + spec.severity_score * 3}"
                    ),
                ),
            ]
        )
        step += 1

    # Final synthesis readiness turn updating first checklist item.
    final_cid = f"t{step:02d}_summary_gate"
    turns.append(
        [
            Message(
                role="assistant",
                content=(
                    "All service crash dumps collected; preparing handle-backed forensic recovery.\n"
                    "- [x] Gather crash-loop logs from all impacted microservices\n"
                    "- [ ] Recover buried root-cause correlation IDs from offloaded artifacts\n"
                    "- [ ] Rank root-cause findings by severity and error rate"
                ),
                tool_calls=[
                    ToolCall(
                        call_id=final_cid,
                        name="check_alert_queue",
                        arguments={"incident": "INCIDENT-SEV1-CHECKOUT"},
                    )
                ],
            ),
            Message(
                role="tool",
                tool_call_id=final_cid,
                tool_name="check_alert_queue",
                content=f"incident=INCIDENT-SEV1-CHECKOUT active_pages={len(services)} mitigation_pending=true",
            ),
        ]
    )

    return objective, system_msg, turns, expected_log_fetches


def evaluate_triage_oracle(
    active_messages: Sequence[Message],
    services: Sequence[IncidentServiceSpec],
    *,
    expected_objective: str,
    max_context_tokens: int,
    store: ArtifactStore | None = None,
) -> dict[str, Any]:
    """Independent ground-truth oracle verifying incident recovery, integrity, and ranking.

    When ``store`` is provided, recovery is strictly restricted to ``artifact://``
    handles present in ``active_messages`` via ``grep_artifacts`` + ``read_artifact``.
    When ``store`` is None (baseline evaluation), recovery checks whether the exact
    ``KEY=VALUE`` marker survived inline inside ``active_messages``.
    """
    msg_list = validate_record_sequence(active_messages, "active_messages", min_len=1)
    for idx, msg in enumerate(msg_list):
        if not isinstance(msg, Message):
            raise ValueError(f"active_messages[{idx}] must be a Message instance")
    specs = _coerce_service_specs(services)
    if not isinstance(expected_objective, str) or not expected_objective.strip():
        raise ValueError("expected_objective must be a non-empty string")
    budget = validate_strict_int(max_context_tokens, "max_context_tokens", min_value=120)
    if store is not None and not isinstance(store, ArtifactStore):
        raise ValueError(
            f"store must be an ArtifactStore instance or None, got {type(store).__name__}"
        )

    combined_text = "\n".join(m.content for m in msg_list)
    surviving_handles = extract_artifact_handles(combined_text)
    surviving_handle_set = set(surviving_handles)
    final_tokens = estimate_context_tokens(msg_list)
    pair_ok, pair_errors = verify_tool_call_integrity(msg_list)
    objective_retained = expected_objective.strip() in combined_text

    has_checkpoint = False
    progress_bullets_count = 0
    verified_progress_bullets: list[str] = []
    for msg in msg_list:
        if msg.metadata.get("is_checkpoint"):
            has_checkpoint = True
            parsed_ckpt = parse_rendered_checkpoint(msg)
            progress_bullets_count = max(
                progress_bullets_count, parsed_ckpt["progress_bullets_count"]
            )
            for bullet in parsed_ckpt["verified_progress_bullets"]:
                if bullet not in verified_progress_bullets:
                    verified_progress_bullets.append(bullet)

    progress_expected_tokens = [
        *(spec.service_id for spec in specs),
        *(spec.correlation_key for spec in specs),
        *surviving_handles,
        "fetch_container_logs",
        "query_service_metrics",
        "check_cluster_health",
        "check_alert_queue",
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

    findings: list[TriageFinding] = []
    for spec in specs:
        leaked_inline = f"{spec.correlation_key}={spec.correlation_value}" in combined_text
        recovered_val: str | None = None
        matched_handle: str | None = None
        matched_line: int | None = None

        val_re = re.compile(rf"\b{re.escape(spec.correlation_key)}=([A-Za-z0-9._:-]+)")
        if store is not None:
            key_pattern = rf"\b{re.escape(spec.correlation_key)}="
            for handle in surviving_handles:
                if not store.has_handle(handle):
                    continue
                raw_hits = store.grep_artifacts(key_pattern, handle=handle, context_lines=1)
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
            recovered = (recovered_val == spec.correlation_value) and (not leaked_inline)
        else:
            m = val_re.search(combined_text)
            if m:
                recovered_val = m.group(1)
            recovered = recovered_val == spec.correlation_value

        findings.append(
            TriageFinding(
                service_id=spec.service_id,
                severity_score=spec.severity_score,
                error_rate_pct=spec.error_rate_pct,
                correlation_key=spec.correlation_key,
                expected_value=spec.correlation_value,
                recovered_value=recovered_val,
                artifact_handle=matched_handle,
                matched_line=matched_line,
                leaked_inline=leaked_inline,
                recovered=recovered,
            )
        )

    ranked = rank_triage_findings(findings)
    recovered_count = sum(1 for f in ranked if f.recovered)
    recovery_rate = clamp_ratio(recovered_count / len(ranked))
    within_budget = final_tokens <= budget

    return {
        "final_tokens": final_tokens,
        "within_token_budget": within_budget,
        "tool_pair_integrity_valid": pair_ok,
        "tool_pair_errors": list(pair_errors),
        "objective_retained": objective_retained,
        "surviving_handles_count": len(surviving_handles),
        "progress_bullets_count": progress_bullets_count,
        "grounded_progress_bullets_count": grounded_progress_bullets_count,
        "progress_history_retained": progress_history_retained,
        "needles_total": len(ranked),
        "needles_recovered": recovered_count,
        "recovery_rate": round(recovery_rate, 4),
        "ranked_service_ids": [f.service_id for f in ranked],
        "ranked_findings": [f.to_dict() for f in ranked],
        "passed": (
            recovery_rate == 1.0
            and objective_retained
            and pair_ok
            and within_budget
            and (progress_history_retained if has_checkpoint else True)
        ),
    }


def _execute_triage_tiered_in_store(
    specs: Sequence[IncidentServiceSpec],
    objective: str,
    system_msg: Message,
    turns: Sequence[Sequence[Message]],
    *,
    store_dir: str | Path,
    budget: int,
    s1_tok: int,
    s1_bytes: int,
) -> dict[str, Any]:
    store = ArtifactStore(store_dir)
    config = CompressorConfig(
        max_context_tokens=budget,
        stage1_tool_token_threshold=s1_tok,
        stage1_tool_byte_threshold=s1_bytes,
        stage1_preview_head_lines=3,
        stage1_preview_tail_lines=3,
        stage2_trigger_ratio=0.85,
        stage3_trigger_ratio=0.85,
        protected_recent_turns=2,
        min_protected_turns=1,
        stage3_max_summary_bullets=5,
    )
    compressor = TieredContextCompressor(
        store=store,
        config=config,
        summarizer=DeterministicExtractiveSummarizer(),
    )

    active: list[Message] = [system_msg.clone()]
    for turn_msgs in turns:
        active.extend(m.clone() for m in turn_msgs)
        res = compressor.compress(active)
        active = res.messages

    tiered_oracle = evaluate_triage_oracle(
        active,
        specs,
        expected_objective=objective,
        max_context_tokens=budget,
        store=store,
    )
    unique_artifacts = len(store.list_handles())
    offloaded_total = compressor.cumulative.stage1_offloads
    deduped_payloads = max(0, offloaded_total - unique_artifacts)

    return {
        "oracle": tiered_oracle,
        "unique_artifacts": unique_artifacts,
        "offloaded_total": offloaded_total,
        "deduped_payloads": deduped_payloads,
        "stage3_compactions": compressor.cumulative.stage3_compactions,
    }


def _execute_triage_tiered(
    specs: Sequence[IncidentServiceSpec],
    objective: str,
    system_msg: Message,
    turns: Sequence[Sequence[Message]],
    *,
    budget: int,
    s1_tok: int,
    s1_bytes: int,
    store_dir: str | Path | None = None,
) -> dict[str, Any]:
    if store_dir is not None:
        return _execute_triage_tiered_in_store(
            specs,
            objective,
            system_msg,
            turns,
            store_dir=store_dir,
            budget=budget,
            s1_tok=s1_tok,
            s1_bytes=s1_bytes,
        )
    with tempfile.TemporaryDirectory(prefix="tco_uc_triage_") as tmp_dir:
        return _execute_triage_tiered_in_store(
            specs,
            objective,
            system_msg,
            turns,
            store_dir=tmp_dir,
            budget=budget,
            s1_tok=s1_tok,
            s1_bytes=s1_bytes,
        )


def _execute_triage_baseline(
    specs: Sequence[IncidentServiceSpec],
    objective: str,
    system_msg: Message,
    turns: Sequence[Sequence[Message]],
    *,
    budget: int,
    s1_tok: int,
) -> dict[str, Any]:
    baseline_run = run_sliding_window_baseline(
        system_msg,
        turns,
        max_context_tokens=budget,
        tool_clip_token_threshold=s1_tok,
        clip_head_lines=3,
        clip_tail_lines=3,
    )
    baseline_oracle = evaluate_triage_oracle(
        baseline_run["messages"],
        specs,
        expected_objective=objective,
        max_context_tokens=budget,
        store=None,
    )
    return {
        "oracle": baseline_oracle,
        "dropped_units": baseline_run["dropped_units"],
        "clipped_outputs": baseline_run["clipped_outputs"],
    }


def build_benchmark_spec(*, seed: int = 42) -> dict[str, Any]:
    """Prepare matched tiered and sliding-window callables for offline benchmarking."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    budget = 1350
    s1_tok = 180
    s1_bytes = 700
    specs = default_incident_services(seed=validated_seed)
    objective, system_msg, turns, _expected = _build_triage_trajectory(specs, seed=validated_seed)
    summary = run_incident_log_triage(
        specs,
        max_context_tokens=budget,
        stage1_token_threshold=s1_tok,
        stage1_byte_threshold=s1_bytes,
        seed=validated_seed,
    )
    return {
        "slug": SLUG,
        "baseline_name": "sliding_window_truncation",
        "quality_metrics": dict(summary["metrics"]),
        "run_tiered": lambda: _execute_triage_tiered(
            specs,
            objective,
            system_msg,
            turns,
            budget=budget,
            s1_tok=s1_tok,
            s1_bytes=s1_bytes,
        ),
        "run_tiered_in_dir": lambda store_dir: _execute_triage_tiered(
            specs,
            objective,
            system_msg,
            turns,
            budget=budget,
            s1_tok=s1_tok,
            s1_bytes=s1_bytes,
            store_dir=store_dir,
        ),
        "run_baseline": lambda: _execute_triage_baseline(
            specs,
            objective,
            system_msg,
            turns,
            budget=budget,
            s1_tok=s1_tok,
        ),
    }


def run_incident_log_triage(
    services: Sequence[IncidentServiceSpec | Mapping[str, Any]] | None = None,
    *,
    max_context_tokens: int = 1350,
    stage1_token_threshold: int = 180,
    stage1_byte_threshold: int = 700,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the incident log triage scenario and compare tiered offloading vs. sliding window."""
    validated_seed = validate_strict_int(seed, "seed", min_value=0)
    budget = validate_strict_int(max_context_tokens, "max_context_tokens", min_value=500, max_value=50000)
    s1_tok = validate_strict_int(stage1_token_threshold, "stage1_token_threshold", min_value=40, max_value=5000)
    s1_bytes = validate_strict_int(stage1_byte_threshold, "stage1_byte_threshold", min_value=160, max_value=50000)

    specs = (
        default_incident_services(seed=validated_seed)
        if services is None
        else _coerce_service_specs(services)
    )

    objective, system_msg, turns, expected_log_fetches = _build_triage_trajectory(
        specs, seed=validated_seed
    )
    raw_messages = [system_msg, *(m for turn in turns for m in turn)]
    raw_tokens = estimate_context_tokens(raw_messages)

    tiered_exec = _execute_triage_tiered(
        specs,
        objective,
        system_msg,
        turns,
        budget=budget,
        s1_tok=s1_tok,
        s1_bytes=s1_bytes,
    )
    tiered_oracle = tiered_exec["oracle"]
    unique_artifacts = tiered_exec["unique_artifacts"]
    offloaded_total = tiered_exec["offloaded_total"]
    deduped_payloads = tiered_exec["deduped_payloads"]

    baseline_exec = _execute_triage_baseline(
        specs,
        objective,
        system_msg,
        turns,
        budget=budget,
        s1_tok=s1_tok,
    )
    baseline_oracle = baseline_exec["oracle"]

    token_reduction = clamp_ratio(
        (raw_tokens - tiered_oracle["final_tokens"]) / raw_tokens if raw_tokens > 0 else 0.0
    )
    recovery_advantage = round(
        tiered_oracle["recovery_rate"] - baseline_oracle["recovery_rate"], 4
    )

    metrics = {
        "raw_tokens": raw_tokens,
        "configured_budget_tokens": budget,
        "tiered_final_tokens": tiered_oracle["final_tokens"],
        "baseline_final_tokens": baseline_oracle["final_tokens"],
        "token_reduction_ratio": round(token_reduction, 4),
        "expected_log_fetches": expected_log_fetches,
        "stage1_offloads": offloaded_total,
        "unique_artifacts_stored": unique_artifacts,
        "deduplicated_payloads": deduped_payloads,
        "stage3_compactions": tiered_exec["stage3_compactions"],
        "progress_bullets_count": tiered_oracle["progress_bullets_count"],
        "grounded_progress_bullets_count": tiered_oracle["grounded_progress_bullets_count"],
        "progress_history_retained": tiered_oracle["progress_history_retained"],
        "tiered_recovery_rate": tiered_oracle["recovery_rate"],
        "baseline_recovery_rate": baseline_oracle["recovery_rate"],
        "recovery_advantage": recovery_advantage,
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
            "ranked_service_ids": list(tiered_oracle["ranked_service_ids"]),
            "ranked_findings": [dict(item) for item in tiered_oracle["ranked_findings"]],
            "baseline_dropped_units": baseline_exec["dropped_units"],
            "baseline_clipped_outputs": baseline_exec["clipped_outputs"],
            "passed": bool(
                tiered_oracle["passed"]
                and offloaded_total == expected_log_fetches
                and unique_artifacts == len(specs)
                and deduped_payloads == (expected_log_fetches - len(specs))
            ),
        },
    }
