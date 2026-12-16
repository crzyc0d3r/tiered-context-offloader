"""Three-stage progressive context compression and filesystem offloading pipeline.

Pipeline stages executed in strict order:
  1. Stage 1 (Tool-Result Offload): Immediately offload oversized tool outputs to
     the content-addressed ArtifactStore, replacing inline bodies with compact
     head/tail previews and ``artifact://<id>`` handles.
  2. Stage 2 (Historical Input Eviction): Once context tokens cross the configured
     budget ratio, scan non-protected older file-write/edit tool-call arguments and
     replace bulky inline payloads with deterministic path + byte/SHA-256 pointers.
  3. Stage 3 (Boundary-Safe Summarization): Only if context tokens still exceed
     threshold after Stages 1 and 2, condense older non-protected atomic turns into
     a structured state checkpoint preserving the original user objective, active
     plan checklist, and all open artifact/file handles without ever splitting
     ``tool_call`` / ``tool_result`` pairs.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import re
from typing import Any, Sequence

from .llm_adapter import Summarizer, TurnDigestInput, build_default_summarizer
from .offload_store import (
    ArtifactStore,
    build_offload_preview,
    estimate_text_tokens,
    extract_artifact_handles,
)


DEFAULT_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "create_file",
        "patch_file",
        "append_file",
        "replace_in_file",
        "save_file",
        "apply_patch",
    }
)

WRITE_PATH_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "filepath",
    "target_path",
    "filename",
)

WRITE_PAYLOAD_KEYS: tuple[str, ...] = (
    "content",
    "new_text",
    "old_text",
    "patch",
    "body",
    "replacement",
    "diff",
    "code",
    "edits",
)

EVICTED_ARG_PREFIX = "[EVICTED_WRITE_ARG "

_CHECKLIST_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)?\s*\[([ xX✓✔])\]\s+(.+?)\s*$")


@dataclass
class ToolCall:
    """Assistant invocation of a named tool with structured JSON arguments."""

    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> ToolCall:
        return ToolCall(
            call_id=self.call_id,
            name=self.name,
            arguments=copy.deepcopy(self.arguments),
        )


@dataclass
class Message:
    """Single conversation message supporting assistant tool calls and tool outputs."""

    role: str
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> Message:
        return Message(
            role=self.role,
            content=self.content,
            tool_calls=[tc.clone() for tc in self.tool_calls],
            tool_call_id=self.tool_call_id,
            tool_name=self.tool_name,
            metadata=copy.deepcopy(self.metadata),
        )


def estimate_message_tokens(message: Message) -> int:
    """Deterministically estimate tokens consumed by a message and its tool calls."""
    total = 4 + estimate_text_tokens(message.role) + estimate_text_tokens(message.content)
    if message.tool_call_id:
        total += estimate_text_tokens(message.tool_call_id)
    if message.tool_name:
        total += estimate_text_tokens(message.tool_name)
    for tc in message.tool_calls:
        serialized_args = json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)
        total += 4 + estimate_text_tokens(tc.call_id) + estimate_text_tokens(tc.name)
        total += estimate_text_tokens(serialized_args)
    return total


def estimate_context_tokens(messages: Sequence[Message]) -> int:
    """Return estimated token count across an entire message list."""
    return sum(estimate_message_tokens(m) for m in messages)


@dataclass(frozen=True)
class ChecklistItem:
    """Single task item tracked across Stage-3 compaction cycles."""

    task: str
    completed: bool = False


@dataclass
class CheckpointState:
    """Structured state preserved verbatim across consecutive Stage-3 compactions."""

    compaction_cycle: int = 0
    original_objective: str = ""
    plan_checklist: list[ChecklistItem] = field(default_factory=list)
    artifact_handles: list[str] = field(default_factory=list)
    file_pointers: dict[str, str] = field(default_factory=dict)
    progress_bullets: list[str] = field(default_factory=list)
    summarized_turn_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "compaction_cycle": self.compaction_cycle,
            "original_objective": self.original_objective,
            "plan_checklist": [asdict(item) for item in self.plan_checklist],
            "artifact_handles": list(self.artifact_handles),
            "file_pointers": dict(self.file_pointers),
            "progress_bullets": list(self.progress_bullets),
            "summarized_turn_count": self.summarized_turn_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointState:
        raw_items = data.get("plan_checklist", [])
        checklist = [
            ChecklistItem(
                task=str(item["task"]),
                completed=bool(item.get("completed", False)),
            )
            for item in raw_items
            if isinstance(item, dict) and "task" in item
        ]
        return cls(
            compaction_cycle=int(data.get("compaction_cycle", 0)),
            original_objective=str(data.get("original_objective", "")),
            plan_checklist=checklist,
            artifact_handles=[str(h) for h in data.get("artifact_handles", [])],
            file_pointers={str(k): str(v) for k, v in data.get("file_pointers", {}).items()},
            progress_bullets=[str(b) for b in data.get("progress_bullets", [])],
            summarized_turn_count=int(data.get("summarized_turn_count", 0)),
        )


@dataclass
class AtomicTurnUnit:
    """Indivisible turn group keeping ``assistant(tool_calls)`` bound to all its ``tool`` results."""

    messages: list[Message]


def partition_conversation(
    messages: Sequence[Message],
) -> tuple[list[Message], Message | None, list[AtomicTurnUnit]]:
    """Split conversation into leading system messages, active checkpoint, and atomic turn units."""
    idx = 0
    total = len(messages)
    system_msgs: list[Message] = []
    while idx < total and messages[idx].role == "system":
        system_msgs.append(messages[idx])
        idx += 1

    checkpoint_msg: Message | None = None
    if idx < total and messages[idx].metadata.get("is_checkpoint"):
        checkpoint_msg = messages[idx]
        idx += 1

    units: list[AtomicTurnUnit] = []
    while idx < total:
        current = messages[idx]
        if current.role == "assistant" and current.tool_calls:
            expected_ids = {tc.call_id for tc in current.tool_calls}
            grouped = [current]
            idx += 1
            while idx < total and messages[idx].role == "tool":
                tool_msg = messages[idx]
                if tool_msg.tool_call_id in expected_ids or not expected_ids:
                    grouped.append(tool_msg)
                    idx += 1
                else:
                    break
            units.append(AtomicTurnUnit(messages=grouped))
        elif current.role == "tool" and units and units[-1].messages[0].role == "assistant":
            units[-1].messages.append(current)
            idx += 1
        else:
            units.append(AtomicTurnUnit(messages=[current]))
            idx += 1

    return system_msgs, checkpoint_msg, units


def verify_tool_call_integrity(messages: Sequence[Message]) -> tuple[bool, list[str]]:
    """Verify every ``tool_call`` has a matching adjacent ``tool_result`` and zero orphans exist."""
    errors: list[str] = []
    idx = 0
    total = len(messages)

    while idx < total:
        msg = messages[idx]
        if msg.role == "assistant" and msg.tool_calls:
            expected = [tc.call_id for tc in msg.tool_calls]
            expected_set = set(expected)
            if len(expected_set) != len(expected):
                errors.append(f"Duplicate tool_call_id in assistant message at index {idx}")
            seen: set[str] = set()
            cursor = idx + 1
            while cursor < total and messages[cursor].role == "tool":
                t_msg = messages[cursor]
                cid = t_msg.tool_call_id or ""
                if cid not in expected_set:
                    errors.append(
                        f"Orphaned or mismatched tool result at index {cursor}: call_id={cid!r}"
                    )
                elif cid in seen:
                    errors.append(f"Duplicate tool result for call_id={cid!r} at index {cursor}")
                else:
                    seen.add(cid)
                cursor += 1
            missing = [cid for cid in expected if cid not in seen]
            if missing:
                errors.append(
                    f"Assistant tool_calls at index {idx} missing tool results for: {missing}"
                )
            idx = cursor
        elif msg.role == "tool":
            errors.append(
                f"Orphaned tool message at index {idx} (call_id={msg.tool_call_id!r}) without preceding assistant tool_calls"
            )
            idx += 1
        else:
            idx += 1

    return (len(errors) == 0, errors)


@dataclass
class CompressorConfig:
    """Thresholds and retention parameters for the three-stage compressor."""

    max_context_tokens: int = 8000
    stage1_tool_token_threshold: int = 320
    stage1_tool_byte_threshold: int = 1280
    stage1_preview_head_lines: int = 4
    stage1_preview_tail_lines: int = 4
    stage1_preview_max_line_chars: int = 140
    stage2_trigger_ratio: float = 0.85
    stage2_min_arg_bytes: int = 240
    stage3_trigger_ratio: float = 0.85
    protected_recent_turns: int = 3
    min_protected_turns: int = 1
    stage3_max_summary_bullets: int = 8
    write_tool_names: frozenset[str] = DEFAULT_WRITE_TOOLS


@dataclass
class CompressionPassMetrics:
    """Token accounting for a single ``compress()`` invocation."""

    tokens_before: int = 0
    tokens_after_stage1: int = 0
    tokens_after_stage2: int = 0
    tokens_after_stage3: int = 0
    stage1_offloaded_count: int = 0
    stage1_tokens_saved: int = 0
    stage2_triggered: bool = False
    stage2_evicted_count: int = 0
    stage2_tokens_saved: int = 0
    stage3_triggered: bool = False
    stage3_summarized_units: int = 0
    stage3_tokens_saved: int = 0
    compaction_cycle: int = 0


@dataclass
class CumulativeMetrics:
    """Cumulative statistics tracked across all passes of a ``TieredContextCompressor``."""

    passes: int = 0
    stage1_offloads: int = 0
    stage1_tokens_saved: int = 0
    stage2_triggers: int = 0
    stage2_evictions: int = 0
    stage2_tokens_saved: int = 0
    stage3_compactions: int = 0
    stage3_units_summarized: int = 0
    stage3_tokens_saved: int = 0


@dataclass
class CompressionResult:
    """Output returned by ``TieredContextCompressor.compress``."""

    messages: list[Message]
    metrics: CompressionPassMetrics
    checkpoint_state: CheckpointState | None = None


def _normalize_task_key(task: str) -> str:
    return " ".join(task.strip().lower().split())


def _merge_checklist(
    existing: Sequence[ChecklistItem],
    discovered: Sequence[ChecklistItem],
) -> list[ChecklistItem]:
    by_key: dict[str, ChecklistItem] = {}
    order: list[str] = []
    for item in existing:
        key = _normalize_task_key(item.task)
        if not key:
            continue
        if key not in by_key:
            order.append(key)
            by_key[key] = item
        else:
            by_key[key] = ChecklistItem(
                task=by_key[key].task,
                completed=by_key[key].completed or item.completed,
            )

    for item in discovered:
        key = _normalize_task_key(item.task)
        if not key:
            continue
        if key not in by_key:
            order.append(key)
            by_key[key] = item
        else:
            # Explicit status updates override or advance completion state.
            by_key[key] = ChecklistItem(
                task=by_key[key].task,
                completed=by_key[key].completed or item.completed,
            )

    return [by_key[k] for k in order]


def extract_checklist_items_from_message(message: Message) -> list[ChecklistItem]:
    """Extract checklist items from message markdown lines and structured metadata."""
    items: list[ChecklistItem] = []

    meta_list = message.metadata.get("plan_checklist")
    if isinstance(meta_list, list):
        for entry in meta_list:
            if isinstance(entry, dict) and "task" in entry:
                done = bool(entry.get("completed", False)) or str(
                    entry.get("status", "")
                ).lower() in {"done", "completed"}
                items.append(ChecklistItem(task=str(entry["task"]).strip(), completed=done))

    if not message.metadata.get("is_checkpoint"):
        for line in message.content.splitlines():
            match = _CHECKLIST_LINE_RE.match(line)
            if match:
                marker, task_text = match.group(1), match.group(2).strip()
                items.append(
                    ChecklistItem(
                        task=task_text,
                        completed=marker.lower() in {"x", "✓", "✔"},
                    )
                )
    return items


class TieredContextCompressor:
    """Three-stage progressive context offloader and boundary-safe compactor."""

    def __init__(
        self,
        store: ArtifactStore,
        config: CompressorConfig | None = None,
        summarizer: Summarizer | None = None,
    ) -> None:
        self.store = store
        self.config = config or CompressorConfig()
        self.summarizer = summarizer or build_default_summarizer()
        self.cumulative = CumulativeMetrics()
        self._turn_counter = 0

    @property
    def stage2_budget_tokens(self) -> int:
        return int(self.config.max_context_tokens * self.config.stage2_trigger_ratio)

    @property
    def stage3_budget_tokens(self) -> int:
        return int(self.config.max_context_tokens * self.config.stage3_trigger_ratio)

    def compress(self, messages: Sequence[Message]) -> CompressionResult:
        """Run Stages 1 -> 2 -> 3 progressively on a cloned copy of ``messages``."""
        working = [m.clone() for m in messages]
        pass_metrics = CompressionPassMetrics(tokens_before=estimate_context_tokens(working))

        # ------------------------------------------------------------------
        # Stage 1: Tool-Result Offload (always active on oversized outputs)
        # ------------------------------------------------------------------
        offloaded_count = self._run_stage1_tool_offload(working)
        tokens_s1 = estimate_context_tokens(working)
        pass_metrics.tokens_after_stage1 = tokens_s1
        pass_metrics.stage1_offloaded_count = offloaded_count
        pass_metrics.stage1_tokens_saved = max(0, pass_metrics.tokens_before - tokens_s1)

        # ------------------------------------------------------------------
        # Stage 2: Historical Write-Arg Eviction (when context > Stage 2 budget)
        # ------------------------------------------------------------------
        if tokens_s1 > self.stage2_budget_tokens:
            pass_metrics.stage2_triggered = True
            evicted_count = self._run_stage2_write_arg_eviction(working)
            tokens_s2 = estimate_context_tokens(working)
            pass_metrics.stage2_evicted_count = evicted_count
            pass_metrics.stage2_tokens_saved = max(0, tokens_s1 - tokens_s2)
        else:
            tokens_s2 = tokens_s1
        pass_metrics.tokens_after_stage2 = tokens_s2

        # ------------------------------------------------------------------
        # Stage 3: Boundary-Safe Summarization (only if still > Stage 3 budget)
        # ------------------------------------------------------------------
        active_checkpoint = self._extract_checkpoint_state(working)
        if tokens_s2 > self.stage3_budget_tokens:
            working, summarized_units, new_state = self._run_stage3_summarization(working)
            if summarized_units > 0 and new_state is not None:
                pass_metrics.stage3_triggered = True
                pass_metrics.stage3_summarized_units = summarized_units
                active_checkpoint = new_state

        tokens_s3 = estimate_context_tokens(working)
        pass_metrics.tokens_after_stage3 = tokens_s3
        pass_metrics.stage3_tokens_saved = max(0, tokens_s2 - tokens_s3)
        if active_checkpoint is not None:
            pass_metrics.compaction_cycle = active_checkpoint.compaction_cycle

        valid, integrity_errors = verify_tool_call_integrity(working)
        if not valid:
            raise RuntimeError(
                f"Tool-call boundary invariant violated after compression: {integrity_errors}"
            )

        # Update cumulative tracker.
        self.cumulative.passes += 1
        self.cumulative.stage1_offloads += pass_metrics.stage1_offloaded_count
        self.cumulative.stage1_tokens_saved += pass_metrics.stage1_tokens_saved
        if pass_metrics.stage2_triggered:
            self.cumulative.stage2_triggers += 1
        self.cumulative.stage2_evictions += pass_metrics.stage2_evicted_count
        self.cumulative.stage2_tokens_saved += pass_metrics.stage2_tokens_saved
        if pass_metrics.stage3_triggered:
            self.cumulative.stage3_compactions += 1
            self.cumulative.stage3_units_summarized += pass_metrics.stage3_summarized_units
            self.cumulative.stage3_tokens_saved += pass_metrics.stage3_tokens_saved

        return CompressionResult(
            messages=working,
            metrics=pass_metrics,
            checkpoint_state=active_checkpoint,
        )

    def _find_tool_call_meta(
        self,
        messages: Sequence[Message],
        call_id: str | None,
    ) -> tuple[str, str]:
        """Locate (tool_name, source_hint) from the assistant message matching ``call_id``."""
        if not call_id:
            return ("tool", "")
        for msg in messages:
            if msg.role == "assistant":
                for tc in msg.tool_calls:
                    if tc.call_id == call_id:
                        hint = ""
                        for key in ("path", "file_path", "command", "cmd", "query", "pattern", "url", "service"):
                            val = tc.arguments.get(key)
                            if isinstance(val, str) and val.strip():
                                hint = val.strip()[:80]
                                break
                        return (tc.name, hint)
        return ("tool", "")

    def _run_stage1_tool_offload(self, messages: list[Message]) -> int:
        offloaded = 0
        for msg in messages:
            if msg.role != "tool" or msg.metadata.get("stage1_offloaded"):
                continue

            raw_content = msg.content
            byte_len = len(raw_content.encode("utf-8"))
            tok_est = estimate_text_tokens(raw_content)
            if (
                tok_est <= self.config.stage1_tool_token_threshold
                and byte_len <= self.config.stage1_tool_byte_threshold
            ):
                continue

            inferred_tool, source_hint = self._find_tool_call_meta(messages, msg.tool_call_id)
            tool_name = msg.tool_name or inferred_tool
            record = self.store.put(
                raw_content,
                tool_name=tool_name,
                call_id=msg.tool_call_id or "",
                source_hint=source_hint,
            )
            msg.content = build_offload_preview(
                record,
                raw_content,
                head_lines=self.config.stage1_preview_head_lines,
                tail_lines=self.config.stage1_preview_tail_lines,
                max_line_chars=self.config.stage1_preview_max_line_chars,
            )
            msg.metadata["stage1_offloaded"] = True
            msg.metadata["artifact_handle"] = record.handle
            msg.metadata["original_bytes"] = record.byte_size
            msg.metadata["original_lines"] = record.line_count
            offloaded += 1

        return offloaded

    def _extract_target_path(self, arguments: dict[str, Any]) -> str:
        for key in WRITE_PATH_KEYS:
            val = arguments.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return "<inline-payload>"

    def _run_stage2_write_arg_eviction(self, messages: list[Message]) -> int:
        _sys, _ckpt, units = partition_conversation(messages)
        protected = max(0, self.config.protected_recent_turns)
        if len(units) <= protected:
            return 0

        eligible_units = units[:-protected] if protected > 0 else units
        evicted_count = 0

        for unit in eligible_units:
            for msg in unit.messages:
                if msg.role != "assistant" or not msg.tool_calls:
                    continue
                for tc in msg.tool_calls:
                    if tc.name.lower() not in self.config.write_tool_names:
                        continue
                    target_path = self._extract_target_path(tc.arguments)
                    for key in WRITE_PAYLOAD_KEYS:
                        if key not in tc.arguments:
                            continue
                        val = tc.arguments[key]
                        if isinstance(val, str):
                            if val.startswith(EVICTED_ARG_PREFIX):
                                continue
                            raw_bytes = val.encode("utf-8")
                            if len(raw_bytes) < self.config.stage2_min_arg_bytes:
                                continue
                            digest = hashlib.sha256(raw_bytes).hexdigest()
                            line_cnt = len(val.splitlines())
                        elif isinstance(val, (list, dict)):
                            serialized = json.dumps(val, sort_keys=True, ensure_ascii=False)
                            raw_bytes = serialized.encode("utf-8")
                            if len(raw_bytes) < self.config.stage2_min_arg_bytes:
                                continue
                            digest = hashlib.sha256(raw_bytes).hexdigest()
                            line_cnt = len(serialized.splitlines())
                        else:
                            continue

                        pointer = (
                            f'{EVICTED_ARG_PREFIX}path="{target_path}" field="{key}" '
                            f"bytes={len(raw_bytes)} lines={line_cnt} sha256={digest[:16]}]"
                        )
                        tc.arguments[key] = pointer
                        msg.metadata.setdefault("evicted_write_args", []).append(
                            {
                                "path": target_path,
                                "field": key,
                                "bytes": len(raw_bytes),
                                "lines": line_cnt,
                                "sha256": digest[:16],
                            }
                        )
                        evicted_count += 1

        return evicted_count

    @staticmethod
    def _extract_checkpoint_state(messages: Sequence[Message]) -> CheckpointState | None:
        for msg in messages:
            if msg.metadata.get("is_checkpoint"):
                raw_state = msg.metadata.get("checkpoint_state")
                if isinstance(raw_state, dict):
                    return CheckpointState.from_dict(raw_state)
        return None

    def _collect_unit_digest(
        self,
        unit: AtomicTurnUnit,
        turn_index: int,
    ) -> tuple[TurnDigestInput, list[str], dict[str, str]]:
        handles: list[str] = []
        file_ptrs: dict[str, str] = {}

        for msg in unit.messages:
            meta_handle = msg.metadata.get("artifact_handle")
            if isinstance(meta_handle, str) and meta_handle not in handles:
                handles.append(meta_handle)
            for h in extract_artifact_handles(msg.content):
                if h not in handles:
                    handles.append(h)
            for tc in msg.tool_calls:
                serialized_args = json.dumps(tc.arguments, sort_keys=True)
                for h in extract_artifact_handles(serialized_args):
                    if h not in handles:
                        handles.append(h)
                if tc.name.lower() in self.config.write_tool_names:
                    path = self._extract_target_path(tc.arguments)
                    if path != "<inline-payload>":
                        file_ptrs[path] = f"modified via {tc.name}"
            for evicted in msg.metadata.get("evicted_write_args", []):
                if isinstance(evicted, dict) and "path" in evicted:
                    p = str(evicted["path"])
                    file_ptrs[p] = (
                        f"bytes={evicted.get('bytes', 0)}, sha256={evicted.get('sha256', '')}"
                    )

        head = unit.messages[0]
        tool_summaries: list[str] = []
        if head.role == "assistant" and head.tool_calls:
            for tc in head.tool_calls:
                key_hint = ""
                for k in ("path", "file_path", "command", "cmd", "pattern", "handle", "query"):
                    v = tc.arguments.get(k)
                    if isinstance(v, str) and v.strip():
                        key_hint = f"({v.strip()[:48]})"
                        break
                tool_summaries.append(f"tool={tc.name}{key_hint}")

        digest = TurnDigestInput(
            turn_index=turn_index,
            role=head.role,
            content=head.content,
            tool_summary=", ".join(tool_summaries),
            artifact_handles=tuple(handles),
            file_pointers=tuple(file_ptrs.keys()),
        )
        return digest, handles, file_ptrs

    def _render_checkpoint_message(
        self,
        state: CheckpointState,
        *,
        compact_mode: bool = False,
    ) -> Message:
        sections: list[str] = [
            f"[STRUCTURED_STATE_CHECKPOINT cycle={state.compaction_cycle} "
            f"summarized_turns={state.summarized_turn_count}]"
        ]

        sections.append("## Original Objective")
        sections.append(state.original_objective or "(No explicit user objective recorded)")

        if state.plan_checklist:
            sections.append("## Active Plan Checklist")
            for item in state.plan_checklist:
                mark = "x" if item.completed else " "
                sections.append(f"- [{mark}] {item.task}")

        if state.artifact_handles:
            sections.append("## Offloaded Artifact Handles")
            for handle in state.artifact_handles:
                if self.store.has_handle(handle):
                    rec = self.store.get_record(handle)
                    if compact_mode:
                        hint_part = f" hint={rec.source_hint}" if rec.source_hint else ""
                        sections.append(
                            f"- {rec.handle} (tool={rec.tool_name} lines={rec.line_count}{hint_part})"
                        )
                    else:
                        hint_part = f", hint={rec.source_hint}" if rec.source_hint else ""
                        sections.append(
                            f"- {rec.handle} (tool={rec.tool_name}, lines={rec.line_count}, "
                            f"bytes={rec.byte_size}{hint_part})"
                        )
                else:
                    sections.append(f"- {handle}")

        if state.file_pointers:
            sections.append("## Workspace File Pointers")
            for path, desc in state.file_pointers.items():
                sections.append(f"- {path} [{desc}]")

        if state.progress_bullets:
            sections.append("## Condensed Progress History")
            for bullet in state.progress_bullets:
                sections.append(f"- {bullet}")

        return Message(
            role="user",
            content="\n".join(sections),
            metadata={
                "is_checkpoint": True,
                "compaction_cycle": state.compaction_cycle,
                "checkpoint_state": state.to_dict(),
            },
        )

    def _build_checkpoint_for_split(
        self,
        prior_state: CheckpointState | None,
        units_to_summarize: Sequence[AtomicTurnUnit],
        all_units: Sequence[AtomicTurnUnit],
        *,
        max_bullets: int,
        compact_mode: bool = False,
    ) -> tuple[CheckpointState, Message]:
        cycle = (prior_state.compaction_cycle if prior_state else 0) + 1

        # 1. Strictly preserve original objective from prior checkpoint or first user prompt.
        objective = prior_state.original_objective if prior_state else ""
        if not objective:
            for unit in all_units:
                first_msg = unit.messages[0]
                if first_msg.role == "user" and not first_msg.metadata.get("is_checkpoint"):
                    objective = first_msg.content.strip()
                    break

        # 2. Merge active plan checklist items without losing completed or pending tasks.
        discovered_checklist: list[ChecklistItem] = []
        for unit in all_units:
            for msg in unit.messages:
                discovered_checklist.extend(extract_checklist_items_from_message(msg))
        merged_checklist = _merge_checklist(
            prior_state.plan_checklist if prior_state else (),
            discovered_checklist,
        )

        # 3. Accumulate all artifact handles and file pointers from compacted units.
        merged_handles: list[str] = list(prior_state.artifact_handles) if prior_state else []
        merged_files: dict[str, str] = dict(prior_state.file_pointers) if prior_state else {}
        digest_inputs: list[TurnDigestInput] = []

        base_turn = prior_state.summarized_turn_count if prior_state else 0
        for offset, unit in enumerate(units_to_summarize, start=1):
            digest, unit_handles, unit_files = self._collect_unit_digest(unit, base_turn + offset)
            digest_inputs.append(digest)
            for h in unit_handles:
                if h not in merged_handles:
                    merged_handles.append(h)
            merged_files.update(unit_files)

        # 4. Condense older progress narrative into bounded bullets.
        progress_bullets = self.summarizer.summarize_turns(
            digest_inputs,
            previous_bullets=prior_state.progress_bullets if prior_state else (),
            max_bullets=max_bullets,
        )

        new_state = CheckpointState(
            compaction_cycle=cycle,
            original_objective=objective,
            plan_checklist=merged_checklist,
            artifact_handles=merged_handles,
            file_pointers=merged_files,
            progress_bullets=progress_bullets,
            summarized_turn_count=base_turn + len(units_to_summarize),
        )
        ckpt_msg = self._render_checkpoint_message(new_state, compact_mode=compact_mode)
        return new_state, ckpt_msg

    def _run_stage3_summarization(
        self,
        messages: list[Message],
    ) -> tuple[list[Message], int, CheckpointState | None]:
        system_msgs, checkpoint_msg, units = partition_conversation(messages)
        min_keep = max(1, self.config.min_protected_turns)
        if len(units) <= min_keep:
            return messages, 0, self._extract_checkpoint_state(messages)

        prior_state: CheckpointState | None = None
        if checkpoint_msg is not None:
            raw = checkpoint_msg.metadata.get("checkpoint_state")
            if isinstance(raw, dict):
                prior_state = CheckpointState.from_dict(raw)

        initial_keep = min(len(units) - 1, max(min_keep, self.config.protected_recent_turns))

        best_messages = messages
        best_summarized = 0
        best_state: CheckpointState | None = prior_state

        # Try keeping configured protected turns first; if aggressive budget still exceeded,
        # step down toward min_protected_turns and tighten bullet count while keeping
        # Objective + Checklist + Artifact Handles 100% intact.
        for keep_tail in range(initial_keep, min_keep - 1, -1):
            units_to_summarize = units[:-keep_tail]
            tail_units = units[-keep_tail:]
            if not units_to_summarize:
                continue

            for bullet_cap, compact_flag in (
                (self.config.stage3_max_summary_bullets, False),
                (max(3, self.config.stage3_max_summary_bullets // 2), True),
                (2, True),
            ):
                candidate_state, ckpt_rendered = self._build_checkpoint_for_split(
                    prior_state,
                    units_to_summarize,
                    units,
                    max_bullets=bullet_cap,
                    compact_mode=compact_flag,
                )
                flattened_tail = [m for u in tail_units for m in u.messages]
                assembled = [*system_msgs, ckpt_rendered, *flattened_tail]
                best_messages = assembled
                best_summarized = len(units_to_summarize)
                best_state = candidate_state

                if estimate_context_tokens(assembled) <= self.stage3_budget_tokens:
                    return assembled, best_summarized, best_state

        return best_messages, best_summarized, best_state
