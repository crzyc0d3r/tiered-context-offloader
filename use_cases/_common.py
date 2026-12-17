"""Shared strict validation, fair sliding-window baseline, and oracle helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re
from typing import Any

from tiered_context_offloader import (
    Message,
    estimate_context_tokens,
    estimate_text_tokens,
    extract_artifact_handles,
    partition_conversation,
    verify_tool_call_integrity,
)

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{2,47}$")
VALUE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,63}$")
_CHECKPOINT_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
_CHECKPOINT_CHECKLIST_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)?\s*\[([ xX✓✔])\]\s+(.+?)\s*$")
_CHECKPOINT_FILE_PTR_RE = re.compile(r"^\s*-\s+(\S+)\s+\[([^\[\]]*)\]\s*$")
_PROGRESS_STRUCTURE_RE = re.compile(
    r"(?:\bturn\s+\d+\b|\btool=[a-z0-9_.-]+|\bartifact://[0-9a-f]{16}\b|\b(?:handles|files)=)",
    re.IGNORECASE,
)


def validate_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an exact integer (rejecting booleans, floats, None, and out-of-range values)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def validate_strict_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_exclusive: bool = False,
    max_exclusive: bool = False,
) -> float:
    """Validate a finite numeric float (rejecting booleans, NaN, Inf, and out-of-range values)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_exclusive and numeric <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {numeric}")
        if not min_exclusive and numeric < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {numeric}")
    if max_value is not None:
        if max_exclusive and numeric >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {numeric}")
        if not max_exclusive and numeric > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {numeric}")
    return numeric


def validate_non_empty_str(
    value: Any,
    name: str,
    *,
    single_line: bool = False,
) -> str:
    """Validate a non-empty, non-whitespace string (optionally rejecting newlines/control chars)."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string, got {type(value).__name__}")
    if single_line and (
        any(ord(ch) < 32 or ord(ch) == 127 or ch in "\x85\u2028\u2029" for ch in value)
        or len(value.splitlines()) > 1
    ):
        raise ValueError(
            f"{name} must be a single-line string without line breaks or control characters: {value!r}"
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty or whitespace")
    return cleaned


def validate_identifier(
    value: Any,
    name: str,
    *,
    pattern: re.Pattern[str] = ID_PATTERN,
) -> str:
    """Validate a structured identifier with no traversal characters, newlines, or whitespace."""
    cleaned = validate_non_empty_str(value, name, single_line=True)
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(f"{name} contains forbidden path characters: {cleaned!r}")
    if not pattern.match(cleaned):
        raise ValueError(f"{name} has invalid identifier format: {cleaned!r}")
    return cleaned


def validate_relative_path(value: Any, name: str) -> str:
    """Validate a clean POSIX-style relative workspace path without quotes, whitespace, or traversal."""
    cleaned = validate_non_empty_str(value, name, single_line=True)
    if (
        "\\" in cleaned
        or '"' in cleaned
        or "'" in cleaned
        or any(ch.isspace() for ch in cleaned)
    ):
        raise ValueError(
            f"{name} must use clean unquoted forward-slash relative paths without whitespace: {cleaned!r}"
        )
    if cleaned.startswith("/") or ":" in cleaned:
        raise ValueError(f"{name} must be a relative path without drive or root prefix: {cleaned!r}")
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{name} contains invalid or traversal path segment: {cleaned!r}")
    return cleaned


def validate_record_sequence(
    items: Any,
    name: str,
    *,
    min_len: int = 1,
) -> list[Any]:
    """Validate a non-empty ordered sequence of records (rejecting strings, bytes, and mappings)."""
    if (
        items is None
        or isinstance(items, (str, bytes, bytearray, Mapping))
        or not isinstance(items, Sequence)
    ):
        raise ValueError(
            f"{name} must be a sequence of records (not str, bytes, or mapping), "
            f"got {type(items).__name__}"
        )
    copied = list(items)
    if len(copied) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} item(s), got {len(copied)}")
    return copied


def clamp_ratio(value: float) -> float:
    """Clamp a finite floating-point ratio cleanly to [0.0, 1.0]."""
    numeric = validate_strict_float(value, "ratio")
    return max(0.0, min(1.0, numeric))


def parse_rendered_checkpoint(message: Message) -> dict[str, Any]:
    """Parse LLM-visible structured checkpoint sections directly from ``message.content``.

    Also safely inspects ``message.metadata['checkpoint_state']`` only when it is a
    well-formed dict, avoiding crashes on corrupted metadata while verifying that the
    rendered text presented to the model contains the preserved pointers, checklist
    items, artifact handles, and condensed progress bullets.
    """
    sections: dict[str, list[str]] = {}
    current_section: str | None = None
    for raw_line in message.content.splitlines():
        heading_match = _CHECKPOINT_HEADING_RE.match(raw_line)
        if heading_match:
            current_section = heading_match.group(1).strip()
            sections.setdefault(current_section, [])
            continue
        if current_section is not None and raw_line.strip():
            sections[current_section].append(raw_line)

    rendered_checklist: dict[str, bool] = {}
    for line in sections.get("Active Plan Checklist", []):
        match = _CHECKPOINT_CHECKLIST_RE.match(line)
        if match:
            marker, task_text = match.group(1), match.group(2).strip()
            if task_text:
                rendered_checklist[task_text] = marker.lower() in {"x", "✓", "✔"}

    rendered_handles: list[str] = []
    for line in sections.get("Offloaded Artifact Handles", []):
        for handle in extract_artifact_handles(line):
            if handle not in rendered_handles:
                rendered_handles.append(handle)

    rendered_file_pointers: dict[str, str] = {}
    for line in sections.get("Workspace File Pointers", []):
        match = _CHECKPOINT_FILE_PTR_RE.match(line)
        if match:
            rendered_file_pointers[match.group(1).strip()] = match.group(2).strip()

    rendered_progress_bullets: list[str] = [
        line.strip()[2:].strip()
        for line in sections.get("Condensed Progress History", [])
        if line.strip().startswith("- ") and line.strip()[2:].strip()
    ]

    raw_ckpt = message.metadata.get("checkpoint_state")
    has_valid_state_dict = isinstance(raw_ckpt, dict)
    state_progress_bullets: list[str] = []
    if has_valid_state_dict:
        raw_bullets = raw_ckpt.get("progress_bullets", [])
        if isinstance(raw_bullets, list):
            state_progress_bullets = [
                item.strip() for item in raw_bullets if isinstance(item, str) and item.strip()
            ]

    state_bullet_set = set(state_progress_bullets)
    verified_progress_bullets = (
        [b for b in rendered_progress_bullets if b in state_bullet_set]
        if has_valid_state_dict
        else []
    )
    effective_progress_count = (
        min(len(rendered_progress_bullets), len(state_progress_bullets))
        if has_valid_state_dict
        else 0
    )

    return {
        "sections": sections,
        "checklist": rendered_checklist,
        "handles": rendered_handles,
        "file_pointers": rendered_file_pointers,
        "rendered_progress_bullets": rendered_progress_bullets,
        "state_progress_bullets": state_progress_bullets,
        "verified_progress_bullets": verified_progress_bullets,
        "has_valid_state_dict": has_valid_state_dict,
        "progress_bullets_count": effective_progress_count,
    }


def count_grounded_progress_bullets(
    bullets: Sequence[str],
    expected_tokens: Sequence[str],
) -> int:
    """Count condensed progress bullets grounded in session-specific markers and turn structure."""
    normalized_tokens: list[str] = []
    seen: set[str] = set()
    for tok in expected_tokens:
        if not isinstance(tok, str):
            continue
        cleaned = tok.strip().lower()
        if len(cleaned) >= 2 and cleaned not in seen:
            seen.add(cleaned)
            normalized_tokens.append(cleaned)
    if not normalized_tokens:
        return 0

    short_patterns = [
        re.compile(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])")
        for tok in normalized_tokens
        if len(tok) < 4
    ]
    long_tokens = [tok for tok in normalized_tokens if len(tok) >= 4]

    grounded = 0
    for bullet in bullets:
        if not isinstance(bullet, str):
            continue
        lowered = bullet.strip().lower()
        if not lowered or not _PROGRESS_STRUCTURE_RE.search(lowered):
            continue
        if any(tok in lowered for tok in long_tokens) or any(
            pat.search(lowered) for pat in short_patterns
        ):
            grounded += 1
    return grounded


def _clip_tool_output_inline(
    text: str,
    head_lines: int,
    tail_lines: int,
    *,
    max_line_chars: int = 140,
) -> str:
    def _clip_line(line: str) -> str:
        if len(line) <= max_line_chars:
            return line
        keep = max(20, max_line_chars - 16)
        return f"{line[:keep]} ...[+{len(line) - keep} chars]"

    lines = text.splitlines()
    if not lines:
        return text

    if len(lines) == 1 and len(lines[0]) > max_line_chars * 2:
        raw_line = lines[0]
        half = max(40, max_line_chars)
        omitted_chars = len(raw_line) - (2 * half)
        return (
            f"[TRUNCATED_TOOL_OUTPUT lines=1 chars={len(raw_line)} omitted_chars={omitted_chars}]\n"
            f"{raw_line[:half]}\n"
            f"... [{omitted_chars} chars truncated without persistence] ...\n"
            f"{raw_line[-half:]}"
        )

    if len(lines) <= head_lines + tail_lines:
        clipped_lines = [_clip_line(ln) for ln in lines]
        rendered = "\n".join(clipped_lines)
        if rendered == text:
            return text
        return f"[TRUNCATED_TOOL_OUTPUT lines={len(lines)} omitted=0]\n{rendered}"

    omitted = len(lines) - head_lines - tail_lines
    head = "\n".join(_clip_line(ln) for ln in lines[:head_lines])
    tail = "\n".join(_clip_line(ln) for ln in lines[-tail_lines:])
    return (
        f"[TRUNCATED_TOOL_OUTPUT lines={len(lines)} omitted={omitted}]\n"
        f"{head}\n... [{omitted} lines truncated without persistence] ...\n{tail}"
    )


def _fit_single_tool_output_to_budget(
    active: list[Message],
    budget: int,
) -> bool:
    """Tighten oversized tool outputs in the sole remaining unit to stay within ``budget``."""
    changed = False
    for msg in active:
        if msg.role != "tool":
            continue
        if estimate_context_tokens(active) <= budget:
            break
        raw = msg.content
        if len(raw) <= 64:
            continue
        # Iteratively trim character span while preserving head/tail marker until within budget.
        limit = min(len(raw) // 2, max(48, budget * 2))
        while estimate_context_tokens(active) > budget and limit >= 24:
            half = max(12, limit // 2)
            omitted = max(0, len(raw) - (2 * half))
            msg.content = (
                f"[TRUNCATED_TOOL_OUTPUT chars={len(raw)} omitted_chars={omitted}]\n"
                f"{raw[:half]} ... {raw[-half:]}"
            )
            changed = True
            if estimate_context_tokens(active) <= budget:
                break
            limit //= 2
    return changed


def run_sliding_window_baseline(
    system_message: Message,
    turns: Sequence[Sequence[Message]],
    *,
    max_context_tokens: int,
    tool_clip_token_threshold: int = 200,
    clip_head_lines: int = 3,
    clip_tail_lines: int = 3,
) -> dict[str, Any]:
    """Run a fair, boundary-safe FIFO sliding-window baseline with identical token budget.

    This baseline preserves atomic ``tool_call`` / ``tool_result`` pairs using
    ``partition_conversation`` and clips oversized tool results inline to a
    bounded head/tail snippet without writing to an external ArtifactStore.
    When rolling context exceeds ``max_context_tokens``, it evicts the oldest
    non-system atomic turn units until the context fits inside the budget.
    """
    budget = validate_strict_int(max_context_tokens, "max_context_tokens", min_value=120)
    clip_thresh = validate_strict_int(
        tool_clip_token_threshold, "tool_clip_token_threshold", min_value=20
    )
    head_n = validate_strict_int(clip_head_lines, "clip_head_lines", min_value=1, max_value=20)
    tail_n = validate_strict_int(clip_tail_lines, "clip_tail_lines", min_value=1, max_value=20)
    if not isinstance(system_message, Message):
        raise ValueError("system_message must be a Message instance")
    turn_list = validate_record_sequence(turns, "turns", min_len=1)

    active: list[Message] = [system_message.clone()]
    dropped_units = 0
    clipped_outputs = 0
    all_boundaries_valid = True

    for turn_group in turn_list:
        turn_items = validate_record_sequence(turn_group, "turn_messages", min_len=1)
        cloned_turn: list[Message] = []
        for raw_msg in turn_items:
            if not isinstance(raw_msg, Message):
                raise ValueError("Every turn entry must be a Message instance")
            msg = raw_msg.clone()
            if msg.role == "tool" and estimate_text_tokens(msg.content) > clip_thresh:
                clipped = _clip_tool_output_inline(msg.content, head_n, tail_n)
                if clipped != msg.content:
                    msg.content = clipped
                    clipped_outputs += 1
            cloned_turn.append(msg)

        active.extend(cloned_turn)

        while estimate_context_tokens(active) > budget:
            sys_msgs, _ckpt, units = partition_conversation(active)
            if len(units) <= 1:
                if _fit_single_tool_output_to_budget(active, budget):
                    clipped_outputs += 1
                break
            remaining = units[1:]
            dropped_units += 1
            active = [*sys_msgs, *(m for unit in remaining for m in unit.messages)]

        ok, _errs = verify_tool_call_integrity(active)
        if not ok:
            all_boundaries_valid = False

    final_tokens = estimate_context_tokens(active)
    return {
        "messages": active,
        "final_tokens": final_tokens,
        "dropped_units": dropped_units,
        "clipped_outputs": clipped_outputs,
        "tool_pair_integrity_valid": all_boundaries_valid,
        "within_token_budget": final_tokens <= budget,
    }
