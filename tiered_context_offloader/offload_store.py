"""Content-addressed filesystem store for offloaded tool outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable


ARTIFACT_URI_SCHEME = "artifact://"
ARTIFACT_HANDLE_RE = re.compile(r"artifact://[0-9a-f]{16,64}")


def estimate_text_tokens(text: str) -> int:
    """Estimate token count deterministically using word/punctuation chunks and UTF-8 bytes."""
    if not text:
        return 0
    byte_est = (len(text.encode("utf-8")) + 3) // 4
    chunks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    # Long identifiers or encoded strings split into ~4-char subwords in BPE tokenizers.
    subword_count = 0
    for chunk in chunks:
        if len(chunk) <= 6:
            subword_count += 1
        else:
            subword_count += (len(chunk) + 3) // 4
    return max(1, (byte_est + subword_count) // 2)


@dataclass(frozen=True)
class ArtifactRecord:
    """Metadata record for an offloaded payload stored on disk."""

    handle: str
    artifact_id: str
    sha256: str
    tool_name: str
    call_id: str
    byte_size: int
    line_count: int
    token_estimate: int
    blob_path: str
    source_hint: str = ""


@dataclass(frozen=True)
class ArtifactSlice:
    """Structured result for a line-range read on an offloaded artifact."""

    handle: str
    start_line: int
    end_line: int
    total_lines: int
    text: str


@dataclass(frozen=True)
class GrepMatch:
    """Single regex match inside an offloaded artifact."""

    handle: str
    line_number: int
    line: str
    context_before: tuple[str, ...] = ()
    context_after: tuple[str, ...] = ()


class ArtifactStore:
    """Content-addressed workspace store for oversized tool outputs.

    Payloads are keyed by SHA-256 digest so identical outputs deduplicate
    deterministically to the same ``artifact://<id>`` handle.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.blobs_dir = self.root_dir / "blobs"
        self.meta_dir = self.root_dir / "meta"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, ArtifactRecord] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for meta_file in sorted(self.meta_dir.glob("*.json")):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                record = ArtifactRecord(**raw)
            except (OSError, json.JSONDecodeError, TypeError):
                continue
            self._records[record.artifact_id] = record

    @staticmethod
    def _normalize_id(handle_or_id: str) -> str:
        cleaned = handle_or_id.strip()
        if cleaned.startswith(ARTIFACT_URI_SCHEME):
            cleaned = cleaned[len(ARTIFACT_URI_SCHEME) :]
        return cleaned.lower()

    def _resolve_id_for_digest(self, sha256_hex: str) -> str:
        # Start with 16 hex chars (64 bits); extend only on theoretical hash prefix collision.
        for width in range(16, len(sha256_hex) + 1, 4):
            candidate = sha256_hex[:width]
            existing = self._records.get(candidate)
            if existing is None or existing.sha256 == sha256_hex:
                return candidate
        return sha256_hex

    def put(
        self,
        content: str,
        *,
        tool_name: str = "tool",
        call_id: str = "",
        source_hint: str = "",
    ) -> ArtifactRecord:
        """Persist verbatim payload content and return its content-addressed record."""
        encoded = content.encode("utf-8")
        sha256_hex = hashlib.sha256(encoded).hexdigest()
        artifact_id = self._resolve_id_for_digest(sha256_hex)
        existing = self._records.get(artifact_id)
        if existing is not None and Path(existing.blob_path).is_file():
            return existing

        handle = f"{ARTIFACT_URI_SCHEME}{artifact_id}"
        blob_path = self.blobs_dir / f"{artifact_id}.txt"
        meta_path = self.meta_dir / f"{artifact_id}.json"

        lines = content.splitlines()
        line_count = len(lines) if content else 0
        record = ArtifactRecord(
            handle=handle,
            artifact_id=artifact_id,
            sha256=sha256_hex,
            tool_name=tool_name,
            call_id=call_id,
            byte_size=len(encoded),
            line_count=line_count,
            token_estimate=estimate_text_tokens(content),
            blob_path=str(blob_path),
            source_hint=source_hint,
        )

        blob_path.write_bytes(encoded)
        meta_path.write_text(
            json.dumps(asdict(record), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._records[artifact_id] = record
        return record

    def get_record(self, handle: str) -> ArtifactRecord:
        """Look up metadata for an ``artifact://...`` handle or prefix."""
        target = self._normalize_id(handle)
        if not target:
            raise KeyError("Empty artifact handle")
        if target in self._records:
            return self._records[target]
        prefix_hits = [
            rec
            for aid, rec in self._records.items()
            if aid.startswith(target) or rec.sha256.startswith(target)
        ]
        if len(prefix_hits) == 1:
            return prefix_hits[0]
        if len(prefix_hits) > 1:
            raise KeyError(f"Ambiguous artifact handle prefix: {handle}")
        raise KeyError(f"Unknown artifact handle: {handle}")

    def has_handle(self, handle: str) -> bool:
        try:
            self.get_record(handle)
            return True
        except KeyError:
            return False

    def list_records(self) -> list[ArtifactRecord]:
        return list(self._records.values())

    def list_handles(self) -> list[str]:
        return [rec.handle for rec in self._records.values()]

    def read_raw(self, handle: str) -> str:
        """Read the entire verbatim payload for ``handle``."""
        record = self.get_record(handle)
        return Path(record.blob_path).read_text(encoding="utf-8")

    def read_slice(
        self,
        handle: str,
        start_line: int = 1,
        end_line: int | None = None,
        *,
        include_line_numbers: bool = False,
    ) -> ArtifactSlice:
        """Read a 1-indexed inclusive line range as a structured slice."""
        record = self.get_record(handle)
        raw = Path(record.blob_path).read_text(encoding="utf-8")
        lines = raw.splitlines()
        total = len(lines)
        if total == 0:
            return ArtifactSlice(
                handle=record.handle,
                start_line=0,
                end_line=0,
                total_lines=0,
                text="",
            )

        clamped_start = max(1, start_line)
        clamped_end = total if end_line is None else min(total, end_line)
        if clamped_start > total or clamped_end < clamped_start:
            return ArtifactSlice(
                handle=record.handle,
                start_line=clamped_start,
                end_line=max(clamped_start - 1, clamped_end),
                total_lines=total,
                text="",
            )

        selected = lines[clamped_start - 1 : clamped_end]
        if include_line_numbers:
            width = len(str(clamped_end))
            text = "\n".join(
                f"{line_no:>{width}} | {line}"
                for line_no, line in enumerate(selected, start=clamped_start)
            )
        else:
            text = "\n".join(selected)

        return ArtifactSlice(
            handle=record.handle,
            start_line=clamped_start,
            end_line=clamped_end,
            total_lines=total,
            text=text,
        )

    def read_artifact(
        self,
        handle: str,
        start_line: int = 1,
        end_line: int | None = None,
        *,
        include_line_numbers: bool = False,
    ) -> str:
        """Read a 1-indexed inclusive line range from an offloaded artifact."""
        return self.read_slice(
            handle,
            start_line=start_line,
            end_line=end_line,
            include_line_numbers=include_line_numbers,
        ).text

    def grep_artifacts(
        self,
        pattern: str,
        handle: str | None = None,
        *,
        ignore_case: bool = False,
        context_lines: int = 0,
        max_matches: int = 100,
    ) -> list[GrepMatch]:
        """Search offloaded artifacts by regular expression.

        If ``handle`` is provided, restricts the search to that artifact;
        otherwise searches all stored artifacts in deterministic order.
        """
        flags = re.IGNORECASE if ignore_case else 0
        compiled = re.compile(pattern, flags)
        if handle is not None:
            records: Iterable[ArtifactRecord] = [self.get_record(handle)]
        else:
            records = self.list_records()
        if max_matches <= 0:
            return []

        matches: list[GrepMatch] = []
        ctx = max(0, context_lines)
        for record in records:
            raw = Path(record.blob_path).read_text(encoding="utf-8")
            lines = raw.splitlines()
            for idx, line in enumerate(lines):
                if compiled.search(line):
                    before_start = max(0, idx - ctx)
                    after_end = min(len(lines), idx + 1 + ctx)
                    matches.append(
                        GrepMatch(
                            handle=record.handle,
                            line_number=idx + 1,
                            line=line,
                            context_before=tuple(lines[before_start:idx]),
                            context_after=tuple(lines[idx + 1 : after_end]),
                        )
                    )
                    if len(matches) >= max_matches:
                        return matches
        return matches


def build_offload_preview(
    record: ArtifactRecord,
    content: str,
    *,
    head_lines: int = 4,
    tail_lines: int = 4,
    max_line_chars: int = 140,
) -> str:
    """Format a compact in-context stub containing head/tail preview and handle."""

    def _clip_line(line: str) -> str:
        if len(line) <= max_line_chars:
            return line
        keep = max(20, max_line_chars - 16)
        return f"{line[:keep]} ...[+{len(line) - keep} chars]"

    header = (
        f"[OFFLOADED_TOOL_RESULT handle={record.handle} "
        f"tool={record.tool_name} bytes={record.byte_size} "
        f"lines={record.line_count} est_tokens={record.token_estimate} "
        f"sha256={record.sha256[:16]}]\n"
        f'Retrieval: grep_artifacts(pattern, handle="{record.handle}") '
        f'or read_artifact("{record.handle}", start_line, end_line)'
    )

    lines = content.splitlines()
    if not lines:
        return header

    # Single-line giant payload (e.g., minified JSON): show bounded prefix and suffix.
    if len(lines) == 1 and len(lines[0]) > max_line_chars * 2:
        raw_line = lines[0]
        half = max(40, max_line_chars)
        omitted_chars = len(raw_line) - (2 * half)
        return (
            f"{header}\n"
            f"--- HEAD (chars 1..{half}) ---\n"
            f"{raw_line[:half]}\n"
            f"... [{omitted_chars} chars omitted; full payload at {record.handle}] ...\n"
            f"--- TAIL (last {half} chars) ---\n"
            f"{raw_line[-half:]}"
        )

    total = len(lines)
    if total <= head_lines + tail_lines:
        rendered = "\n".join(_clip_line(ln) for ln in lines)
        return f"{header}\n--- PREVIEW (lines 1..{total}) ---\n{rendered}"

    head_chunk = "\n".join(_clip_line(ln) for ln in lines[:head_lines])
    tail_start_idx = total - tail_lines
    tail_chunk = "\n".join(_clip_line(ln) for ln in lines[tail_start_idx:])
    omitted = total - head_lines - tail_lines
    return (
        f"{header}\n"
        f"--- HEAD (lines 1..{head_lines}) ---\n"
        f"{head_chunk}\n"
        f"... [{omitted} lines omitted; query via {record.handle}] ...\n"
        f"--- TAIL (lines {tail_start_idx + 1}..{total}) ---\n"
        f"{tail_chunk}"
    )


def extract_artifact_handles(text: str) -> list[str]:
    """Return unique ``artifact://...`` handles appearing in ``text`` in first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in ARTIFACT_HANDLE_RE.findall(text):
        lowered = match.lower()
        if lowered not in seen:
            seen.add(lowered)
            ordered.append(lowered)
    return ordered
