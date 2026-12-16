"""Optional stdlib HTTP LLM summarizers and deterministic extractive summarizer."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Callable, Protocol, Sequence
import urllib.error
import urllib.request


HttpTransport = Callable[[urllib.request.Request, float], bytes]


def _default_transport(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


@dataclass(frozen=True)
class TurnDigestInput:
    """Normalized turn entry passed to Stage-3 summarizers."""

    turn_index: int
    role: str
    content: str
    tool_summary: str = ""
    artifact_handles: tuple[str, ...] = ()
    file_pointers: tuple[str, ...] = ()


class Summarizer(Protocol):
    """Interface for condensing older turns into concise progress bullets."""

    def summarize_turns(
        self,
        entries: Sequence[TurnDigestInput],
        previous_bullets: Sequence[str] = (),
        *,
        max_bullets: int = 10,
    ) -> list[str]:
        ...


_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")
_HIGH_SIGNAL_RE = re.compile(
    r"(artifact://[0-9a-f]+|[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,6}|"
    r"\b(?:error|fix|patched|verified|found|root|bug|pass|fail|config|token|sha256)\b|"
    r"\b[A-Z][A-Z0-9_]{3,}\b)",
    re.IGNORECASE,
)


def _jaccard_similarity(a: str, b: str) -> float:
    tokens_a = set(_TOKEN_RE.findall(a.lower()))
    tokens_b = set(_TOKEN_RE.findall(b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def _clean_single_line(text: str, max_chars: int = 160) -> str:
    collapsed = " ".join(text.strip().split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[: max_chars - 3].rstrip()}..."


class DeterministicExtractiveSummarizer:
    """Information-density extractive summarizer requiring zero external APIs.

    Scores candidate turn observations by structural signal (tool actions,
    file paths, artifact handles, identifiers, and error/fix markers),
    deduplicates near-identical bullets via Jaccard overlap, and maintains a
    bounded chronological progress digest across multiple compaction cycles.
    """

    def __init__(self, *, max_bullet_chars: int = 165, similarity_cutoff: float = 0.72) -> None:
        self.max_bullet_chars = max_bullet_chars
        self.similarity_cutoff = similarity_cutoff

    def _score_text(self, text: str, has_tool: bool, has_artifact: bool) -> float:
        signals = len(_HIGH_SIGNAL_RE.findall(text))
        word_count = len(text.split())
        brevity_bonus = 1.0 if 4 <= word_count <= 32 else 0.4
        score = float(signals) * 1.6 + brevity_bonus
        if has_tool:
            score += 1.5
        if has_artifact:
            score += 2.0
        return score

    def _extract_candidate_from_entry(self, entry: TurnDigestInput) -> tuple[float, int, str] | None:
        parts: list[str] = []
        if entry.tool_summary:
            parts.append(entry.tool_summary)

        if entry.role == "user":
            snippet = _clean_single_line(entry.content, self.max_bullet_chars - 24)
            if snippet:
                bullet = f"User update (turn {entry.turn_index}): {snippet}"
                return (self._score_text(snippet, False, False) + 1.2, entry.turn_index, bullet)
            return None

        if entry.role == "assistant":
            # Pick highest-signal sentence from assistant text if present.
            raw_lines = [
                ln.strip(" -*\t")
                for ln in re.split(r"[\n]|(?<=[.!?])\s+", entry.content)
                if ln.strip()
                and not ln.strip().startswith(("[ ]", "[x]", "[X]", "- [ ]", "- [x]"))
            ]
            best_sentence = ""
            best_sent_score = -1.0
            for sent in raw_lines:
                sc = self._score_text(sent, bool(entry.tool_summary), bool(entry.artifact_handles))
                if sc > best_sent_score:
                    best_sent_score = sc
                    best_sentence = sent
            if best_sentence:
                parts.append(_clean_single_line(best_sentence, 105))

        if entry.artifact_handles:
            parts.append(f"handles={','.join(entry.artifact_handles)}")
        if entry.file_pointers:
            parts.append(f"files={','.join(entry.file_pointers)}")

        if not parts:
            return None

        combined = _clean_single_line(
            f"Turn {entry.turn_index}: " + " | ".join(parts),
            self.max_bullet_chars,
        )
        score = self._score_text(
            combined,
            bool(entry.tool_summary),
            bool(entry.artifact_handles),
        )
        return (score, entry.turn_index, combined)

    def summarize_turns(
        self,
        entries: Sequence[TurnDigestInput],
        previous_bullets: Sequence[str] = (),
        *,
        max_bullets: int = 10,
    ) -> list[str]:
        if max_bullets <= 0:
            return []

        scored_candidates: list[tuple[float, int, str]] = []
        # Carry prior digest items with slightly decayed base priority so newer critical
        # milestones fit while high-signal earlier items still compete fairly.
        for idx, bullet in enumerate(previous_bullets):
            cleaned = _clean_single_line(bullet, self.max_bullet_chars)
            if cleaned:
                base_score = self._score_text(cleaned, "tool=" in cleaned, "artifact://" in cleaned)
                scored_candidates.append((base_score * 0.9, -len(previous_bullets) + idx, cleaned))

        for entry in entries:
            cand = self._extract_candidate_from_entry(entry)
            if cand is not None:
                scored_candidates.append(cand)

        # Rank by descending information score, breaking ties by recency.
        ranked = sorted(scored_candidates, key=lambda item: (item[0], item[1]), reverse=True)

        accepted: list[tuple[int, str]] = []
        for _score, order_idx, text in ranked:
            if any(_jaccard_similarity(text, prev_text) >= self.similarity_cutoff for _, prev_text in accepted):
                continue
            accepted.append((order_idx, text))
            if len(accepted) >= max_bullets:
                break

        # Restore chronological order for readability.
        accepted.sort(key=lambda item: item[0])
        return [text for _, text in accepted]


def _render_summarization_prompt(
    entries: Sequence[TurnDigestInput],
    previous_bullets: Sequence[str],
    max_bullets: int,
) -> str:
    lines: list[str] = [
        f"Condense the following agent trajectory segment into at most {max_bullets} concise factual bullets.",
        "Preserve concrete file paths, artifact:// handles, root-cause findings, and tool outcomes.",
        "Return one bullet per line starting with '- '.",
    ]
    if previous_bullets:
        lines.append("\nExisting summary bullets:")
        for bullet in previous_bullets:
            lines.append(f"- {bullet}")
    lines.append("\nNew turns to fold into the summary:")
    for entry in entries:
        snippet = _clean_single_line(entry.content, 240)
        meta = []
        if entry.tool_summary:
            meta.append(entry.tool_summary)
        if entry.artifact_handles:
            meta.append(f"handles={','.join(entry.artifact_handles)}")
        if entry.file_pointers:
            meta.append(f"files={','.join(entry.file_pointers)}")
        meta_str = f" [{'; '.join(meta)}]" if meta else ""
        lines.append(f"Turn {entry.turn_index} ({entry.role}){meta_str}: {snippet}")
    return "\n".join(lines)


def _parse_llm_bullets(raw_text: str, max_bullets: int) -> list[str]:
    bullets: list[str] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        cleaned = re.sub(r"^[-*•\d.)\s]+", "", stripped).strip()
        if cleaned:
            bullets.append(_clean_single_line(cleaned, 175))
        if len(bullets) >= max_bullets:
            break
    return bullets


class OpenAISummarizer:
    """Stdlib ``urllib.request`` summarizer targeting OpenAI-compatible chat completions."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 20.0,
        fallback_on_error: bool = True,
        transport: HttpTransport | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAISummarizer")
        self.model = (model if model is not None else os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip()
        raw_base = (base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).strip()
        self.endpoint = f"{raw_base.rstrip('/')}/chat/completions"
        self.timeout = timeout
        self.fallback_on_error = fallback_on_error
        self._transport = transport or _default_transport
        self._fallback = DeterministicExtractiveSummarizer()

    def summarize_turns(
        self,
        entries: Sequence[TurnDigestInput],
        previous_bullets: Sequence[str] = (),
        *,
        max_bullets: int = 10,
    ) -> list[str]:
        prompt = _render_summarization_prompt(entries, previous_bullets, max_bullets)
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "You compress tool-using engineering trajectories into loss-minimized factual checkpoints.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            raw_bytes = self._transport(req, self.timeout)
            parsed = json.loads(raw_bytes.decode("utf-8"))
            text = parsed["choices"][0]["message"]["content"]
            bullets = _parse_llm_bullets(text, max_bullets=max_bullets)
            if bullets:
                return bullets
        except (OSError, urllib.error.URLError, KeyError, IndexError, ValueError, TypeError):
            if not self.fallback_on_error:
                raise
        return self._fallback.summarize_turns(entries, previous_bullets, max_bullets=max_bullets)


class AnthropicSummarizer:
    """Stdlib ``urllib.request`` summarizer targeting the Anthropic Messages API.

    Reads ``ANTHROPIC_API_KEY`` and ``ANTHROPIC_MODEL`` from the environment
    when not passed explicitly.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 20.0,
        fallback_on_error: bool = True,
        transport: HttpTransport | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for AnthropicSummarizer")
        self.model = (model if model is not None else os.environ.get("ANTHROPIC_MODEL", "")).strip()
        if not self.model:
            raise ValueError("ANTHROPIC_MODEL must be provided via argument or environment variable")
        raw_base = (base_url if base_url is not None else os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")).strip()
        self.endpoint = f"{raw_base.rstrip('/')}/v1/messages"
        self.timeout = timeout
        self.fallback_on_error = fallback_on_error
        self._transport = transport or _default_transport
        self._fallback = DeterministicExtractiveSummarizer()

    def summarize_turns(
        self,
        entries: Sequence[TurnDigestInput],
        previous_bullets: Sequence[str] = (),
        *,
        max_bullets: int = 10,
    ) -> list[str]:
        prompt = _render_summarization_prompt(entries, previous_bullets, max_bullets)
        payload = {
            "model": self.model,
            "max_tokens": 512,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            raw_bytes = self._transport(req, self.timeout)
            parsed = json.loads(raw_bytes.decode("utf-8"))
            blocks = parsed.get("content", [])
            text_parts = [blk.get("text", "") for blk in blocks if isinstance(blk, dict)]
            bullets = _parse_llm_bullets("\n".join(text_parts), max_bullets=max_bullets)
            if bullets:
                return bullets
        except (OSError, urllib.error.URLError, KeyError, IndexError, ValueError, TypeError):
            if not self.fallback_on_error:
                raise
        return self._fallback.summarize_turns(entries, previous_bullets, max_bullets=max_bullets)


def build_default_summarizer() -> Summarizer:
    """Select an HTTP LLM summarizer from environment credentials or deterministic fallback."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return OpenAISummarizer()
    if os.environ.get("ANTHROPIC_API_KEY", "").strip() and os.environ.get("ANTHROPIC_MODEL", "").strip():
        return AnthropicSummarizer()
    return DeterministicExtractiveSummarizer()
