# Three-Stage Progressive Context Compression and Filesystem Offloader

Progressive context-management harness combining large tool-output offloading, historical write-arg eviction, boundary-safe summary compaction, and needle-recovery evaluations using the Python standard library only.

## Problem Statement

Long-running tool-using agents rapidly saturate model context windows with multi-kilobyte diagnostic dumps, full-file edit payloads, and repetitive verification outputs, triggering **context rot** well before reaching hard token limits. Naive sliding-window truncation destroys early factual constraints, splits paired `tool_call` / `tool_result` turns, and derails multi-step engineering objectives mid-task.

Inspired by the tiered context architectures described in [Context Management for Deep Agents](https://www.langchain.com/blog/context-management-for-deepagents) and [Autonomous Context Compression](https://www.langchain.com/blog/autonomous-context-compression), `tiered-context-offloader` treats the workspace filesystem as external lossless memory and applies compression in strict order of increasing information loss.

---

## Three-Stage Architecture

1. **Stage 1 — Immediate Tool-Result Offload (Lossless, Reversible)**
   - Intercepts any `tool` result exceeding a configurable token or byte threshold (`stage1_tool_token_threshold` / `stage1_tool_byte_threshold`) regardless of overall budget utilization.
   - Persists the verbatim payload to a SHA-256 content-addressed `ArtifactStore` on disk and replaces the inline message body with a bounded head/tail preview plus a structured URI handle (`artifact://<16-hex-digest>`).
   - Agents recover exact lines on demand via `grep_artifacts(pattern, handle=...)` and `read_artifact(handle, start_line, end_line)`.

2. **Stage 2 — Historical Write-Argument Eviction (Structural Deduplication)**
   - Triggered only after active context tokens cross a configurable budget ratio (default `85%`).
   - Scans older file-mutation tool calls (`write_file`, `edit_file`, `patch_file`, etc.) outside the `N` most recent protected atomic turns and replaces bulky inline code/text arguments with deterministic `[EVICTED_WRITE_ARG path="..." field="..." bytes=... lines=... sha256=...]` pointers.
   - Because written file contents already live on the workspace filesystem, evicting stale inline write arguments recovers substantial budget **before** conversational summarization is ever needed.

3. **Stage 3 — Boundary-Safe Structured Summarization (Loss-Minimized Compaction)**
   - Triggered **only** when context tokens still exceed budget after both Stage 1 and Stage 2 have run.
   - Partitions messages into indivisible `AtomicTurnUnit` blocks (`assistant(tool_calls)` bound together with all matching `tool` results) so `tool_call` / `tool_result` pairs are **never** orphaned across the compaction boundary.
   - Condenses older non-protected units into a `[STRUCTURED_STATE_CHECKPOINT]` message that deterministically preserves:
     - **Original User Objective** (carried forward verbatim with zero drift across consecutive compaction cycles)
     - **Active Plan Checklist** (retaining completed `[x]` and pending `[ ]` milestones)
     - **All Offloaded Artifact Handles & Workspace File Pointers** (enabling full needle recovery even after 3+ consecutive Stage-3 compactions)
     - **Condensed Progress History** (via an information-density extractive summarizer by default, or optional stdlib `urllib.request` OpenAI / Anthropic HTTP adapters).

```mermaid
flowchart TD
    In["Incoming Agent Turn + Tool Outputs"] --> S1["Stage 1: Tool-Result Offload"]
    S1 -->|"Payload > Token/Byte Threshold"| Store[("Content-Addressed ArtifactStore\nblobs/<id>.txt + meta/<id>.json")]
    Store -->|"Compact Head/Tail Preview + artifact://id"| B1{"Context Tokens >\nStage 2 Budget (85%)?"}
    S1 -->|"Payload <= Threshold"| B1

    B1 -->|"No"| Out["Boundary-Verified Active Context"]
    B1 -->|"Yes"| S2["Stage 2: Historical Write-Arg Eviction\n(Protect Recent N Atomic Turns)"]
    S2 -->|"Replace Inline Payloads with\nPath + Byte + SHA-256 Pointers"| B2{"Context Tokens Still >\nStage 3 Budget (85%)?"}

    B2 -->|"No (Stage 2 Absorbed Pressure)"| Out
    B2 -->|"Yes"| S3["Stage 3: Boundary-Safe Summarization\n(Never Split tool_call / tool_result Pairs)"]
    S3 -->|"Preserve Objective + Checklist +\nAll artifact:// Handles"| Ckpt["Structured State Checkpoint + Protected Tail"]
    Ckpt --> Out

    Out -.->|"Agent Queries Surviving Handle:\ngrep_artifacts() + read_artifact()"| Store
```

---

## Code Map

| File | Responsibility |
| :--- | :--- |
| `tiered_context_offloader/__init__.py` | Public package surface exporting store, compressor, adapters, and evaluation APIs. |
| `tiered_context_offloader/offload_store.py` | SHA-256 content-addressed `ArtifactStore`, head/tail preview formatter, line-range `read_artifact()`, and regex `grep_artifacts()`. |
| `tiered_context_offloader/compressor.py` | Three-stage progressive compression pipeline, deterministic token estimator, atomic `tool_call`/`tool_result` partitioner, boundary validator, and multi-cycle `CheckpointState` manager. |
| `tiered_context_offloader/llm_adapter.py` | Information-density `DeterministicExtractiveSummarizer` (default) plus optional stdlib `urllib.request` `OpenAISummarizer` and `AnthropicSummarizer`. |
| `tiered_context_offloader/evals.py` | 30+ turn synthetic trajectory builder, aggressive 15–20% budget runner, handle-scoped needle-in-the-haystack recovery loop, and multi-cycle goal-drift auditor. |
| `tiered_context_offloader/cli.py` | Command-line interface formatting per-stage token savings, needle recovery accuracy, and goal/boundary retention verdicts (text or `--json`). |
| `tiered_context_offloader/__main__.py` | Module entry point enabling `python -m tiered_context_offloader`. |
| `tests/test_offloader.py` | Unit tests covering Stage 1/2/3 ordering invariants, tool-pair boundary integrity, 15%/20% budget needle recovery, 3-cycle goal-drift guards, and LLM HTTP adapters. |

---

## Run & Test Instructions

Requires **Python 3.10+** with **zero third-party packages** (standard library only).

### 1. Run the 42-Turn Compression & Needle-Recovery Simulation

```bash
python -m tiered_context_offloader
```

Customize turn count, aggressive budget ratio, protected turn window, or emit structured JSON:

```bash
python -m tiered_context_offloader --turns 42 --budget-ratio 0.16 --protected-turns 3
python -m tiered_context_offloader --turns 36 --budget-ratio 0.20 --json
```

### 2. Optional Live LLM Summarization (Stdlib HTTP)

When no API credentials are set, Stage 3 uses the deterministic extractive summarizer offline. To enable live HTTP summarization via `urllib.request`, export either OpenAI or Anthropic credentials:

```bash
# OpenAI-compatible Chat Completions endpoint
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"          # optional override

# Or Anthropic Messages endpoint (both variables required)
export ANTHROPIC_API_KEY="..."
export ANTHROPIC_MODEL="<your-model-id>"
```

### 3. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

---

## References

- LangChain Blog: [Context Management for Deep Agents](https://www.langchain.com/blog/context-management-for-deepagents)
- LangChain Blog: [Autonomous Context Compression](https://www.langchain.com/blog/autonomous-context-compression)
