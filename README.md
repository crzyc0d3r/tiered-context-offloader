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
   - Scans older file-mutation tool calls (`write_file`, `edit_file`, `patch_file`, etc.) outside the $`N`$ most recent protected atomic turns and replaces bulky inline code/text arguments with deterministic `[EVICTED_WRITE_ARG path="..." field="..." bytes=... lines=... sha256=...]` pointers.
   - Because written file contents already live on the workspace filesystem, evicting stale inline write arguments recovers substantial budget **before** conversational summarization is ever needed.

3. **Stage 3 — Boundary-Safe Structured Summarization (Loss-Minimized Compaction)**
   - Triggered **only** when context tokens still exceed budget after both Stage 1 and Stage 2 have run.
   - Partitions messages into indivisible `AtomicTurnUnit` blocks (`assistant(tool_calls)` bound together with all matching `tool` results) so `tool_call` / `tool_result` pairs are **never** orphaned across the compaction boundary.
   - Condenses older non-protected units into a `[STRUCTURED_STATE_CHECKPOINT]` message that deterministically preserves:
     - **Original User Objective** (carried forward verbatim with zero drift across consecutive compaction cycles)
     - **Active Plan Checklist** (retaining completed `[x]` and pending `[ ]` milestones)
     - **All Offloaded Artifact Handles & Workspace File Pointers** (enabling full needle recovery even after 3+ consecutive Stage-3 compactions)
     - **Condensed Progress History** (via an information-density extractive summarizer by default, or optional stdlib `urllib.request` OpenAI / Anthropic HTTP adapters).

![Tool offloading, historical argument eviction and boundary-safe summaries reduce context pressure in order.](docs/architecture.svg)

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
| `use_cases/__init__.py` | Practical use-case registry and unified `run_all_use_cases()` runner. |
| `use_cases/__main__.py` | CLI entry point enabling `python -m use_cases` and `python -m use_cases --json`. |
| `use_cases/_common.py` | Shared strict input validators, rendered-checkpoint and progress-grounding parsers, fair boundary-safe FIFO sliding-window truncation baseline, and ratio helpers. |
| `use_cases/incident_log_triage.py` | Production incident forensics use case exercising Stage-1 offload, SHA-256 crash-loop deduplication, handle-scoped regex/line-range recovery, and severity ranking. |
| `use_cases/multi_file_migration.py` | Multi-file refactoring session exercising Stage-2 write/edit/patch argument eviction with SHA-256 pointer verification, protected recent-turn retention, and priority-ordered migration. |
| `use_cases/compliance_audit_session.py` | Long-horizon compliance audit driving 3+ consecutive Stage-3 compaction cycles over parallel multi-tool turns while preserving audit mandates, open/cleared checklists, and exhibit handles. |
| `benchmarks/__init__.py` | Benchmark package lazily exporting `run_benchmarks()` and `measure_peak_memory_kb()`. |
| `benchmarks/bench_use_cases.py` | Offline timing, caller-safe `tracemalloc` memory profiling, and independent-oracle quality comparison against sliding-window truncation. |
| `tests/__init__.py` | Test package marker enabling `unittest` discovery and module imports under `tests/`. |
| `tests/test_offloader.py` | Unit tests covering Stage 1/2/3 ordering invariants, tool-pair boundary integrity, 15%/20% budget needle recovery, 3-cycle goal-drift guards, and LLM HTTP adapters. |
| `tests/test_use_cases.py` | Unit tests covering all practical use cases, negative oracle checks, counter-lexicographic ranking, boundary validation, caller-safe `tracemalloc` watermarks, and `PYTHONHASHSEED` determinism. |
| `docs/architecture.svg` | Architecture diagram illustrating the three-stage progressive compression and filesystem offloading pipeline. |
| `requirements.txt` | Dependency manifest documenting zero third-party runtime dependencies (Python 3.10+ standard library only). |

---

## Practical Use Cases

Three standalone offline scenarios under `use_cases/` demonstrate `tiered_context_offloader` on realistic agent workflows and score both tiered compression and a boundary-safe FIFO sliding-window baseline with independent ground-truth oracles:

1. **Production Incident Forensics & Multi-Service Log Triage (`incident_log_triage`)**
   - Offloads bulky multi-service crash-loop container logs in Stage 1, deduplicates repeated flapping-pod dumps via SHA-256 content addressing (6 fetches -> 4 unique artifacts, 2 deduplicated payloads), recovers all buried root-cause correlation IDs strictly via surviving `artifact://` handles (`grep_artifacts` + `read_artifact`), and ranks triage findings by descending incident severity and error rate.
2. **Multi-File Codebase Refactoring & Migration Session (`multi_file_migration`)**
   - Offloads a baseline integration test failure log in Stage 1, executes priority-ordered `write_file` / `edit_file` / `patch_file` migrations, triggers Stage-2 historical write-argument eviction to absorb budget pressure at Turn 5 well ahead of the first Stage-3 compaction at Turn 14 while keeping recent protected edits verbatim, verifies all 4 evicted SHA-256 pointers against the original source payloads, and preserves workspace file pointers, checklist progress, condensed progress history, and the regression handle across compaction.
3. **Long-Horizon Compliance & Contract Audit Under Multi-Cycle Compaction (`compliance_audit_session`)**
   - Drives 11 consecutive Stage-3 compaction cycles across a 14-turn multi-wave vendor DPA audit under a tight 1,180-token budget (`protected_recent_turns=1`), combining contract exhibits, parallel two-tool control checks, and finding memo writes (`write_file`), confirming zero orphaned `tool_call`/`tool_result` pairs, 100% exhibit handle (with `exhibits/<exhibit_id>.txt` source hints) and buried clause recovery, verbatim preservation of the regulatory audit mandate, grounded condensed progress history, and exact separation of cleared controls (`[x]`) from open legal exceptions (`[ ]`).

Run all practical use cases (text summary or deterministic JSON):

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --seed 42 --json
```

---

## Benchmarks

Run the offline benchmark harness comparing `tiered_context_offloader` against boundary-safe FIFO `sliding_window_truncation` at identical token budgets:

```bash
python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
```

Measured offline on a single local machine (`--runs 20 --seed 42`, deterministic extractive summarizer, isolated per-run `ArtifactStore` directories):

| Use Case | Tiered Mean (ms) | Tiered P95 (ms) | Tiered Peak (KiB) | Baseline Mean (ms) | Raw -> Active Tokens | Tiered vs. Baseline Oracle Retention |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `incident_log_triage` | 23.91 | 24.71 | 101.98 | 6.15 | 11,458 -> 814 (-92.9%) | Recovery **100% vs. 0%**; objective **retained vs. lost**; 2 SHA-256 dedups |
| `multi_file_migration` | 18.61 | 18.89 | 73.73 | 8.46 | 6,034 -> 950 (-84.3%) | File pointers **100% vs. 50%**; checklist **100% vs. 40%**; regression **recovered vs. lost** |
| `compliance_audit_session` | 27.43 | 27.96 | 112.66 | 5.73 | 12,452 -> 739 (-94.1%) | Clause recovery **100% vs. 0%**; checklist **100% vs. 0%** across **11 Stage-3 cycles** |

*Methodology & Notes:*
- **Baseline scope:** `run_sliding_window_baseline` pins leading `role="system"` messages and evicts the oldest non-system atomic turn units FIFO when budget overflows (which drops Turn 1's user objective once earlier turns roll out). Even against a variant that additionally pins Turn 1's user objective, tiered offloading still retains its full advantage on buried needle/clause recovery (**100% vs. 0%**), workspace file pointers (**100% vs. 50%**), and multi-step checklists (**100% vs. 0–40%**).
- **Timing boundary:** Wall-clock latency reflects a single-machine local environment and varies by CPU and filesystem speed. `TemporaryDirectory` creation and recursive cleanup are factored outside the `perf_counter()` loop while every timed iteration runs against a fresh, empty pre-created subdirectory so all `ArtifactStore` disk writes, SHA-256 deduplication, compression passes, and handle-scoped `grep_artifacts` / `read_artifact` retrievals are measured end-to-end (~10–21 ms overhead over in-memory truncation per multi-turn session).
- **Memory profiling mode:** `peak_memory_kb` uses `traced_peak` (full `tracemalloc` peak including transient allocations) when invoked cleanly with `tracemalloc` inactive, and switches automatically to caller-safe `retained_delta_fallback` (a conservative post-return snapshot delta that never calls `reset_peak()` or `stop()`) if the caller already has `tracemalloc` active; the active mode is reported in `memory_measurement_mode`. All `quality_metrics` are deterministic and invariant across `PYTHONHASHSEED`.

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
