# FEAT: Ash LLM end-to-end decode (Qwen3.5 prefill + greedy decode on device)

Status: proposed
Priority: P0
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: `AshLlmPipeline` runs real Qwen3.5 prefill + token decode from loaded GGUF weights — `complete`/`complete_stream` finish a small chat request on-device without the placeholder error, `logits_topk` implemented, `abort` wired to the state runtime cancellation (currently a no-op); `backend_id()` stays `ash-llm`. Research action A2 — the actual Ash work of the epic.
Verification: `cargo test -p honkbox-ash-backend --features ash-llm`; opt-in ignored 9B fixture per `FEAT-ash-qwen35-dense.md` (`--include-ignored`, `HONKBOX_ASH_QWEN35_MODEL`)
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §1.1, §3 A2, §4 row 2; `crates/ash-backend/src/llm.rs:46` (placeholder `AshLlmPipeline`, every verb returns a named error); `crates/ash-backend/src/llm/qwen35.rs` + `qwen35/{attention,decode}`, `state/`, `sampling/` (real kernels); `crates/ash-backend/src/` stub dirs `gguf_reader_stub/`, `q4k_stub/`, `q4k_xl_stub/` (weight loading stub-only, only Q8_0 dequant real); `FEAT-ash-qwen35-dense.md:85` (unchecked 9B gate box); `TASK-ash-gguf-reader.md`, `TASK-ash-gguf-dequant.md`, `TASK-ash-gguf-q8_0-dequant.md`, `TASK-ash-llm-evidence-integration.md`
Resources: GPU opt-in only via `--include-ignored`; local fixture via `HONKBOX_ASH_QWEN35_MODEL` (digest/license-verified manifest, exclusive device lease); lavapipe only for synthetic tests; no CI downloads

## Change

- Wire `llm::qwen35::prefill` + `Qwen35DenseState` token decode + `project_logits` behind `AshLlmPipeline`: implement `complete`/`complete_stream` (greedy or the landed deterministic sampling contract), `logits_topk`, and cancellation/abort.
- Unblock GGUF weight loading: Qwen3.5-9B fixtures are Q4_K_M while only Q8_0 dequant exists — needs `TASK-ash-gguf-reader` + Q4_K dequant, or restrict fixtures to Q8_0/F32 artifacts.
- Extends (does not duplicate) `FEAT-ash-qwen35-dense.md` and `TASK-ash-llm-evidence-integration.md`.

## Acceptance criteria

- [ ] `AshLlmPipeline::complete` finishes a small chat request on-device without the placeholder error.
- [ ] `complete_stream` emits tokens incrementally; cancel mid-stream stops work via the state runtime (abort no longer a no-op).
- [ ] `logits_topk` produces a dump matching the deterministic contract.
- [ ] `backend_id()` remains `ash-llm`; `/v1/chat` flows unchanged at the `Arc<dyn LlmPipeline>` seam (`crates/server/src/backends.rs:99`).
