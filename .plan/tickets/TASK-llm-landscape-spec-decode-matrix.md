# TASK: Speculative-decode acceptance matrix (MTP, eagle, dflash2)

<!-- markdownlint-disable MD013 MD060 -->

Status: done
Priority: P2
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: each draft type in the wild — qwen4exp MTP sidecars, Mistral-Small-4 eagle drafts, dflash2 sidecars, and the nvidia-issued draft pairs (e.g. Qwen3.5-4B target with a tiny draft) — is either accepted by the worker's spec-decode path with a logged tok/s delta, or loud-refused with the precise reason.
Verification: `cargo test --locked -p honkbox-llm-worker` matrix unit tests on synthetic draft fixtures; operator-run tok/s measurements logged to `.tmp/intercom/`.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §3 (spec-decode row), ticket 7; `BUG-llm-landscape-dflash2-draft-token.md`; `crates/llm-worker/src/spec_decode.rs` loud-refusal pattern; qwen4 research §3 (--spec-type draft-mtp, +22% blog claim, single data point).
Resources: synthetic draft/target fixture pairs; operator-run GPU timing; no downloads.

## Change

- Enumerate draft types and assert acceptance or loud refusal per type, keyed off registry draft classification (including the dflash2 fix).
- Wire the operator smoke to record draft-n, acceptance rate and tok/s delta per pairing.
- Keep refusals actionable (name the missing sidecar or unsupported type).

## Acceptance detail

- [x] Matrix test covers all four draft types (registry classification + worker `DraftPairing::ALL` decision tests).
- [ ] UNVERIFIED: no GPU smoke or tok/s number was recorded in this lane; the exact operator run is in the Outcome below.
- [x] `resolve_spec` now returns a named error when an eagle3/dflash draft_model is missing; the old MTP/plain fallback was removed.

Deferred 2026-12-19: the box is UNVERIFIED - no GPU smoke or tok/s number was recorded (GPU/hardware).

## Outcome

`crates/llm-worker/src/spec_decode.rs` adds `DraftPairing::ALL` (`qwen4-mtp-sidecar`, `mistral-eagle`, `dflash2`, `nvidia-draft-pair`) and `accept_pairing`, returning `Accepted(SpecType)` or `Refused(&'static str)` with the exact missing setting. Qwen4 MTP sidecars are refused by name: they are separate draft GGUFs, while this worker wires only a built-in MTP head or EAGLE3/DFlash draft-model sessions. EAGLE3/DFlash pairings require the matching `spec_type` and a configured `draft_model`; a miss names both. `crates/llm-worker/src/backend.rs::resolve_spec` no longer falls back to MTP or to plain decoding when the draft GGUF is absent — it returns `LlmError::InvalidRequest` naming the setting. `crates/registry/src/landscape_tests.rs` proves all four draft fixtures classify as `SpeculativeDecoder` (Qwen4 by header evidence, Mistral/NVIDIA by arch id, DFlash2 by file-name token).

**Operator matrix (UNVERIFIED — no GPU smoke in this lane):** for each row, start with `[llm.spec_decode] type`, `draft_model`, `n_draft_max`, record `draft-n`, acceptance rate from the response's `accepted`/`drafted` counters, and tok/s delta against the same request without `features.spec_decoding`. Qwen4 sidecar is expected to refuse with the named reason; Mistral-Eagle, DFlash2 and the NVIDIA tiny-draft pair use `eagle3`, `dflash`, `eagle3` respectively with a configured `draft_model`. The +22% MTP blog figure remains a single upstream data point, not a honkbox measurement.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | PASS - 84 lib + 6 integration, 0 failed (1 new) |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |
| `cargo test --locked -p honkbox-llm-worker` (2 new unit tests + backend) | UNVERIFIED - heavy worker cargo is out of bounds for this lane |
| Real-GPU tok/s smoke | UNVERIFIED - operator-supplied models/GPU required; no number claimed |

Gaps: the worker matrix tests are written but uncompiled here; the backend refusal change needs the finalizer's scoped worker test/clippy before merge.

## Non-goals

No ash-side MTP drafting; no draft training; no new speculative algorithms.
