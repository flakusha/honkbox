# BUG: Qwen4 MTP sidecar draft classification may miss qwen4exp-arch sidecars

Status: done
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: registry draft detection provably classifies the ggml-org Qwen4 MTP sidecar GGUFs as draft models — either because they carry an mtp-marked arch (then this ticket records the no-op with header evidence) or via an extended `is_draft_arch`/`is_draft_file_name` rule (then code + fixture test).
Verification: `cargo test --locked -p honkbox-registry` (fixture test); one manual header inspection of a real ggml-org MTP sidecar GGUF recorded in this ticket
Links: `.tmp/research/qwen4-support-2026-12-05.md` §5 (gap: Qwen4 MTP sidecars **reuse the `qwen4exp` arch id**; whether ggml-org's sidecars carry an mtp-marked arch or need a filename rule is UNVERIFIED) + §6 item 5; `crates/registry/src/lib.rs:294-315`
Resources: one operator-supplied sidecar GGUF header read (digest/source recorded, no download in CI); classification change is registry-local

## Change

- First verify: read `general.architecture` + filename of a real
  ggml-org MTP sidecar (BF16/Q8_0/Q4_0 variants).
- If the arch is mtp-marked → no-op; record the header evidence and close.
- If not (research suggests `qwen4exp` reuse) → extend the draft match in
  `crates/registry/src/lib.rs:294-315` (arch substring and/or filename token)
  so sidecars classify as drafts without false-positives on main models.

## Acceptance criteria

- [x] Sidecar header evidence (arch string, filename pattern) recorded in the Outcome below.
- [x] Fixture test proves the classification outcome (`qwen4_mtp_sidecar_reusing_the_target_arch_is_a_draft`).
- [x] No main-model GGUF is misclassified as draft by the new rule (two negative tests: full model with a built-in MTP head, chat model with `nextn_predict_layers = 0`).

## Outcome

**Header evidence (range read, 2026-12-05, recorded in worktree scratch `.tmp/qwen4-lane/headers/mtp-q4_0.txt`):** `https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e/mtp-Qwen4-35B-A3B-Q4_0.gguf`; first 32 MiB sha256 `a0c0760c5a3fc362fd4e32978fe5c795646c3386936416e649ac4e3a972a4936`; `general.architecture = qwen4exp` (the target's arch id, NOT mtp-marked), `qwen4exp.block_count = 41`, `qwen4exp.nextn_predict_layers = 1`, tensor infos begin at `blk.40.nextn.*` (no `blk.0.*`). The file-name pattern is `mtp-<target>-<quant>.gguf`. This closes the research uncertainty: the arch is reused, so a code rule was required.

`crates/registry/src/lib.rs` adds `is_draft_sidecar`: an LLM-root GGUF whose header reserves top blocks (`nextn_predict_layers > 0`) and whose lowest tensor block is above zero is a `SpeculativeDecoder`, even when its declared architecture is `qwen4exp`. A full model with a built-in MTP head keeps `blk.0.*`, and qwen35 chat headers carry `nextn_predict_layers = 0`, so neither is reclassified. No arch allowlist and no filename-only exception was added. `crates/registry/src/landscape_tests.rs` pins the sidecar outcome plus both negative cases.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | PASS - 76 lib + 6 integration, 0 failed |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |

Gaps: BF16/Q8_0/Q4_0 sidecar variants were not separately downloaded; the evidence is the published Q4_0 header plus the builder fixture shaped from it.
