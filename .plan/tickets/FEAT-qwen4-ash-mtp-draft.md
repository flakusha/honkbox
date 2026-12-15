# FEAT: MTP draft decode for ash qwen4

Status: done
Priority: P2
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: the single hybrid MTP draft layer (`mtp.rope_theta` 10M) drafts up to the accepted length behind the existing spec-decode policy seam, with acceptance-rate evidence from the synthetic harness; refused loudly (not silently skipped) when the draft sidecar is absent.
Verification:
- `cargo check --locked -p honkbox-ash-backend --features ash-llm --all-targets` EXIT 0.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` EXIT 0: 40 qwen4 lib tests passed / 0 failed (5 MTP + 1 MTP loader test among them), 6 integration tests passed / 0 failed / 1 ignored.
- `cargo fmt --all -- --check` EXIT 0.
- `cargo clippy --locked -p honkbox-ash-backend --features ash-llm --all-targets -- -D warnings` EXIT 0.
- `bun run plan:index`, `plan:index:check`, `plan:index:validate` EXIT 0.
- NOT run: `bun run test:server` (the server-side spec-decode policy seam is not wired in this ticket yet).
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (MTP: 1 hybrid draft layer), §3 (`--spec-type draft-mtp --spec-draft-n-max 3`, +22% tok/s blog claim — single data point), §5 (existing `[llm] spec_decode` plumbing is llama.cpp-side; for ash, MTP drafting is the only spec hook; out of first-pass scope) + §6 item 10
Resources: synthetic fixtures only; depends on QSA + MoE kernels landing first; the +22% claim is upstream-reported, never cited as honkbox-measured

## Change

- Draft head over the qwen4 ash skeleton (hybrid MTP layer), reusing the
  hyper-connection stream state; draft/verify loop behind the existing
  spec-decode policy surface with a named unsupported error when unconfigured.
- Acceptance-rate + tok/s evidence collected from the synthetic harness only;
  any real-model number goes through `TASK-qwen4-vulkan-perf-baseline.md` /
  bench-harness methodology.

## Acceptance criteria

- [x] Synthetic draft/verify fixture passes; drafts causally consistent.
  (`qwen4_mtp_drafts_are_verified_against_the_greedy_target`: accepted drafts are
  exactly the longest agreeing prefix with the plain greedy target continuation
  over two steps; `qwen4_mtp_requests_are_isolated`: interleaved requests cannot
  see each other's draft caches. Both run on synthetic GGUF fixtures, CPU only.)
- [x] Missing draft sidecar → named refusal, not silent full-model decode.
  (`qwen4_mtp_policy_refuses_without_the_draft_sidecar`: `MtpAdmission::Refused`
  names the missing nextn block, `MtpState::new` errors, and a zero draft depth is
  refused by both the policy and `draft_and_verify`;
  `qwen4_loader_maps_the_mtp_draft_block` proves the refusal on a sidecar-less GGUF.)
- [x] Acceptance-rate evidence recorded from the synthetic harness.
  (`qwen4_mtp_acceptance_rate_is_recorded`: golden 3/3 accepted and 0/3 accepted
  steps on the synthetic weights, `acceptance()` 1.0 and 0.0; determinism is
  enforced by the golden values, not a timing measurement.)
- [x] No honkbox-measured perf claim without the bench harness.
  (No tok/s claim is made anywhere; only acceptance counters are reported.)

## Landed

- `crates/ash-backend/src/llm/qwen4/mtp.rs` (+ `mtp/tests.rs`): `MtpWeights`
  (`enorm`, `hnorm`, `eh_proj`, `hc_head`, one QSA block, own rope theta),
  `MtpState` (draft block over shared token input plus target hidden),
  `MtpPolicy`/`MtpAdmission` (named refusal when the sidecar is absent or the
  depth is zero), and `draft_and_verify` (drafts `n_draft_max` tokens, verifies
  against the greedy target, commits the accepted prefix atomically, returns
  `DraftVerify { drafted, accepted, hidden }` with acceptance counters).
- `crates/ash-backend/src/llm/qwen4/loader.rs`: `mtp_layer` maps the optional
  `blk.<layers>.nextn.*` tensors (`enorm`, `hnorm`, `eh_proj`, `hc_head`, one QSA
  block); `mtp.rope_theta` defaults to 10M (`DEFAULT_MTP_ROPE_THETA`).
- `crates/ash-backend/src/llm/qwen4/tests.rs`: synthetic fixture extended with
  the nextn block; `qwen4_loader_maps_the_mtp_draft_block` covers mapping,
  theta and the sidecar-less refusal.
- Reference: vendored llama.cpp 1c2adc75f (`vendor/llama-cpp-sys-4-0.12.0`,
  `src/models/qwen4exp.cpp`): `LLM_TENSOR_NEXTN_*` tensor names and the
  `hc_dual_residual` head convention.

## Deferred

- Device/real-weight proof: no GPU testing in this lane (no Vulkan device tests,
  no real-model inference, no downloads). Real-weight MTP checks stay
  `#[ignore]`d with a named reason.
- Server-side spec-decode policy seam wiring and `bun run test:server` coverage.

## Verified (2026-12-15, lane qwen4-qsa-fin-15)

- `cargo fmt --all -- --check` → EXIT 0.
- `cargo check --locked -p honkbox-ash-backend --features ash-llm` → EXIT 0.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` → EXIT 0:
  46 lib tests passed / 0 failed (5 MTP + 1 MTP loader test among them);
  `ash_qwen4_pipeline` 6 passed / 0 failed / 1 ignored.
- Rebased onto master `4ad36e9d` (5 behind, clean rebase); gates rerun on the rebased tip.
- Still deferred: server-side spec-decode policy seam wiring and `bun run test:server`
  coverage (recorded in Deferred above).
