# TASK: E2E contract validation for KV loss reporting

Status: proposed
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: future contract coverage asserts that `DropOldest` responses name the permanently dropped tokens, the old `spill_ram` label is rejected, the default `Refuse` still fails by name unchanged, and any later restore-capable implementation flips the contract instead of retaining silent truncation.
Verification: future stub-backed `cargo test --locked -p honkbox-llm-worker --lib` plus an optional HTTP-level check; no GPU or model download.
Links: `.tmp/intercom/REVIEW-llamacpp-vulkan-perf-2026-12-03.md` (BLOCKER-SPILL-RESTORE resolution), `TASK-llm-kv-spill-policy.md`, `FEAT-llm-paged-kv-restore.md`, `crates/llm-worker/src/kv_spill.rs`, `crates/llm-worker/src/backend.rs`
Resources: stub backend and temp dir; no GPU, checkpoint or model

## Scope note

Another agent runs the current e2e validation on `feat/llamacpp-vulkan-perf`; this ticket is for future adoption after landing, not a current test request.

Contract owner: `TASK-llm-kv-spill-policy.md` documents the landed lossy mode; this ticket validates its observable contract.

## Contract to pin

- `crates/llm-worker/src/kv_spill.rs:24-33,37-51,63-89` renamed `SpillRam`/`spill_ram` to `DropOldest`/`drop_oldest`; `spill_policy_round_trips_lossy_config_label` rejects the old label, and `loss_warning_names_permanent_token_loss` names permanent loss.
- `crates/llm-worker/src/backend.rs:1258-1264` emits the response-path warning; `drop_oldest_drops_the_oldest_prefix_permanently` and `tests::kv_spill_seam_refuse_default_drop_oldest_opt_in` pin the lossy opt-in and unchanged default `Refuse`.
- `crates/llm-worker/src/kv_spill.rs:160-162` stores a diagnostic snapshot only; no test may treat it as a restored prefix.
- When `FEAT-llm-paged-kv-restore.md` lands, flip this contract (warn only on genuinely lost tokens, fail when restore is unavailable) rather than keeping silent truncation under the old name.
