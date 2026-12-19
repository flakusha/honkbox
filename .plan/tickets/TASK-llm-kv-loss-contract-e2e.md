# TASK: E2E contract validation for KV loss reporting

Status: done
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

## Outcome

Implemented as a stub-backed contract module in the worker crate: `crates/llm-worker/src/kv_loss_contract.rs` (wired at `crates/llm-worker/src/lib.rs:1081-1083`).

- [x] `DropOldest` responses name the permanently dropped tokens - `crates/llm-worker/src/kv_loss_contract.rs:35-51` (`drop_oldest_report_names_the_permanently_dropped_tokens`): the report counts match the plan and the warning text names `permanently dropped 88 oldest prompt token(s)`, `not restored` and the spilled bytes.
- [x] The old `spill_ram` label is rejected - asserted by the pre-existing `spill_policy_round_trips_lossy_config_label` (`crates/llm-worker/src/kv_spill.rs:301-314`), which pins `parse("spill_ram") == None`, `parse("drop_oldest")` and the refuse round-trip. A dedicated contract test was removed as pure duplication.
- [x] The default `Refuse` still fails by name unchanged - `crates/llm-worker/src/kv_loss_contract.rs:25-29` (`default_refuse_fails_by_name_unchanged`): exact message `prompt (600 tokens) fills n_ctx (512)`.
- [x] The diagnostic snapshot is diagnostic only (never a restored prefix) - `crates/llm-worker/src/kv_loss_contract.rs:56-69` (`diagnostic_snapshot_is_never_a_restored_prefix`): the file exists during the run and is deleted with it.
- [x] The contract is in ONE place and flips when restore lands - the plan-to-report mapping moved into `SpillPlan::stats()` (`crates/llm-worker/src/kv_spill.rs:109-123`), used by the backend (`crates/llm-worker/src/backend.rs:1349`), so the assertion and the production report cannot drift apart.
- [ ] HTTP-level check - NOT implemented: surfacing the loss on the wire needs a `crates/api-types` DTO change, which is out of scope for this ticket (the worker response keeps the loss on the response-path warning only).

Deferred 2026-12-19: the box is explicitly out of scope (needs an api-types DTO change).

Gates verified 2026-12-13: `cargo test --locked -p honkbox-llm-worker --lib` 76 passed / 0 failed;
`cargo clippy --locked -p honkbox-llm-worker --lib -- -D warnings` exit 0;
`cargo fmt --all -- --check` exit 0. The HTTP-level check stays open by scope (it needs an
`api-types` DTO change); the contract itself is pinned in the worker crate.
