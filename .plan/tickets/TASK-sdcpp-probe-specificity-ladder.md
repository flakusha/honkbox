# TASK: Probe-first sd.cpp backend specificity ladder

Status: proposed
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: sd-cpp job backend/device selection resolves the most specific probed row first (explicit pipeline+device, then device, then vendor, then backend default), falls back only through `statuses()`-OK rows, and records the chosen row plus skipped rows; an unprobed row is never selected and no new HTTP route appears.
Verification: `cargo test --locked -p honkbox-external-tools --lib`, `cargo test --locked -p honkbox-residency --lib`, `cargo test --locked -p honkbox-server --test capabilities`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.2; `crates/external-tools/src/lib.rs:469` (`statuses`); `crates/residency/src/lib.rs:745-752` (`enqueue`); `crates/registry/src/lib.rs`; `crates/server/src/routes/capabilities.rs:38-76`; `TASK-device-selection-rank-review.md` (Ash device ranking, distinct), `TASK-multi-gpu-device-axis.md` (ledger device axis, distinct)
Resources: per-test fake status rows and local ledger instances; no physical GPU, external process, network or shared ledger

## Scope

Adopt only the probe-first specificity ordering for sd-cpp selection. `[UNKNOWN]` the actual order used by `enqueue`/registry resolve has not been re-read here; tests must pin it before any selection change.

- Ordered resolution: explicit `(backend, device)` → device → vendor → backend default, each step admitted only when the corresponding external-tools status row is OK.
- A failed/missing probe skips that row with a named reason and continues down the ladder; exhausted ladders reject with the existing admission error, never a silent default.
- The chosen row and skipped rows are additive diagnostics only; no capability flag is advertised for a row that has not probed OK.

Deferred, not MVP scope: the research note classifies this as a future vendor-level lead; only the ordering pattern is adopted, never Amuse code or binaries.

## Non-goals

No new dependency, HTTP route, model family, ComfyUI process ownership or change to the Ash-only `DeviceType` ranking in `TASK-device-selection-rank-review.md`.

git issue: 0d6b474
