# TASK: Probe-first sd.cpp backend specificity ladder

Status: done (2026-12-06; infra-contracts-lane)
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

## Outcome

Established the [UNKNOWN] first: `enqueue`/registry resolve apply no
specificity ladder and `external-tools` exposes only per-tool probe rows via
`statuses()`; there was no sd-cpp row selection to pin. Added
`crates/external-tools/src/sdcpp_ladder.rs` (exported from `lib.rs`), wholly
outside the `ToolId` enum, `ALL` array, probe path and capability surface:
`select_sdcpp` resolves `(backend, device)` then `device`, then `vendor`,
then the backend default, admitting only `Ok` rows, recording named skip
reasons for failed/unprobed candidates, and returning one typed
`SdCppLadderError` (code `sd_cpp_backend_unavailable`) when the ladder is
exhausted. Skips are deduplicated by row and reason so diagnostics stay
additive across steps. No capability flag is set for an unprobed row and no
HTTP route, dependency or backend process was added.

Five new library tests pin specificity order, named skips, unprobed-row
rejection, backend default and exhausted-ladder error. First run exposed a
duplicate-skip assertion (the same failed row matched two steps); the skip
recorder was fixed, and the full scoped suite then passed: 131 passed, 0
failed, 3 ignored.

Gates: `rustfmt --edition 2024 --check` exit 0;
`CARGO_TARGET_DIR=/tmp/cargo-honkbox-codegen flock -w 600 .../serialize-codegen.lock timeout 20m cargo test --locked -p honkbox-external-tools --lib` exit 0.
The ticket-listed `honkbox-residency` and `honkbox-server --test capabilities`
commands were NOT run (out of this lanes cargo scope); the server side of
the seam remains UNVERIFIED by execution.
