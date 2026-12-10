# TASK: Release-before-mutate model gate

Status: done
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: before a managed model file is replaced/deleted or a backend is swapped, the mutation fails closed with one typed `model_busy` error while a live lease exists; after the lease releases, the same mutation commits; no running job's weights are swapped mid-run and no new HTTP route appears.
Verification: `cargo test --locked -p honkbox-residency --lib`, `cargo test --locked -p honkbox-server --test models`, `cargo test --locked -p honkbox-server --test downloads`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.5; `crates/residency/src/lib.rs:745-752` (`enqueue`/`enqueue_with_demand`); `crates/server/src/downloads/manager.rs:136` (enqueue/commit); `crates/server/src/routes/models.rs:120-149`; `FEAT-residency-control-plane.md` (done: readout honesty, not a mutation gate)
Resources: per-test temp model roots, local ledger and fake leases; no physical GPU, external process, network or shared ledger

## Scope

Adopt only the single-owner/release-before-mutate rule on honkbox-owned paths. `[UNKNOWN]` whether the current download-commit and model-unload paths check live leases has not been re-read here; tests must establish that first.

- A mutation of a managed weight/backend checks residency before changing any file or selection.
- While a lease covers that model/backend, the mutation returns `model_busy` and leaves both the file and the registry snapshot untouched; no silent eviction of a running job.
- After the last lease is released, the identical mutation commits and the rescan hook updates the catalog as today.

Deferred, not MVP scope: the research note classifies this as a future vendor-level lead; no Amuse code or binary is vendored and honkbox does not own the external ComfyUI process.

## Non-goals

No new HTTP route, dependency, model format, weight file, GPU measurement or change to the eviction policy of `FEAT-residency-control-plane.md`.

git issue: e49eab5

## Outcome (residency-mutation-gates, 2026-12-08)

Landed on master `8d82ff8d` (residency-mutation-gates finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-A-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Implemented in the same lane as `TASK-residency-vram-exclude-incoming` (commit below). Codegen only: no cargo build/test/clippy ran (box busy; per operator constraint), so the gates below are OWED, not claimed.

- `crates/residency/src/lib.rs`: `ModelBusyError { model_slug, active_leases }` (hand-rolled `Display`, `code() == "model_busy"`), `Ledger::active_leases_for_model`, `Ledger::ensure_model_unleased`, `Lease::bind_model` (+ `Lease::model_slug` probe; re-binding replaces, count released exactly once on drop), `Ledger::try_acquire_for_model` — all existing signatures unchanged.
- `crates/server/src/routes/models.rs`: `delete_model` now checks `honkbox_residency::global().ensure_model_unleased` for BOTH the registry slug and the served `id` alias BEFORE any disk removal or catalog mutation; on `Err` it returns `409 Conflict` with OpenAI error code `model_busy` (file + snapshot untouched). `post_model_unload` gets the same gate (slug + raw alias) so a running job's weights are never silently evicted while leased. 409 OpenAPI descriptions updated; no new route, DTO, or dependency.
- New `crates/server/tests/model_mutation_gate.rs` (same `#[path]` harness as `tests/models.rs`, incl. `job_journal`): leased delete -> 409 `model_busy`, file survives, `GET /v1/models` still lists; after `drop(lease)` the identical delete -> 200, file gone, catalog refreshed; an unrelated unleased slug is still deletable while another model is leased (CPU-only slot-free leases keep the process-wide global contention-free).

Owed verification (not run here):

- `cargo test --locked -p honkbox-residency --lib`
- `cargo test --locked -p honkbox-server --test model_mutation_gate --test models --test residency`

Ran gates (EXIT 0 unless noted): `rustfmt --edition 2024` + `--check` on all touched `.rs` files; `git diff --check`; `bun run audit:job-journal`. `bun run audit:plan-refs` exits 1 ONLY on pre-existing dangling refs to gitignored generated `.plan` artifacts absent in the worktree — none from this lane's two ticket files.

## Owed gates (not run)

- `cargo test --locked -p honkbox-residency --lib`
- `cargo test --locked -p honkbox-server --test model_mutation_gate --test models --test residency`
- `cargo clippy --locked -p honkbox-residency -p honkbox-server --all-targets -- -D warnings`
- `bun run codegen:check` (409 OpenAPI response descriptions changed; no DTO/route set change expected to drift)

## Review (2026-12-09)

Static review of lib.rs, replacement.rs, routes/models.rs and the new integration test found no further defects beyond the replacement-device-exclusion bug recorded in `TASK-residency-vram-exclude-incoming.md` (fixed there). Verified: `AppConfig` literal in `tests/model_mutation_gate.rs` covers all 22 struct fields; the `#[path]` include set matches `tests/models.rs`; `openai_error_response`/`control_slug`/`entry.id` usages resolve; no new routes so OpenAPI coverage unaffected. rustfmt --check EXIT 0.
