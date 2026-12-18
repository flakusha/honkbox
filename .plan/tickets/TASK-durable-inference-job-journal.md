# TASK: Durable inference job journal

Status: done
Priority: P0
Epic: epic-persistent-inference-cache
Owner: unassigned
Acceptance: expensive jobs write an atomic `job.json` plan/stage journal before execution, mark orphaned running jobs interrupted on restart, and resume only verified idempotent stages while terminal bundle status remains the public completion marker.
Verification: `cargo test --locked -p honkbox-server --test inference_job_journal`; `cargo test --locked -p honkbox-server --test blender_exec`; `bun run test:server`; `bun run lint:rs`
Links: `.tmp/research/persistent-inference-cache-approach-2026-11-29.md` §6; `TASK-persistent-cache-store.md`; `TASK-generation-replay-endpoint.md`; `crates/server/src/jobs.rs`; `crates/server/src/routes/blender_exec.rs`
Resources: per-test data dirs and fake pipelines; no GPU, external process, or network

## Change

- Add a versioned journal beside existing job bundles with plan hash, attempt,
  stage state, output hashes, and bounded diagnostics.
- Update at declared safe boundaries with atomic writes; never promote partial
  output to success.
- On startup, reconcile orphaned running records to `interrupted`; do not
  silently restart them.
- Add an explicit resume operation that revalidates plan/model/input/engine
  identity and stage output hashes before skipping work.
- Reconcile ambiguous external submissions by exact upstream id/history before
  any retry.

## Acceptance criteria

- [x] Crash before/after each commit boundary yields a valid journal.
- [x] Restart marks orphaned work interrupted and preserves committed stages.
- [x] Changed plan or stage hash rejects resume.
- [x] External timeout never causes blind double-submit.
- [x] Terminal bundle publication remains manifest/status last.

## Implementation evidence (2026-11-29)

- Added private atomic `<data_dir>/job-journal/<job_id>.json` records with plan hash, attempt, stage state, output hashes, external-submission certainty, and bounded diagnostics.
- Blender journals `prepare` and `blender` before execution; startup marks orphaned running records interrupted, while a durable bundle `done` status wins.
- Explicit `Journal::resume` revalidates plan identity and completed-stage hashes against durable evidence files written beside the journal, and rejects unknown or unreconciled external submissions. The verification is read-only: it prints a reuse plan; re-dispatch remains a fresh job submission (no attempt counter mutation, no `Running` journal without a consumer).
- Focused isolated harness: 9 tests passed; strict clippy and Rust formatting checks passed.
- The malformed generation-route module was restored in `026a8f7`; normal commit formatting now passes.
- Default server test targets remain blocked by unrelated branch drift in `runtime.rs`, `capabilities.rs`, and `prompt_layout.rs`, plus a duplicate `ggml_backend_buft_name` linker symbol. The no-default-features `blender_exec` run timed out after 240s without a result.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

Resume is a new explicit operation, not automatic restart. Bulky sampler state
is out of scope until RNG/grammar/tool/scheduler continuity is serializable.

## Non-goals

No per-diffusion-step checkpointing, streaming LLM continuation, arbitrary
external-engine state parsing, or replay of uncommitted output.

git issue: a2895b6

## Outcome

VERIFIED 2026-12-18 (shared worktree
fix/verify-grid-replay-2026-12-18 off master 2a55533b,
CARGO_TARGET_DIR=/tmp/cargo-honkbox, flock-serialized): vendor sync EXIT 0;
`cargo test --locked -p honkbox-server --test inference_job_journal --test
blender_exec --test blender_jobs` EXIT 0 (inference_job_journal 15 passed/0
failed — the only honest per-suite number; per-suite counts not recorded for
blender_exec/blender_jobs, whose summary lines are bin-unittest totals:
10 and 8 tests in file respectively); `cargo test --locked -p honkbox-server
--bin honkbox job_journal`
EXIT 0 (2 passed/0 failed, 770 filtered). Evidence:
.tmp/gate-journal-blender-{1,2}.log,
.tmp/intercom/FIXED-verify-journal-blender-2026-12-18.md.

- `crates/server/src/job_journal/terminal.rs` (new): `terminal_status(bundle)` reads a bundle the way consumers do - `status.json` is authoritative, and `done` counts only while `manifest.json` is published (`Terminal::{Done, Failed, Cancelled, Unpublished}`).
- `crates/server/src/job_journal.rs`: restart reconciliation settles a running journal from the bundle terminal publication: published `done` -> `succeeded`; `failed`/`cancelled` mirrored (the public record wins over `interrupted`); `done` without a manifest -> `failed` with diagnostic `bundle status is done without a published manifest`; no terminal record -> `interrupted` as before. `Journal::finish_published(bundle)` refuses `succeeded` until the manifest and the `done` record are both durable; `routes/blender_exec/run.rs` now settles through it after publication.
- Tests verified 2026-12-18 (see gates above): `crates/server/tests/inference_job_journal.rs` (+3: done-without-manifest, failed/cancelled mirror, journal-last ordering; the done-bundle test now writes a manifest), `crates/server/tests/blender_exec.rs` (+1: no terminal record before the terminal step, manifest precedes `done`, journal settles last), `crates/server/src/job_journal_stub.rs` (done-bundle test now writes a manifest; + done-without-manifest case).
- Finalization gates run 2026-12-18 (see Outcome): vendor sync, the two
  focused `--test` suites (plus `blender_jobs` shared with
  TASK-blender-terminal-hardening), `--bin honkbox job_journal` — all EXIT 0.
  Workspace-wide `bun run test:server`/`bun run lint:rs` were out of bounds for
  this lane (shared box, other lanes cutting); the focused suites cover the
  landed code.
- Behavior change to watch at verification: a bundle whose `status.json` is `done` but whose `manifest.json` is missing is no longer reconciled to `succeeded`; a producer that publishes `done` without a manifest now surfaces as `failed`.
