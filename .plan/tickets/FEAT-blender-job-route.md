# FEAT: Typed Blender job route

Status: done

Status evidence: FIXED-FEAT-blender-job-route.md, commits f710cfa/8367b42 (reconciled 2026-11-29)
**Priority:** P1
**Effort:** Medium
**Epic:** epic-blender-assets
**Owner:** main session
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability — validated by pre-admission checks, process-group teardown, atomic bundle rename, and lifecycle tests.
**Summary:** Typed `POST /v1/jobs/blender` admitting a stored 64-hex artifact id, closed stages/params, pinned engine contract, bounded output, and durable lifecycle/events with a path-free manifest.
**Context:** loop-lore consumes Blender assets through honkbox's typed job boundary; honkbox owns headless execution, supervision, and artifact publication.
**Acceptance Criteria:**
- [x] Stored artifact id and optional `scriptVersion` accepted; no filesystem path. (route resolves mesh from artifact store by id; digest mismatch is a 400 pre-admission — `crates/server/tests/blender_jobs.rs`)
- [x] Lifecycle runs through `/v1/jobs` and `/v1/events`; fixture writes `output.glb`, `manifest.json`, `output_turntable.webp`. (live HTTP fixture 2026-11-19, Verification below)
- [x] Cancel (as amended 2026-11-19/26 and `BUG-blender-assets-cancel-doc.md`): cooperative marker observed at stage boundaries, `timeout` deadline kills the process group and releases the lease; oversized/wrong-sha input rejected pre-admission. (supersedes the original kill-on-cancel wording)
**Verification:** `cargo check --locked -p honkbox-server` (clean tree), `cargo test --locked -p honkbox-server`, `bun run codegen:check`, `cargo test --locked -p honkbox-external-tools -- --ignored`, headless fixture `bash .tmp/e2e-job.sh`.
**Links:** `../loop-lore/.tmp/research/blender-fullcycle-production-editing-2026-11-18.md` §3.2; loop-lore `SOL-blender-job-boundary-and-contract.md`, `TASK-blender-headless-node-bridge.md`, `TASK-mesh-qa-and-repair-chain.md` (named consumer: first production caller for local Blender steps, and the source of the no-silent-skip / no-success-on-failure rule); `crates/server/src/jobs_registry/state.rs:78-111`; `crates/residency/src/lib.rs:54-100`; `TASK-process-supervisor.md`; `FEAT-blender-asset-preflight.md`; `TASK-blender-bake-extended-maps.md`; `TASK-blender-retopology-and-optimization-adapter.md`.
**Resources:** per-job temp dirs and assigned ports; one Blender process per job, killed in drop/finally; no shared patch cache.

## Change

- Extend the closed `JobKind` vocabulary in `crates/server/src/jobs_registry.rs` with `blender`. Reserved `ResourceKind::{Blender,ThreeD}` admission rows alone do not admit jobs.
- Add the typed DTO in `crates/api-types` (ts-rs + utoipa) and the route in `crates/server/src/routes.rs`: input `{assetId: <64-hex sha256>, format: glb|obj|ply}`, `stages` from a closed list, `params`, `engine {blenderVersion: "4.5.15", scriptVersion?: <sha>}`, `output {format: "glb", maxBytes}`, `manifest: 1`, optional `requestId` → `{jobId, status: "queued", requestId?, bundle?}`.
- Reuse `TASK-process-supervisor.md` for process lifecycle and `FEAT-blender-asset-preflight.md` for stage recipes. Every artifact write is `.part` + fsync + rename; cancel kills the supervised Blender process group immediately (supersedes the earlier stage-boundary marker design).
- Emit lifecycle through the existing jobs/events surface; metrics use bounded `kind=blender` labels with no user IDs, paths or prompts; enforce poly-count and byte caps at the route.
- Gate the route on `FeatureFlags`, not on reserved queue rows in `GET /v1/capabilities` (see `TASK-truthful-reserved-capability-rows.md`).
- Pipeline stays local-first: an on-host/LAN Blender process. A hosted endpoint is a later BYO-key fallback, never the default.

## Gates owed

Superseded (2026-12-13 reconcile): the Verification section below (2026-11-19 takeover) records the live fixture, server test suites, and codegen green; statuses reconciled to Done with commits f710cfa/8367b42 (both ancestors of master, verified 2026-12-13).

## Acceptance detail

A queued job reaches a terminal state with `output.glb`, `manifest.json` and `output_turntable.webp`; a cancelled job leaves no orphan process and releases its lease; oversized or wrong-sha input is rejected before the process starts. Automatic retopo/rig output is labelled base-mesh only.

## Stage vocabulary and failure semantics (amended 2026-11-26)

- The public stage list is `uv_unpack`, `uv_pack`, `voxel_remesh`,
  `quadriflow`, `attach_texture`, `bake`, `export_glb`, `turntable`,
  `thumbnail`; the public bake maps are `color`, `normal`, `roughness`,
  `metallic`, `ao`, `height`. An unknown `op` is a named 400 at the route
  (`routes/blender_stages.rs`).
- The route publishes `manifest.json` only: `name`, `kind`, `bytes`,
  `sha256`, `artifact_id` per artifact. The Godot-facing role/colorspace
  record is `bake-manifest.json`, and no `crates/server` path builds it —
  `build_bake_manifest`/`write_bake_manifest` are `external-tools` only. A
  consumer therefore gets roles and colorspaces only when the route-side
  sidecar lands (tracked in `TASK-blender-bake-extended-maps.md`).
- A stage the engine cannot execute must fail closed: a named terminal
  status, no success manifest, no success asset. The `quadriflow` stage now
  calls `bpy.ops.object.quadriflow_remesh`; absence, failure or a non-`FINISHED`
  result raises instead of degrading to a skipped-stage warning. The public
  stage name remains `quadriflow`; see
  `TASK-blender-retopology-and-optimization-adapter.md`.
- Terminal records are the commit marker and the last write: `done` can
  never outrun a complete manifest (`routes/blender_exec.rs`). Failed,
  cancelled and timed-out runs publish no success asset and no manifest.

## Implementation (2026-11-19)

- Route: `crates/server/src/routes/blender.rs` (the handler, the engine gate,
  the request validation), `crates/server/src/routes/blender_stages.rs` (the
  closed stage vocabulary + its bounds), `crates/server/src/routes/blender_exec.rs`
  (the supervised run). `routes.rs` registers the route and declares the
  three modules; the `supervisor` module moved from `main.rs` into
  `routes.rs` (the `#[path]`-included test harnesses pull in `routes.rs`,
  and the Blender route is the supervisor's first caller).
- The mesh is resolved from the artifact store by id — the route never takes
  a filesystem path — and the artifact id IS the content digest, so a wrong
  digest is a 400 before any process starts.
- Gates before the process: request shape (400), the mesh in the store (404),
  the mesh size (413), the engine contract (409/501), the admission lease
  (429), the data dir (503). A refused request never enters the registry.
- The run: the recipe files are written into the job's staging directory,
  Blender runs under the process supervisor (its own process group, a
  wall-clock bound, a group-wide teardown) and the artifacts are committed
  into the job bundle (`.part` + fsync + rename). Cancel is a STAGE-BOUNDARY
  cancel: the recipe checks a marker file between stages, so a bake is never
  interrupted mid-write.
- The turntable is a stage of its own (`turntable { frames, resolution }`):
  the recipe renders N views around the object and tiles them into one PNG;
  the bundle keeps it as webp (the workspace has no animated webp encoder,
  so the turntable ships as one still).
- The engine contract pins the Blender version; the recipe digest is
  optional (`scriptVersion` absent = the server runs its current recipe,
  present = a recipe change is a named 409).
- Tests: `crates/server/tests/blender_jobs.rs` (the request shape, the store
  misses, the digest mismatch, the no-engine 501 that registers no job, the
  OpenAPI path, the capability row) + the inline unit tests of the request
  validation. The recipe itself is exercised by the real-Blender fixture
  (`cargo test --locked -p honkbox-external-tools -- --ignored`).

## Verification (2026-11-19, takeover)

- `cargo fmt --all -- --check` — clean; dprint check of both generated files — clean.
- `cargo test --locked -p honkbox-server` (project-local CARGO_TARGET_DIR):
  all suites green.
- Live HTTP fixture `bash .tmp/e2e-job.sh` against local Blender 4.5.15:
  `202` accepted, job reached `status.json: done` with `output.glb`,
  `output_turntable.webp` and a path-free `manifest.json` (sha256 per artifact).
- `bun run codegen:check` — api-types tests passed and OpenAPI covers every
  mounted route; the first run hit a full `/tmp` zram device (environmental),
  rerun with the project-local target dir. Final diff check runs after the
  generated files are staged.
- Clean-tree `cargo check --locked -p honkbox-server` — 0 errors after the
  P0-1 compile plumbing landed; `cargo clippy --workspace --all-targets --
  -D warnings` — 0 errors. The bounded `honkbox_jobs_total` grid is covered
  by an inline test in `crates/server/src/metrics.rs`, and the route-side
  duplicate increment is gone (one count per admitted job).

**Resolved:** 2026-12-13 registry-driven close: git issue 14c32c4 (registry tip: 1cccdedd Konstantin Fedotov Auto-closed: ticket FEAT-BLENDER-JOB-ROUTE marked done in index.json)
