# EPIC: Blender asset workstream

Status: in progress
**Priority:** P1
**Effort:** Medium
**Type:** epic
**Tags:** dcc, blender, assets, external-tools
**Owner:** main session
**Overview:** Headless Blender asset jobs for loop-lore consumers: UV prep, retopology, texture and bake maps, previews, rigging, and export through the typed job and artifact contract.
Research: `.tmp/research/shaders-materials-uiux-asset-pipeline-2026-11-20.md`,
`.tmp/research/texture-creation-workflows.md`,
`.tmp/research/loop-lore-godot-actionables.md`,
`.tmp/research/gen-flows-props-characters-locations-2026-11-20.md`,
`.tmp/research/creative-pipeline-promotion-2026-11-25.md`,
`.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md`,
`.tmp/research/dcc-additional-applications-honkbox-2026-11-25.md`,
`.tmp/research/workflow-command-orchestration-research-2026-11-26.md`

Consumer: loop-lore `.plan/tickets/TASK-mesh-qa-and-repair-chain.md` — the
first named production caller for local Blender steps (owner-scoped run,
external job/bundle ids, request/result digests, failure/cancel/restart).
It forbids silent backend failover, a skipped required stage, or a success
asset on a failed run, so the Blender route failure semantics are a
consumer contract, not an internal detail.

## Scope

Headless Blender jobs for UV prep, retopology, texture attachment, baking,
preview rendering, rigging, weight transfer, and export. Built-in operators
first; OSS addons after license recording and a headless operator probe; paid
addons detect-only. honkbox launches and manages Blender as an external
process; addons live inside Blender and are never incorporated into honkbox.

## Current landed state (source-verified 2026-11-26)

- **Landed:** Blender/addon/operator discovery and capability truth in
  `crates/external-tools/src/lib.rs`, `blender_addons.rs`, and
  `blender_addons.py`. UI-only or unproven addons are not offered.
- **Landed:** typed `AssetJob`/closed internal stages, embedded
  `blender_asset.py`, recipe/source hashes, manifests, stage progress, and
  stage-boundary cancellation in `blender_assets.rs`.
- **Landed:** `POST /v1/jobs/blender`, artifact-id/sha input resolution,
  pre-admission engine/version/stage/output gates, `ResourceKind::Blender`
  lease, supervised process group, atomic job bundle commit, artifact
  promotion, and `job_result` events in `routes/blender*.rs`.
- **Landed runtime preview:** `turntable {frames,resolution}` renders a
  bounding-box orbit strip; the route commits it as WebP. It is not a typed
  front/side/top scene render.
- **Extended bake maps and thumbnails are now in the public contract:**
  `BlenderBakeMap` exposes `color|normal|roughness|metallic|ao|height`,
  `BlenderStage` exposes `bake {maps,resolution}` and `thumbnail {frames,resolution}`,
  the route maps all of them (`routes/blender_stages.rs`), and the embedded
  recipe has a `BAKE_TYPES` entry per map plus a `thumbnail` dispatch
  (`blender_asset.py`). The earlier claim that the public DTO and the recipe
  only carried color/normal/roughness is stale.
- **Remaining extended-bake gap (not a DTO gap):** the HTTP route publishes
  only `manifest.json` (`name/kind/bytes/sha256/artifact_id` per artifact).
  The Godot-facing role/colorspace record lives in `bake-manifest.json`,
  which `build_bake_manifest`/`write_bake_manifest` produce inside
  `external-tools`; no `crates/server` path calls them. End-to-end extended
  bake therefore needs the sidecar on the route path, and each map's bake
  pass type proven against the pinned Blender build. The documented bake
  pass enum (2.83, 3.6 and 4.5 alike) lists `COMBINED`, `AO`, `SHADOW`,
  `POSITION`, `NORMAL`, `UV`, `ROUGHNESS`, `EMIT`, `ENVIRONMENT`, `DIFFUSE`,
  `GLOSSY`, `TRANSMISSION` — there is no `METALLIC` and no `DISPLACEMENT`
  entry, while the recipe maps `metallic`→`METALLIC` and
  `height`→`DISPLACEMENT`. An unsupported pass must fail the job with a
  named error, not an unclassified Python exception.
- **Operator correction (quadriflow):** landed on
  `feat-openscad-typed-jobs`. The recipe calls
  `bpy.ops.object.quadriflow_remesh(target_faces=…)`; absence, failure or a
  non-`FINISHED` result raises `RecipeError` and cannot publish a success
  manifest/artifact. The addon probe lists the same operator. The public
  stage name remains `quadriflow`; automatic output keeps the base-mesh
  warning. External/native alternatives remain research.
- **Related landed tooling, not a Blender-route stage:** OIIO `.tx`/ORM and
  sidecar logic exists in `texture_postprocess.rs`; `ToolId::Oiio` exists but is
  omitted from the generic `ToolId::ALL` discovery list. Do not claim a wired
  Blender→OIIO job chain.

## Tickets

- `FEAT-blender-job-route.md` — typed `POST /v1/jobs/blender` job kind + route (P1, done; source-verified route, supervised run, artifact-store input, lifecycle/events, and committed GLB/turntable manifest).
- `FEAT-blender-asset-preflight.md` — headless map/geometry normalization into engine-ready assets with a deterministic manifest (P1, done for the internal recipe lane).
- `TASK-blender-addon-capability-probe.md` — headless addon probe; built-in/free-OSS/paid-detect-only tiers with versions and licenses (P1, done).
- `TASK-blender-bake-extended-maps.md` — extended PBR bake maps + thumbnail delta (P0, open again: the DTO/recipe half landed, the route-side sidecar and the per-map bake-pass proof did not; reconcile in this existing ticket, no second bake ticket).
- `TASK-blender-retopology-and-optimization-adapter.md` — in progress: corrected `quadriflow_remesh` recipe/probe, fail-closed publication, live Blender 4.5.15 fixture and the named-consumer adapter verdict.
- `TASK-blender-terminal-hardening.md` — terminal-safe publication, content allowlists, header-keyed idempotency, process-group cancellation, and fault-injection coverage (P0, blocked pending serialized verification).
- `TASK-texture-postprocess-oiio.md` — mip/tile/colorspace/ORM sidecar (P0, crate/tooling done; separate from the Blender HTTP stage list).
- `FEAT-blender-rigging.md` — OSS-first rig jobs with bone/weight reports and base-rig-only warning (P2, done).
- `TASK-unirig-probe.md` — UniRig probe + wrapper-license decision (P2, in progress: probe surface landed; real rig run and wrapper decision outstanding).
- `BUG-blender-quadriflow-stage-silently-skips-on-missing-operator.md` — correct the Blender 4.5 retopology operator and hard-fail a missing required stage (P0, done).

## Dependency order

1. Keep discovery/preflight/job route as the shared execution foundation.
2. Reconcile the existing extended-bake ticket end to end (public DTO → route
   bounds → real recipe → manifest); do not add a second bake ticket. The DTO,
   route bounds and recipe are done; the route-side `bake-manifest.json`
   sidecar and a pinned proof per bake pass type are what remain.
3. Keep the corrected `quadriflow_remesh` call, matching probe and fail-closed
   publication rule intact. The operator correction unblocks loop-lore
   `TASK-mesh-qa-and-repair-chain`; external/native retopology alternatives
   remain research until a named consumer and pinned fixture require them.
4. Keep OIIO consumption in its existing post-process ticket and record the
   discovery-list gap there/with capability ownership; do not fold ORM logic
   into Blender recipes.
5. Scene-spec validation (`TASK-scene-spec-schema.md`, `epic-model-feedback`)
   depends on the landed artifact/admission/supervisor seams, then fixed-view
   rendering (`TASK-render-critique-loop.md`) extends the recipe. These are not
   Blender bake/export duplicates.
6. Rigging follows asset validation; UniRig remains gated on its real fixture
   and wrapper-license decision.
7. Engine bundle/import remains owned by `FEAT-game-engine-export-bundles.md`
   and `TASK-model-bundle-validation.md`; honkbox emits, engines verify.

## Acceptance

- One route-admitted bake fixture produces GLB, turntable, and `manifest.json`
  with sha256 + size per artifact, progress events, and working process-group
  cancel.
- Extended maps/thumbnails count as complete only when requestable through the
  public typed API, executed by the real embedded recipe, and published with
  their role and colorspace in the sidecar the route emits.
- A requested stage that the engine cannot execute fails the job with a
  named terminal status; it never publishes a success manifest or a success
  asset with the stage silently skipped (loop-lore
  `TASK-mesh-qa-and-repair-chain` forbids exactly this).
- Retopology records `seed` and Blender/addon versions; automatic rigs are
  labelled base-rig-only (no hero-character promise).
- External tools stay outside `Cargo.lock`; `deny.toml` policy unchanged.

## Verification

`cargo check --locked -p honkbox-server`,
`cargo test --locked -p honkbox-external-tools`,
`cargo test --locked -p honkbox-server --test blender_jobs`,
`bun run codegen:check`, and opt-in headless fixture:
`blender --background --factory-startup -noaudio --python <recipe.py> --python-exit-code 1 -- <job.json> <result.json>`.

## Non-goals

Embedded `bpy`, a scene editor, MCP tools, shipping a bundled Blender runtime,
another bake/OIIO/export ticket, agent frameworks, or a Blender→engine SDK.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 2 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
