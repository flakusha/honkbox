# TASK: Blender bake extension (metallic/AO/height + thumbnail)

Status: in progress
Priority: P0
Epic: epic-model-feedback (see also `epic-blender-assets.md`)
Owner: main session
Acceptance: asset jobs bake metallic, AO, and height maps and emit a thumbnail/turntable artifact through the public typed API and real embedded recipe; the published manifest and its sidecar record every map with its role and colorspace, and a map whose bake pass the pinned Blender build cannot execute fails the job instead of publishing an empty map.
Verification: `cargo test --locked -p honkbox-external-tools`, `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run codegen:check`; live-Blender cases stay opt-in
Links: `.tmp/research/texture-creation-workflows.md` §5, `.tmp/research/creative-pipeline-promotion-2026-11-25.md`, `.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md` (H-DCC5), `TASK-bake-job-contract.md`, `FEAT-blender-asset-preflight.md`, `FEAT-blender-job-route.md`; loop-lore `TASK-mesh-qa-and-repair-chain.md` (named consumer)
Resources: per-test tmp job dirs; no shared Blender process

> Note (2026-12-20, ompwave-c4 reopen-reconcile, base master f138a773): the registry
> auto-closed this ticket done in the index on 2026-11-29 (History below), but the
> body open items remain: no `crates/server` path calls
> `build_bake_manifest`/`write_bake_manifest` (both live only in
> `crates/external-tools/src/blender_assets.rs`; the only call site is the prepare
> path at :488, definitions at :712 and :824), so no route emits
> `bake-manifest.json`; and `crates/external-tools/src/blender_asset.py:36` and
> :38 still map `metallic`→`METALLIC` and `height`→`DISPLACEMENT` with only the
> map-name allowlist raise at :203-204 before the bake call at :215 — no named
> unsupported-pass guard. `epic-blender-assets.md:86` agrees the ticket is open
> again.

## Change

- Delta on the landed recipe + `TASK-bake-job-contract.md` (contract first,
  this extends it): new `BakeMap` variants `Metallic`, `Ao`, `Height`, and a
  `Thumbnail` stage (single still + turntable frames for the loop-lore asset
  browser) — all backward-compatible `AssetStage` additions. The DTO, route
  bounds and recipe halves of this delta have landed; what remains is the
  published sidecar and the per-map bake-pass proof (see Verification
  Notes).
- Baked discrete maps are the input to the OIIO ORM pack; roles/colorspaces
  follow the Godot contract (`loop-lore-godot-actionables.md` §4).

## Acceptance detail

- Structural tests only (dimensions, PNG magic, manifest sha chain — same
  style as `parity.rs`); no byte-equality claim across Blender versions.
- Stage-boundary cancel keeps working.
- Quadriflow absence no longer degrades to a skipped stage: the job fails
  closed with a named terminal status (the operator correction itself is
  owned by `TASK-blender-retopology-and-optimization-adapter.md`).

## Verification Notes (2026-11-26 re-verification)

The 2026-11-25 note is superseded on the DTO/recipe half:

- The public `BlenderBakeMap` enum now exposes `Color`, `Normal`, `Roughness`,
  `Metallic`, `Ao`, `Height` (`crates/api-types/src/lib.rs:2825-2838`) and
  `BlenderStage` has `Thumbnail { frames, resolution }` (`:2813-2819`).
  The earlier line references (`:2718-2765`, `:2767-2777`) were the pre-change
  file.
- The route maps every one of them onto the internal vocabulary
  (`crates/server/src/routes/blender_stages.rs:134-181`), with the bake-map
  bounds and the shared view bounds for `turntable`/`thumbnail`.
- The embedded recipe has a `BAKE_TYPES` entry per map and a `thumbnail`
  dispatch (`crates/external-tools/src/blender_asset.py:32-39`,
  `:387-403`, `:425-426`).

What is still open (this is why the ticket is reopened):

- The route publishes `manifest.json` only (`name`, `kind`, `bytes`,
  `sha256`, `artifact_id`). The role/colorspace record is
  `bake-manifest.json`, and no `crates/server` path calls
  `build_bake_manifest`/`write_bake_manifest` — both live in
  `crates/external-tools/src/blender_assets.rs`. Until the route emits the
  sidecar, roles and colorspaces never reach a consumer.
- Each map needs a pinned proof that the pinned Blender build can bake its
  pass. The documented bake pass enum is the same in 2.83, 3.6 and 4.5
  (`bpy_types_enum_items/bake_pass_type_items`; the 2.83 API page inlines
  the same list): `COMBINED`, `AO`, `SHADOW`, `POSITION`, `NORMAL`, `UV`,
  `ROUGHNESS`, `EMIT`, `ENVIRONMENT`, `DIFFUSE`, `GLOSSY`, `TRANSMISSION` —
  there is no `METALLIC` and no `DISPLACEMENT` entry, and `DIFFUSE` is the
  colour pass the recipe already uses. The recipe maps
  `metallic`→`METALLIC` and `height`→`DISPLACEMENT`, so those two maps
  cannot bake on any supported build: the enum lookup raises inside
  Blender, which fails the job but with an unclassified Python error. The
  required behaviour is a named error before the process spends the bake,
  plus a decision on what `metallic`/`height` actually mean against a build
  that has neither pass.
- The `Thumbnail` stage renders PNGs that the route copies verbatim (only
  `kind == "preview"`, i.e. the turntable, is converted to webp). The
  consumer-facing container for thumbnails is therefore still open.

Close only when the DTO, route bounds, real recipe, published manifest AND
sidecar all expose and execute the accepted variants end to end, with a
pinned fixture per map and a named failure for an unsupported pass.

**History:** 2026-11-25 registry-driven close: git issue 2cb7655 (registry tip: 67ed2cd Konstantin Fedotov Auto-closed: ticket TASK-BLENDER-BAKE-EXTENDED-MAPS marked done in index). Reopened 2026-11-26 on source re-verification: the DTO, route bounds and recipe half had landed, the route-side sidecar and the per-map bake-pass proof had not.

**Resolved:** 2026-11-29 registry-driven close: git issue 2cb7655 (registry tip: 67ed2cd Konstantin Fedotov Auto-closed: ticket TASK-BLENDER-BAKE-EXTENDED-MAPS marked done in index.)

**Re-reconciled 2026-12-20 (ompwave-c4):** the 2026-11-29 registry close was
automatic, not earned; Status reset to `in progress`. Master `f138a773` still has
zero `crates/server` consumers of `build_bake_manifest`/`write_bake_manifest`
(`crates/external-tools/src/blender_assets.rs:488` prepare-path call only;
definitions :712/:824), and `crates/external-tools/src/blender_asset.py:36`/:38
still select `METALLIC`/`DISPLACEMENT` with no named pre-flight guard before
`bpy.ops.object.bake` at :215 (only the map-name raise at :203-204).
`epic-blender-assets.md:86` already records the reopen.

**Re-reconciled 2026-12-21 (finalize):** wave32 landed on master (`5c30f4bb`):
route-side `bake-manifest.json` emission (`blender_exec/run.rs` +
`publish.rs`) and the recipe named unsupported-pass guard (`blender_asset.py`
`BAKE_UNSUPPORTED`). Still open: per-map bake-pass proof and thumbnail
container — Status stays `in progress`.

## Verified (ompwave-c4 reopen-reconcile, 2026-12-20 — base master f138a773)

- Docs reconciliation from code reads only; no gates run, no boxes changed.
- Status `done` on :3 was a registry auto-close (History above, git issue
  2cb7655, 2026-11-25 and 2026-11-29), while the body (:49-72) lists the
  route-side sidecar, per-map bake-pass proof and thumbnail container as open.
- `grep build_bake_manifest|write_bake_manifest|bake-manifest` over
  `crates/server` → zero hits; only `crates/external-tools/src/blender_assets.rs`
  (`:488` call in prepare, `:712` build, `:824` write, `:865` internal caller).
- `crates/external-tools/src/blender_asset.py:36` `"metallic": "METALLIC"` and
  `:38` `"height": "DISPLACEMENT"`; guard is only the `BAKE_TYPES` membership
  raise at :203-204; bake executes at :215 — no named METALLIC/DISPLACEMENT
  pre-flight error.
- `epic-blender-assets.md:86` ("open again") agrees with this reopen;
  `epic-model-feedback.md:46` corrected to match.
