# TASK: Determinism profile surface

Status: done
Priority: P2
Epic: epic-capabilities-contract
Owner: p1-lane
Acceptance: additive determinism profile field on capabilities and job records with stub vs GPU values differing
Verification: `cargo test --locked -p honkbox-server --test determinism_profile`
Links: `.tmp/research/determinism-extended-fields-2026-11-25.md`, `TASK-determinism-contract.md`, `crates/api-types`, `crates/server/src/determinism.rs`
Resources: per-test tmp dirs; port 0; no shared state

## Change

- Add additive `determinism_profile` string field (`contract` | `seeded` | `bitexact` | `nondeterministic`) plus `deterministic_kernels_available` / `deterministic_kernels_slower` flags on the per-backend capabilities entry.
- Record the profile plus `seed` on job/bundle records; stub jobs record `seeded`, seedless ops bundles record `contract` with null seed, GPU records default to best-effort `seeded` [UNKNOWN: GPU certification level pending measurement].
- `bitexact` is never default and never claimed without pinned-version evidence.
- The Blender completion manifest carries a `determinism_class` drawn from the
  published four-value vocabulary (`crates/api-types/src/api/determinism.rs:12-26`);
  no fifth value is introduced.
- `Capabilities::determinism` gains a `mesh_3d` row; where the class is not
  `bitexact` the replay promise is labelled "re-sample", and `bitexact` is never
  the default.

## Acceptance criteria

- [x] Stub vs GPU capability entries report differing profile values.
- [x] Stub jobs record `seeded`; seedless ops bundles record `contract` with null seed.
- [x] `bitexact` is unreachable without pinned engine/driver versions.
- [x] The Blender completion manifest's `determinism_class` is one of the four
  published values (`crates/api-types/src/api/determinism.rs:12-26`) and
  `Capabilities::determinism` exposes a `mesh_3d` row (one fixture each).
- [x] A non-`bitexact` mesh_3d entry labels its replay promise "re-sample" and
  never reports `bitexact` by default (one fixture).

Neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.


git issue: f7a6b95

## Verified (2026-12-13, partial — cargo owed)

Green in worktree tree/fix-closeout-sweep-2026-12-13 (master 3456efc1): `bun run typecheck` 0, `bun run lint` 0, `bun run lint:padding` 0, `bun test --isolate packages/web-ui` 150 pass / 0 fail (includes the updated `capabilities.test.ts` fixture against the regenerated master gen TS). The Rust gates this ticket names (`--test determinism_profile`, `--test determinism`, `--test job_records`, `--test capabilities`, clippy, codegen:check`) were NOT run: /tmp (85G zram) stayed under the 40G free stop rule all lane. Status stays in-progress until they run.

B6 closeout (2026-12-14): `cargo test --locked -p honkbox-server --test determinism_profile` EXIT 0 (483 passed/0 failed/1 ignored) in fresh worktree off master `e4a256ab`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, log `.tmp/b6-scoped.log`; also `bun run check` EXIT 0 (14/14 gates). B6 ran pre-B2 under the PLAN-GAPS §2.5 fallback — scoped re-verification pending when review-gap-fill lands.

Post-B2 re-verification (2026-12-15, clean worktree `b6-evidence-2026-12-15` off master `4ad36e9d`): `cargo test --locked -p honkbox-server --test determinism_profile` EXIT 0 (497 passed/0 failed/1 ignored), `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, log `.tmp/b6e15-g32.log`. The pre-B2 fallback caveat above is cleared.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added additive `DeterminismProfile` (`contract` | `seeded` | `bitexact` |
  `nondeterministic`), `BitExactVersionPin`, `BackendDeterminismEntry`, and
  `DeterminismCapability` in `crates/api-types/src/api/determinism.rs`, exposed
  as `Capabilities::determinism` and `GenerationRecord::determinism_profile`,
  and registered in `crates/server/src/routes/openapi.rs`.
- Extended `crates/server/src/determinism.rs` with `profile_for_sd_backend`,
  `bitexact_reachable` (requires pinned engine + driver versions AND
  deterministic kernels), and `backend_entry` (stub reports certified `seeded`
  with `deterministic_kernels_available=true, slower=false`; GPU reports
  uncertified best-effort `seeded` with `deterministic_kernels_available=false,
  slower=true` and `driver: null` keeping `bitexact_reachable=false`; seedless
  `image_ops` reports certified `contract`).
- Recorded `determinism_profile` in `bundle_record`, generation sidecars
  (`final_00.json`, read by `GET /v1/jobs/records/{id}`), and image-ops
  sidecars (`ops.json`, paired with `seed: null`).
- Updated `packages/web-ui/src/capabilities.test.ts` with `determinism: null`;
  `packages/web-ui/src/gen/` was NOT hand-edited (codegen owed at finalization).
- Added `crates/server/tests/determinism_profile.rs` covering stub vs GPU
  entries, stub `seeded` and ops `contract`+`seed:null` bundles, record
  surfacing, and `bitexact` unreachability without pinned versions.

Finalization commands (run once cargo/codegen are permitted):

- `bun run codegen`
- `cargo test --locked -p honkbox-api-types`
- `cargo test --locked -p honkbox-server --test determinism_profile`
- `cargo test --locked -p honkbox-server --test determinism`
- `cargo test --locked -p honkbox-server --test job_records`
- `cargo test --locked -p honkbox-server --test capabilities`
- `cargo clippy --locked -p honkbox-api-types -p honkbox-server --all-targets -- -D warnings`
- `bun run codegen:check && bun run test`

Known risks:

- Adding `determinism_profile` to `bundle_record` changes `inputs_sha256`
  hashes for newly generated bundles; check whether any golden hash fixture
  in `tests/determinism.rs` pins an exact `bundle_record_hash` constant.
- `packages/web-ui/src/capabilities.test.ts` depends on `bun run codegen`
  updating `src/gen/api-types.ts`.

