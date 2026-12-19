# FEAT: Image-to-3D object spike (IDOL sidecar)

<!-- markdownlint-disable MD013 MD060 -->

Status: in progress (code half delivered 2026-12-12; license decision + real run outstanding)
Priority: P2
Epic: epic-3d-capture
Owner: next-codegen
Acceptance: a prepared image produces a `.ply` + turntable bundle through a supervised job; licenses recorded.
Verification: fixture image run on CPU-eager; `cargo test --locked -p honkbox-server`
Links: `.tmp/research/splat-generation-rendering-idol-vkgs-2026-11-20.md` §1/§4A, `TASK-python-sidecar-subprocess.md`
Resources: per-test tmp dirs; gated encoders absent → named error, never stub

## Change

- Per-job `supervisor::run` + `residency` GPU-lease lane (`kind=3d-object`):
  uv-managed IDOL env (pinned rev, `uv sync --frozen`), `IdolPipeline` or
  `python -m idol.sample`, inputs from the artifact store by id.
- Bundle: `.ply` + `_input.png` + `_camera.json` + `output_turntable.webp`
  (vkgs preset ring, `TASK-splat-turntable-job.md`) + manifest (model rev,
  seed, mode, gaussians, sha chain).
- VRAM estimate 7.2 GB on the job kind; missing `HF_TOKEN` / gated encoders
  / EU-UK-KR territory (FLUX.2-dev NC terms) = named refusal, never stub.

## Delivered (code half, 2026-12-12)

- [x] `crates/server/src/routes/idol.rs`: job-level adapter over the landed
  python sidecar seam — explicit-argv supervised stages (`uv sync --frozen`
  only when `HONKBOX_IDOL_SYNC=1`, `python -m idol.sample`), input staged
  from the artifact store by id, bundle (`object.ply`, `object_input.png`,
  `object_camera.json`, `turntable/output_turntable.webp` via the landed
  `splat_turntable` job) and a last-written manifest (model rev, seed, mode,
  gaussian bound, device, sha chain over every artifact).
- [x] VRAM estimate 7.2 GB declared on the `3d` job kind through the ledger
  demand path (`admission::acquire_with_demand(ThreeD, 7_730_941_132 B)`).
- [x] Named refusals, never stubs: `LicenseDecisionMissing`,
  `EnvironmentUnpinned`, `SidecarDisabled`, `InterpreterMissing`,
  `EnvLockMissing`, `MissingHfToken`, `InputArtifactMissing`, `Bounds`,
  stage `Deadline`/`Cancelled` (group-killed, bundle never advertised
  complete), `SidecarFailed`, `MissingOutput`, `Turntable`.
- [x] Deterministic fake-binary tests (`routes/idol/tests.rs`): refusals by
  name, missing artifact, happy path (sync + render + pack + sha chain +
  argv contract), deadline kill, cancel kill (both assert no orphan and no
  manifest), VRAM constant.

## Gates (2026-12-12)

Run in the worktree on the final committed code (env
`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, clang 23.1.6, vendor sync 0):

| Gate | Exit | Result | Log |
|---|---|---|---|
| `cargo test --locked -p honkbox-server --bin honkbox idol` | 0 | 6 passed / 0 failed | `.tmp/gates-g3h.log` |
| `cargo test --locked -p honkbox-external-tools --lib external_process` | 0 | 4 passed / 0 failed (supervisor re-verified on the rebased tip) | `.tmp/reb2-ext-process.log` |
| `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` | 0 | clean after `e8fdb0c9f` (test-only idol re-exports gated behind `cfg(test)`) | `.tmp/prep-server-clippy.log` |
| `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` | 0 | clean | `.tmp/prep-ext-tools-clippy.log` |
| `cargo fmt --all -- --check` | 0 | clean | — |
| `bun run deny` | 0 | licenses/bans/advisories clean | — |
| `bun run size` | 0 | within budgets; no size-allow needed | — |
| `bun run test:unit` | 0 | 265 passed / 0 failed, 28 files | — |
| `bun run lint:padding` | 0 | clean | — |
| `bun run codegen:check` | 0 | no drift | — |
| `bun run plan:index:validate` | 0 | valid | — |

Rebased onto master `b3e40621` (which fixed the server clippy `useless_conversion` and lint:padding findings, then landed the 2026-12-12 review fixes through `839a3dea` — server downloads/routes, workers + `external_process` pipe draining/`kill_group`, web/ci/workflow, docs, sd-core/server clippy, web tests — plus three follow-up plan/llm-worker commits); all gates re-run green on the rebased tip.

Post-split effective code lines (non-blank, non-comment): `routes/idol.rs` 120,
`idol/error.rs` 92, `idol/check.rs` 49, `idol/stage.rs` 56, `idol/bundle.rs` 50,
`idol/run.rs` 143, `idol/tests.rs` 337 (test-exempt).

## Still outstanding

- The license decision on the Tencent/FLUX/DINOv3 stack (`product-licenses-*.md` §1)
  is NOT recorded; every run refuses with `LicenseDecisionMissing` until it is.
- The real run (pinned idol-sdk rev, uv env, HF_TOKEN, GPU) has never been
  executed; the fake-binary tests pin the contract, the live run is the
  round-trip check before any route mounts this job.

## Acceptance detail

- License decision on the Tencent/FLUX/DINOv3 stack lands BEFORE the run
  (`product-licenses-*.md` §1); the spike records the decision + AMD-box
  timing (CUDA-only fast path vs eager/CPU) as its primary output.
