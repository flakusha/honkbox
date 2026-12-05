# TASK: Release-before-mutate model gate

Status: proposed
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
