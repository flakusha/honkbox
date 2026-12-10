# TASK: Swap entry byte awareness with reasoned eviction

Status: done
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: swap entries record per-entry bytes and evict under a byte cap (expired, LRU, then KV-before-weights) with a reason, keeping `llm_max_loaded` and pin/drain semantics unchanged.
Verification: `cargo test --locked -p honkbox-server swap`
Links: `.tmp/research/residency-extended-fields-2026-11-25.md` Candidate 2, `crates/server/src/swap.rs`
Resources: per-test tmp dirs; `StubLlm` only; no GPU, no model downloads

## Change

- Add `ResidentBytes` (`weights_bytes`, `projector_bytes`, `kv_bytes`, `measured: bool`) to the swap entry, recorded from the estimator at load (scratch/headroom gate admission only, never stored per entry).
- Add `EvictionReason::{Expired,Lru,BytesPressure,KvOnly,Explicit,Conflict}` threaded through `evict_idle` / `trim_for_load` / `evict_by_slug` / `evict_all_unpinned` / unload routes.
- Byte cap is opt-in/config-gated; when enforced it trims expired entries first, then LRU, then KV-before-weights; `llm_max_loaded` count-cap semantics unchanged and pin/in-flight drain behavior unchanged.

## Acceptance criteria

- [x] Per-entry bytes recorded at load; `measured` false until a harness measures loads.
- [x] Eviction order expired, then LRU, then KV-before-weights, with reason surfaced as a bounded label plus additive readout field.
- [x] `llm_max_loaded` semantics unchanged; no byte-cap default that could evict hot models on uncalibrated estimates.
- [x] Pin and in-flight drain (`Arc` holders) behavior unchanged; no per-entry prefix-hash or KV-block tables.
- [x] No GPU, checkpoint, download, or new dependency in any test.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

[UNKNOWN] No harness has calibrated a safe default byte cap for mixed workloads; the cap stays opt-in until estimator calibration lands.


git issue: 5c350bd

## Outcome (swap-bytes-prefix-diag, 2026-12-08)

Landed on master `f7824c6d` (swap-bytes-prefix-diag finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-swap-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Implemented on `feat/swap-bytes-prefix-diag-2026-12-08` (worktree
`tree/feat-swap-bytes-prefix-diag-2026-12-08`), together with
TASK-llm-prefix-layout-diagnostics (shared commit).

- `crates/server/src/swap.rs` + new `crates/server/src/swap/bytes.rs`:
  `ResidentBytes { weights_bytes, projector_bytes, kv_bytes, measured }`
  with `total_bytes()` / `drop_kv()`; recorded per entry at load/seed from
  an estimator seam (`bytes::ByteEstimator`; production
  `catalog_byte_estimator` = registry on-disk weight size + sibling-mmproj
  file size; scratch/headroom never stored per entry). K/V bytes come from
  the seeded prefix layout.
- `EvictionReason` threaded: `evict_idle` -> `Expired`, LRU count trim ->
  `Lru`, byte-cap trim -> `BytesPressure`, `evict_by_slug` /
  `evict_all_unpinned` -> `Explicit`, incompatible conflict replacement ->
  `Conflict`, byte-cap KV drop -> `KvOnly` (entry stays resident with
  weights hot, `last_eviction` surfaced). Bounded
  `honkbox_swap_evictions_total{kind,reason}` metric (17 x 6 grid) plus a
  bounded recent-eviction ring (`SwapManager::recent_evictions`, cap 16).
- Opt-in `[swap] max_resident_bytes` (default `None`; file key + env
  `HONKBOX_SWAP_MAX_RESIDENT_BYTES`), enforcing expired -> LRU ->
  KV-before-weights; pinned entries never auto-evict; `llm_max_loaded`
  and in-flight `Arc` drain untouched.
- `GET /v1/memory` + `GET /running` now populate the already-defined
  `weights_bytes`, `projector_bytes`, `kv_bytes`, `total_bytes`,
  `measured`, `demand_source`, `eviction_reason` fields (no new DTO
  fields; `packages/web-ui/src/gen` untouched). api-types doc comments
  updated where fields are no longer always `null`.
- Tests in `crates/server/tests/swap.rs` (StubLlm only): ResidentBytes
  recording (`measured: false`), expired -> LRU -> KV-only order, reason
  threading, `llm_max_loaded` unchanged without a cap.

Owed verification (CODEGEN-only lane; box busy, zero cargo runs here):

- `cargo test --locked -p honkbox-server --test swap`
- `cargo test --locked -p honkbox-server --test memory_readout_bytes`
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`
- `cargo fmt --check -p honkbox-server`
- `bun run check` / `bun run ci` (finalizer)

Gates run here (cargo-free): `rustfmt --edition 2024` + `--check` on all
touched `.rs` files PASS; `git diff --check` PASS;
`bun run audit:config-example` PASS (17/17 sections);
`bun run docs:check` PASS (18 files); `bun run audit:plan-refs` reports
only the 30 pre-existing DANGLING refs into gitignored generated `.plan`
artifacts (epic-ash-native-families / TASK-plan-index-generator),
unchanged by this lane.
