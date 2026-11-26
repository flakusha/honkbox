# TASK: MemoryDemand estimator struct with labeled estimate/measured source

Status: done (2026-11-29; landed on master as `73df41a6` — `crates/residency/src/memory_demand.rs` with the 8-field `MemoryDemand` + `DemandSource::{Estimated,Clamped,Measured}`; evidence `.tmp/intercom/FIXED-residency-memory-demand-2026-11-29.md`)
Priority: P1
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: `MemoryDemand` with 8 fields and `DemandSource::{Estimated,Clamped,Measured}` maps to `residency::Demand` conservatively and labels estimate vs measured in logs/readouts.
Verification: `cargo test --locked -p honkbox-residency`
Links: `.tmp/research/residency-extended-fields-2026-11-25.md` Candidate 1, `crates/residency/src/lib.rs`, `crates/llm-worker/src/lib.rs`
Resources: per-test tmp dirs; `StubLlm` only; no GPU, no model downloads

## Change

- Add `MemoryDemand` (`weights_bytes`, `projector_bytes`, `kv_bytes`, `scratch_bytes`, `ram_bytes`, `headroom_bytes`, `measured: bool`, `source: DemandSource`) plus `DemandSource::{Estimated, Clamped, Measured}` in the residency seam only.
- Map `MemoryDemand` to existing `residency::Demand` conservatively: never understate VRAM when uncertain; estimator output reduced by `vram_budget_bytes` clamp is labeled `Clamped`.
- Estimator unit tests: decomposition sums, clamp relabels to `Clamped`, readouts/logs carry the estimate-vs-measured label.

## Acceptance criteria

- [x] `MemoryDemand` has exactly these 8 fields with `u64` byte widths;
  no per-layer/per-tensor, per-device, or fragmentation fields. —
  `MemoryDemand` declares exactly the 8 ticket fields; no others.
- [x] `source` is the 3-variant enum only; no free-form provenance string,
  no confidence float. — `DemandSource::{Estimated, Clamped, Measured}` only.
- [x] Mapping never understates VRAM; estimate vs measured is labeled in
  logs/readouts. — `to_demand` sums all five device-resident components
  incl. `headroom_bytes` (saturating) under the crate upper-bound
  convention; `Display` carries `estimated`/`clamped`/`measured` (tested
  per source). Review fix `0fa3360`: headroom counts toward VRAM; the
  clamp reduces `kv_bytes` only (mirroring `clamp_n_ctx`), a non-KV part
  alone over budget is refused, not clamped (`over_budget_bytes`).
- [x] No GPU, checkpoint, download, or new dependency in any test. — pure
  unit tests; `crates/residency/Cargo.toml` untouched; 29 tests passed.

## Progress

Implemented `crates/residency/src/memory_demand.rs` (+ `mod`/`pub use` in `lib.rs`) on branch `feat/residency-memory-demand`; commits `0c7a347` (`feat(residency): MemoryDemand estimator with labeled demand source`) + `0fa3360` (`fix(residency): count headroom in VRAM and clamp only KV`). Review rules: `headroom_bytes` counts toward VRAM; the clamp reduces `kv_bytes` only (mirroring llm-worker `clamp_n_ctx`), and a plan whose non-KV part alone reaches the budget is refused via `over_budget_bytes`, not clamped. Verification after `0fa3360`: `cargo test --locked -p honkbox-residency` — 30 passed (2 suites, 0.64s); `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` — no issues found; `cargo fmt --all -- --check` — clean; `bun run size` — `memory_demand.rs` not flagged. Clamp relabels to `Clamped` only when bytes are actually removed; `measured` is preserved through clamps. Lane-private target `/tmp/cargo-honkbox-memory-demand` per operator steer 2026-11-28.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

[UNKNOWN] Whether `scratch_bytes` can graduate to `Measured` on the Vulkan path without allocator hooks; treat as `Estimated` until a harness proves otherwise.

  issue: 9687646
