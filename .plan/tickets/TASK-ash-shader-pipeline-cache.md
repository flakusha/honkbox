# TASK: Build-time shaders plus persisted pipeline cache

Status: in-progress
Priority: P3
Epic: epic-ash-native-families
Owner: comfy-lane
Acceptance: cold-start pipeline-creation time is logged per kernel today, stable kernels embed precompiled SPIR-V, and the runtime pipeline-cache blob persists under `data_dir` keyed by driver UUID with the runtime-compile fallback intact.
Verification: `cargo test --locked -p honkbox-ash-backend`, `bun run spdx`
Links: `.tmp/research/vulkan-colibri-hyperstream-2026-11-25.md` §7.1, `crates/ash-backend/src/compute.rs`, `crates/ash-backend/src/device.rs`
Resources: normal CPU test process; no GPU lease required for the logging step

## Attribution

Build-time-compile plus pipeline-cache practice from `maeddesg/vulkanforge` (GPL-3.0-only — pattern only, no code contact; GPL code is never vendored or copied into the AGPL tree). Method: white-room. Ordering (metric, then embedded SPIR-V, then persisted cache) and all build changes are honkbox-original.

## Change

- Ordered: (1) log cold-start pipeline-creation time per kernel today, one metric, no behavior change; (2) embed precompiled SPIR-V for the stable kernels (elementwise, matmul, softmax) via the existing build path; (3) persist and reload the pipeline-cache blob under `data_dir` keyed by driver UUID.
- Each step keeps the runtime-compile fallback (honest on unknown drivers; slow path always works).
- New shaders carry `// Provenance:` lines per the existing `spdx` gate.

## Acceptance criteria

- [ ] Cold-start metric exists before any caching change.
- [ ] Cache hit and fallback paths are both exercised in tests without a GPU.
- [ ] Unknown-driver behavior stays runtime-compile, never an error.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Step (2) was already on master and is not re-done: the stable kernels
  embed precompiled SPIR-V from `build.rs`
  (`crates/ash-backend/src/compute.rs`, `include_bytes!(concat!(env!("OUT_DIR"),
  "/<kernel>.spv"))`, checked by `spirv_words`' magic assertion).
- Step (1): every compute pipeline is created through
  `pipeline_cache::timed`, which reports the kernel's shader name, the
  SPIR-V size, the wall-clock creation time and whether the cache was
  seeded. Without an installed observer the record is one stderr line
  (`ash pipeline: kernel=<name> spirv_words=<n> create_us=<n>
  cache=seeded|cold`).
- Step (3): `VulkanDevice` owns one `VkPipelineCache`. Its key is the core
  1.1 `VkPhysicalDeviceIDProperties::deviceUUID` plus vendor, device,
  driver and API versions; the blob lives at
  `<data_dir>/ash/pipeline-cache/<uuid-hex>` and is written back after each
  pipeline and on device drop.
- Fallback intact: a Vulkan 1.0 device or an all-zero UUID, an unset
  directory, a missing, foreign or torn file, a driver that refuses the
  data, or an unwritable directory all leave an empty cache and the runtime
  compile. Nothing here fails a pipeline.
- Files: new `crates/ash-backend/src/pipeline_cache.rs` and
  `pipeline_cache/tests.rs`, one `pub mod` line in `lib.rs`, additive
  wrappers in `raw.rs`, cache fields and methods in `device.rs`, the timed
  creation in `compute.rs`, and one `set_directory` call in
  `crates/server/src/config/load.rs` under the existing `ash-*` features.
- Tests (no GPU): blob round trip and foreign identity; damaged, foreign and
  truncated files; store, reload, replace and a failed store keeping the
  old blob with no `.part` left; every embedded kernel named and an edited
  word `unnamed`; `timed` reporting name and cache state through the
  observer. `live_device_holds_a_pipeline_cache` is `#[ignore]`.

Finalization commands:

- `cargo test --locked -p honkbox-ash-backend --features ash-compute
  pipeline_cache`
- `cargo test --locked -p honkbox-server --bin honkbox config::load`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`

Known risks:

- Nothing was compiled or run. The ash 0.38 signatures used
  (`create_pipeline_cache`, `get_pipeline_cache_data`,
  `destroy_pipeline_cache`, `PhysicalDeviceIDProperties`) were read from the
  registry source, not exercised.
- No hit-rate or speed-up is measured: the ticket's metric is the creation
  time, and whether a driver reuses the persisted bytes is only visible in
  that time falling on a later run.
- The blob is not saved when the process is killed before the next pipeline
  or drop.
- The cache is process-wide per device and written from whatever thread
  creates the last pipeline; two `VulkanDevice`s on one driver in one
  process overwrite each other's blob last-writer-wins.


git issue: caed40a
