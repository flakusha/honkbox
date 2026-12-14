<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: ash-device-tensor-residency

Status: in-progress
Priority: P1
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one bounded device-local tensor pool per request proves explicit sizes/alignment, bounded sub-allocation, generation-checked lifetime, request isolation, named upload/readback points and refusal-before-dispatch, while feeding the existing device capacity admission and `honkbox-residency` demand seams instead of a second ledger or cache.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute tensor_residency`; `cargo test --locked -p honkbox-residency capacities_admits`; `cargo clippy --locked -p honkbox-ash-backend --features ash-compute --all-targets -- -D warnings`; the two `#[ignore]`d Vulkan proofs under one exclusive device lease.
Links: `.tmp/research/ash-followups-tight-specs-2026-12-11.md` §2; `crates/ash-backend/src/tensor_residency.rs`; `crates/ash-backend/src/raw.rs`; `crates/ash-backend/src/device.rs`; `crates/residency/src/lib.rs`.
Resources: generated exact-fraction fixtures only; no checkpoint, download, port, database or global cache; the device proofs are ignored and need one named compute device under an exclusive lease.

## Change

- Add `crates/ash-backend/src/tensor_residency.rs`: a request-scoped
  `TensorStore` over one fixed-capacity pool. `SubAllocator` is first-fit,
  alignment-aware, checks every add for overflow, coalesces free spans and
  rejects double frees and unknown spans. Each region is handed out as a
  `TensorHandle` carrying slot, generation and request id; resolution rejects
  a freed handle, a reused-slot stale handle and a handle from another request
  by name.
- `TensorStoreConfig` declares the device-local capacity, sub-allocation
  alignment and host staging bytes. It exposes the existing surfaces rather
  than a new ledger: `capacity_requirements()` feeds
  `PhysicalDeviceInfo::admit`, and `demand()` is the existing
  `honkbox_residency::Demand` (one GPU slot, pool bytes as VRAM, staging as
  RAM). `admit(&Capacities)` refuses before allocation when the configured
  residency capacities can never hold the pool.
- `VulkanTensorArena` is the device-local backend: one `DEVICE_LOCAL` storage
  buffer, one host-visible/coherent staging buffer and one copy command
  buffer. Uploads and readbacks are named transfer points (staging write or
  read around one `vkCmdCopyBuffer`) with bounds and staging checks before any
  Vulkan call. Every allocation failure path frees what it created; `Drop`
  releases exactly once.
- Add the single `record_copy_buffer` wrapper to `raw.rs`; no other module
  gains `unsafe`.
- `TensorStats` records live device bytes, configured host bytes, upload and
  readback counts and bytes, peak transfer, allocation/free counts, and
  transfer-phase durations. No throughput is derived from the durations.
- `Capacities::admits` exposes the residency crate's existing oversized-demand
  rule so the backend reuses it instead of re-implementing budget math.

## Acceptance criteria

- [x] Explicit sizes and alignment: `align_up` is overflow-checked and rejects
      non-power-of-two alignments; regions are aligned and at least the
      requested payload.
- [x] Bounded sub-allocation: first-fit within one fixed capacity, coalescing
      on free, refusal with `tensorPoolFreeBytes` when no span fits.
- [x] Checked lifetime: generation-checked handles; freed, stale and
      cross-request handles fail by name; release is idempotent and
      cancellation-safe via `Drop`.
- [x] Existing budget integration: device admission through
      `CapacityRequirements`, residency demand through `Demand`/`Capacities`;
      refusal happens before any backend allocation or transfer.
- [x] Reuse proofs on a recording backend: one synthetic Qwen decode and one
      DiT block upload persistent weights once, never per op, and reuse state
      without stale-buffer aliasing; exact-fraction round trip matches the host
      reference.
- [x] Observability: device bytes, host bytes, transfer counts/bytes and
      phase durations recorded; no throughput claim.
- [x] Unsafe boundary: the only new `unsafe` is the audited
      `record_copy_buffer` wrapper in `raw.rs`; the one-job/one-device rule is
      unchanged.
- [ ] GPU gate: both `#[ignore]`d device proofs pass on a real Vulkan device
      under an exclusive lease, exact-fraction CPU/Vulkan parity is verified,
      and an interleaved same-window measurement against the host-visible path
      is recorded before any throughput claim.

## Verification

```sh
cargo fmt --all -- --check
cargo check --locked -p honkbox-ash-backend --features ash-compute --all-targets
cargo test --locked -p honkbox-ash-backend --features ash-compute tensor_residency
cargo test --locked -p honkbox-residency capacities_admits
cargo clippy --locked -p honkbox-ash-backend --features ash-compute --all-targets -- -D warnings
```

The two device tests are ignored with the named reason "requires a Vulkan
device; GPU testing is disabled in this turn". They must run alone on one
named compute device under an exclusive lease, with generated tensors only.

## Evidence 2026-12-14

- **[FACT]** `cargo test --locked -p honkbox-ash-backend --features ash-compute
  tensor_residency`: 16 passed, 0 failed, 2 ignored (the device proofs), 501
  filtered out.
- **[FACT]** `cargo test --locked -p honkbox-residency capacities_admits`: 1
  passed, 0 failed.
- **[FACT]** `cargo check --locked -p honkbox-ash-backend --features
  ash-compute --all-targets`: exit 0.
- **[FACT]** `cargo clippy --locked -p honkbox-ash-backend --features
  ash-compute --all-targets -- -D warnings`: exit 0, no findings.
- **[FACT]** `cargo fmt --all -- --check`: exit 0.
- **[UNKNOWN]** Real-device parity, device-local memory availability, staging
  coherence and same-window timing are unproven. This ticket makes no
  throughput, VRAM or model-quality claim.

## Remaining GPU gate

- Run `device_local_pool_round_trips_exact_fractions` and
  `device_local_weights_survive_one_synthetic_decode` on one named device
  under an exclusive lease.
- Compare Vulkan readback against the CPU exact-fraction fixture on that
  device (the CPU side is already green).
- Record interleaved same-window device-local vs host-visible timing before any
  throughput statement; the current `TensorStats` durations are not a
  throughput claim.
- Bound the pool sizing against a real device's `maxStorageBufferRange` and
  reported device-local heap (the admission path exists; no hardware number is
  recorded yet).

## Non-goals

A second memory ledger, registry or cache; cross-request tensor reuse; new
inference backends or default changes; model weights or downloads; multi-GPU
or tensor parallelism; a throughput, VRAM or quality claim.
