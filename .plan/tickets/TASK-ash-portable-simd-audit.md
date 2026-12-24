# TASK: Ash portable SIMD audit for hot CPU kernels

Status: proposed
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: an audit report inventories CPU-specific intrinsic and scalar loop sites in `crates/ash-backend` hot kernels; unsafe-outside-`raw.rs` discipline is confirmed and remains enforced by the crate-root deny; a measured CPU benchmark exists before any kernel rewrite. No dependency is added and no product code lands in this first slice.
Verification: review of the audit report against `crates/ash-backend/src/{compute,matmul,attention,dequant_q8_0,conv2d}.rs`; source check for `cfg(target_arch)` / `std::simd` / `wide` / `pulp`; crate-root `#![deny(unsafe_code)]` at `crates/ash-backend/src/lib.rs:123` with `#![allow(unsafe_code)]` confined to `crates/ash-backend/src/raw.rs:14`; benchmark command and recorded timings only when a kernel rewrite is proposed (later slice).
Links: `.tmp/intercom/PLAN-vectorware-cuda-rust-patterns-2026-12-24.md` §Deliverables, §Audit findings, §Recommended first slice; VectorWare "Beating optimized CUDA by 18% with ordinary Rust" (2026-12-23).
Resources: CPU-only measurement host; no model file, Vulkan device, download, or new dependency.

## Scope

Audit the CPU-side scalar hot loops and portable-SIMD opportunities in the
`crates/ash-backend` hot kernels named by the plan: `compute.rs`, `matmul.rs`,
`attention.rs`, `dequant_q8_0.rs`, `conv2d.rs` (plus `conv_transpose.rs` /
`convrot.rs` if the same scalar pattern is found). The plan's grep found no
`portable_simd` / `std::simd` / `wide::` / `pulp::` and no `cfg(target_arch)`
sites in `crates/ash-backend/src` on base `5618e3b1`, and `unsafe` is confined
to `raw.rs`.

This first slice is audit-only. `std::simd` is nightly-gated
(`portable_simd` feature), so no code may land in this slice. No dependency
(`wide`, `pulp`, `rayon`, or another) may be added without a separate decision.

## Change

1. Produce an audit report listing, per hot-kernel file, every scalar loop /
   GEMV / dequant / attention / conv site that could map to portable SIMD,
   with file:line anchors, loop shape and data layout (strided vs contiguous
   reads).
2. Confirm the unsafe discipline: `#![deny(unsafe_code)]` at
   `crates/ash-backend/src/lib.rs:123`, `#![allow(unsafe_code)]` only in
   `crates/ash-backend/src/raw.rs:14` (the FFI boundary), and no `unsafe`
   elsewhere in `crates/ash-backend/src`. Record the exact current anchors.
3. Identify the measurement seam for a before/after benchmark on a CPU
   fallback path; record how timings will be captured before any rewrite.
4. List dependency and toolchain constraints explicitly: `std::simd` requires
   nightly, and adopting `wide` / `pulp` / `rayon` needs its own decision.
   Recommend (do not implement) a candidate first kernel only after
   measurement.

## Acceptance criteria

- [ ] Audit report inventories CPU-specific intrinsic and scalar-loop sites in `crates/ash-backend` hot kernels (`compute.rs`, `matmul.rs`, `attention.rs`, `dequant_q8_0.rs`, `conv2d.rs`) with file:line anchors and loop/data-layout notes.
- [ ] Unsafe-outside-`raw.rs` discipline confirmed: `#![deny(unsafe_code)]` at `crates/ash-backend/src/lib.rs:123` and `#![allow(unsafe_code)]` confined to `crates/ash-backend/src/raw.rs:14`; no other `unsafe` sites in `crates/ash-backend/src`.
- [ ] A measured CPU benchmark exists (command + baseline timing) before any kernel rewrite is proposed; no rewrite lands without that baseline.
- [ ] Explicitly recorded: `std::simd` is nightly-gated so this first slice lands no code, and no dependency (`wide` / `pulp` / `rayon` or other) is added without a separate decision.

## Out of scope

- No product code changes, no new dependency or Cargo feature, no kernel rewrite.
- No generated `.plan/` artifacts, no git issue binding, no new epic.
- No GPU/Vulkan kernel changes and no model download.
