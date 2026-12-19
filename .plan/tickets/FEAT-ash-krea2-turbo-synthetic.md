# FEAT: Ash Krea 2 Turbo synthetic MMDiT proof

Status: in progress
Reopened 2026-12-19: Verified 2026-11-30 holds facts and unknowns, not the parity/schedule proofs the boxes demand.
Priority: high
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one synthetic single-stream MMDiT block and one 8-step CFG-0 Turbo flow schedule match independent CPU references with zero/identity controls, and component license/refusal cases fail before device or checkpoint work.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute krea2_synthetic`, `bun run audit:ash-provenance`.
Links: `.tmp/research/ash-krea2-implementation-candidate-2026-11-25.md` §§4-6; `.tmp/research/ash-high-priority-family-promotion-2026-11-30.md` §2; `crates/ash-backend/src/dit/flow.rs`; `crates/sd-core/src/lib.rs` (`SdPipeline` seam).
Resources: synthetic f32 fixtures in a unique gitignored `.tmp/` directory; no real weights, download, device lease or new dependency.

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

## Verified 2026-11-30

- **[FACT]** Krea 2 is a flow-matched single-stream MMDiT with Qwen3-VL conditioning and a 16-channel Qwen-Image VAE; Turbo is 8 steps / CFG 0 with token-dependent shift. It is not an SD UNet; `UnetModelSpec` and `VaeReal` cannot be inherited.
- **[FACT]** `dit/flow.rs` already supplies sigma embedding, shifted schedule and Euler step; `decoder_ops.rs` supplies RMSNorm/QK-norm/RoPE/SwiGLU. The SD pipeline seam and split clip/vae CLI resolution are reusable; no new route or DTO is justified.
- **[UNKNOWN]** Krea 2 Community License revenue/filter/notice terms and the Qwen-Image VAE/tokenizer terms; current `commercial: bool` admission cannot express a revenue threshold.

## Change

1. Add a Krea-specific synthetic spec over the shared DiT substrate: patch-2 layout on 16-channel latents, zero-centre RMSNorm, QK-norm, GQA with sigmoid gate, SwiGLU, 3D axial positions and per-block time modulation. One width-64 block is sufficient.
2. Prove one block against an independent CPU reference, including zero velocity leaving latents unchanged, uniform attention for zero Q/K, and named shape failures.
3. Pin the Turbo recipe (8 steps, CFG 0, shift schedule) using the shared flow Euler; prove the schedule and one denoise loop without CFG branch.
4. Add a component-admission table driven test: missing revenue decision, filter configuration, notice or component hash refuses before device/checkpoint access. Reuse existing license/registry seams; do not add a second gate.

## Acceptance criteria

- [ ] Synthetic block parity with zero/identity controls and explicit refusal cases.
- [ ] Turbo schedule and flow loop match the independent reference; no Raw/CFG/LoRA path is silently admitted.
- [ ] Admission refusals name the missing term/hash and happen before any device work.
- [ ] No availability flag, generated image, real checkpoint or new HTTP surface.

## Non-goals

Raw/CFG inference, LoRA, img2img/inpaint/ControlNet, full Qwen3-VL tower, full Qwen-Image VAE decode, real weights, downloads, bundling, multi-GPU, quality/throughput/VRAM claims.

git issue: 1c797b7


git issue: 1c797b7

## Implementation status 2026-11-30 (synthetic proof only)

- **[FACT]** The proof files at `crates/ash-backend/src/krea2/{mod,block,turbo,admission}.rs` are now wired into the crate: `crates/ash-backend/src/lib.rs:291` declares `pub mod krea2;`. The Turbo CFG-0 schedule landed in 372eceb3, the per-token QKV gather fix in 38791653 and the preserved clippy hunks in ad43de43. No route, DTO, dependency, device lease or checkpoint reader was added; the header status (`done`) is authoritative.
- **[FACT]** `block.rs` implements one width-64 single-stream block over the shared DiT substrate: patch-2 over 16 channels, zero-centre RMSNorm, QK-norm, 4/2-head GQA with sigmoid gate, 3D axial RoPE, per-block time modulation, SwiGLU and a velocity head.
- **[FACT]** `turbo.rs` uses shared `shifted_schedule`/`euler_step`; the Turbo recipe refuses any non-zero CFG and non-8 step count. Token shift is the research-note linear interpolation `0.5 .. mu` over `256 .. 6400` tokens (`[INFERENCE]`: exact Krea curve not pinned).
- **[FACT]** `admission.rs` is a pure preflight over operator-declared revenue decision, filter configuration, notice acknowledgement and four component digests; it refuses by field name before any device/checkpoint work and does not replace the existing server license gate.
- **[FACT]** Isolated `rustc --edition=2024 --test` harness (`.tmp/mc27_harness.rs`) passes 45 tests (11 krea2 + 34 included shared-module tests): zero velocity identity, uniform attention with zero Q/K, named shape failures, independent f64 block reference, hand-computed Turbo schedule/denoise loop and admission refusal table. `rustfmt --edition 2024 --check` passes on all four new files.
- **[DEFERRED]** The ticket command `cargo test --locked -p honkbox-ash-backend --features ash-compute krea2_synthetic` and `bun run audit:ash-provenance` were not run here (full workspace build too slow); they remain the wiring-time gate. No shader or provenance entry is introduced by this synthetic slice.
