# TASK: Qwen-Image-2.1 DiT block on shared substrate

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one synthetic Qwen-Image-2.1 transformer block is expressed through the existing shared DiT substrate (modulation and six-vector projection from `dit/block.rs`, no third modulation helper), matches an independent CPU f64 reference with zero/identity controls and named shape failures; no VAE, encoder, full generation, real weights, Vulkan device or route is involved.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-qwen-image21-dit-block.md`; implementation wave (not run here): `cargo test --locked -p honkbox-ash-backend --features ash-compute qwen_image21_dit_block` [INFERENCE: test filter name is a proposal].
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/qwen-image21-remaining-gaps-2026-12-04.md` §"sd.cpp topology"; `.tmp/research/ash-qkm-gaps-stage2-2026-12-04.md` §1.1; `crates/ash-backend/src/dit/block.rs:125,312-315`; `crates/ash-backend/src/krea2/block.rs:21`; `crates/ash-backend/src/moss_gpu.rs:15`; `vendor/diffusion-rs/sys/stable-diffusion.cpp/src/model/diffusion/qwen_image_2_1.hpp:185-245`.
Resources: deterministic synthetic f32/f64 fixtures in a unique `mktemp -d "$PWD/.tmp/qwen-image21-dit.XXXXXX"` directory; no checkpoint, download, GPU, lease, port or database in this cycle.

## Scope

Build the family-specific block only, on the already-landed `dit/block.rs`
modulation and `[W,6W]` projection path. Research names `img_norm1/2`,
`img_mlp` with `gate_up/proj/gate_layer/out`, `modulation.1` mapping hidden to
4×hidden, `norm_out`, `proj_out` (hidden to 64), `QwenImageAttention`,
`time_text_embed.timestep_embedder` and `img_in`. `[UNKNOWN]` layer count is
inferred from weight names, not a constant here.

## Dedupe

`TASK-ash-flow-dit-substrate.md` owns the generic single-stream S7 block;
`TASK-ash-qwen-image21-attention-proof.md` owns segment attention and prefix KV
reuse. This ticket is the Qwen-specific consumer block and does not reopen
either seam. No claiming of the shared substrate's status is made here.

## Non-goals

No encoder choice, VAE decode, scheduler constants, license gate, `generate`,
device parity, real checkpoint or network.

Deferred; no Ash full-backend build in this cycle.

git issue: aa25f56
