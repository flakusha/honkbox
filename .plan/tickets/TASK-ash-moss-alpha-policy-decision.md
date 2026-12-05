# TASK: Decide MOSS padded-alpha claim policy

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one recorded decision chooses (a) rename the MOSS output claim to deterministic RGB-in-RGBA8 and close the padded-alpha gap honestly, or (b) cite a real alpha source with a reference path before any alpha-fidelity claim; the decision names the evidence lines for the constant-opaque alpha and the 3-channel VAE contract. No code, decode change or real gate is run.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-moss-alpha-policy-decision.md`; no cargo command is claimed because no code is added.
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/ash-qkm-gaps-stage2-2026-12-04.md` §3; `.tmp/research/moss-image-doc-gaps-2026-12-04.md`; `crates/ash-backend/src/sd.rs:400-420`; `crates/ash-backend/src/moss_pipeline/tests.rs:187-202`; `crates/ash-backend/src/vae_family.rs:469-478`; `crates/ash-backend/src/moss_vae.rs:30-37`; `.plan/tickets/FEAT-ash-moss-image-family.md`.
Resources: none; decision-only, with no fixture, port, database, GPU, weights, network or build in this cycle.

## Evidence

The `rgba()` helper requires exactly `3*plane` decoder floats and writes
`out[i*4+3] = 255` unconditionally (`sd.rs:400-420`). The MOSS pipeline test
asserts a 32×32×4 buffer and determinism (`moss_pipeline/tests.rs:187-202`), and
`FLUX2_SMALL` pins `image_channels: 3`, `output_order: "RGB"`
(`vae_family.rs:469-478`). Therefore the buffer-shape claim holds but alpha
fidelity is constant by construction. `[UNKNOWN]` whether MOSS needs real alpha
at all; no source exists in-tree.

## Dedupe

`FEAT-ash-moss-image-family.md` is in progress and already owns the opt-in real
Base/SFT gate, manifest/SHA/license/lease prerequisites and evidence path. This
ticket only decides the alpha vocabulary; it does not reopen that gate or claim
its result.

Deferred; no Ash full-backend build in this cycle.

git issue: aba8f3d
