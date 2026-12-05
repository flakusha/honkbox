# FEAT: Anima LoRA key map with real-header precondition

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one proposed loader/key-map/apply seam for Anima edit LoRAs records a hard precondition that no mapping table is final until one real community Anima edit LoRA header is inspected offline; the provisional suffix rows are labelled `[UNKNOWN]`/`INFERENCE`; the acceptance plan compares first-step epsilon and then final pixels against sd.cpp for the same base, LoRA and strength. No loader, delta application, header dump or parity run is executed by the filing pass.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/FEAT-ash-anima-lora-key-map.md`; implementation wave (not run here): `cargo test --locked -p honkbox-ash-backend --features ash-compute anima_lora_key_map` [INFERENCE: test filter name is a proposal]. The opt-in header precondition uses the offline dump command in `.tmp/research/ash-anima-lora-header-2026-12-04.md` §2 against a user-supplied file only.
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/ash-anima-lora-header-2026-12-04.md` §§2-5; `.tmp/research/ash-lora-implementation-2026-12-04.md` §"Ash recommendation"; `.tmp/research/ash-native-proofs-2026-12-04.md`; `crates/ash-backend/src/sd.rs:212-233`; `crates/sd-core/src/lib.rs:301-307`; `vendor/diffusion-rs/sys/stable-diffusion.cpp/src/model/adapter/lora.hpp:62-85,221-234,1676-1733`; `vendor/diffusion-rs/sys/stable-diffusion.cpp/src/model_manager.cpp:643-733`.
Resources: no local LoRA, base checkpoint, network or GPU in this cycle; future work uses a user-supplied read-only header under a unique `mktemp -d "$PWD/.tmp/ash-anima-lora.XXXXXX"` directory with recorded SHA-256 and license.

## Scope

One seam: an `ash-backend/src/lora*` module that loads a LoRA header, folds
suffixes, applies deltas per family and can be tested against the sd.cpp
reference. `AshSdPipeline` currently rejects `loras` (`sd.rs:212-233`); the
existing `LoraRef` carries path and strength only (`sd-core/src/lib.rs:301-307`),
so trigger words are out of scope.

## Provisional facts

- sd.cpp ensures a `net.` prefix only; Anima has no qkv fusion and both
  `output_proj` and `o_proj` leaf spellings occur
  (`ash-anima-lora-header-2026-12-04.md` §3).
- `[UNKNOWN]` rank, alpha, `baked_scale`, Kohya vs Diffusers suffix spelling and
  whether trainer keys match the base header at all. No unmatched-key claim is
  allowed before the real-header dump.
- `INFERENCE`: parity plan compares first-step epsilon before final pixels,
  following the order in §5 of the source doc; no tolerance value is pinned.

## Non-goals

No Control-LoRA or expanded input projection, no Anima forward or VAE bind, no
new dependency, no second LoRA runtime, no model download or header invention.

Deferred; no Ash full-backend build in this cycle. This ticket records the
precondition and parity plan only.

git issue: fac1176
