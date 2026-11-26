# TASK: Harden Qwen-Image-2.1 admission and prefix failure paths

Status: done (2026-11-26; feat/ash-modern-model-path)
Priority: P2
Epic: epic-ash-native-families
Owner: ash-modern-model-path-2026-11-26
Acceptance: a curated Qwen-Image-2.1 commercial-terms record fails closed in the
default commercial mode before loader, residency lease, bundle write or Vulkan
device work; missing record, unsupported conditioning and malformed declaration
return the existing named 412; corrupt, partial and allocation-failed prefix
state has explicit fallback tests. No generation, real weights or HTTP surface.
Delivered: `catalog.json` carries the Qwen Research License row with the upstream
LICENSE URL; `qwen_image21_admission.rs` is a pure explicit-family seam with
named refusals and auditable separate-license evidence; the prefix cache now
guards truncated state and has a deterministic capacity-failure proxy.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute
--lib qwen_image21` — 3 passed; shipped
`cargo test --locked -p honkbox-server --no-default-features --test
qwen_image21_license` — 14 passed after switching to `salvo::http::StatusCode`
and supplying the test-local `enforce` field. `admit()` now forces
`enforce = true`, so territory and gated policy applies under the shipped
default; those tests use `enforce: false` to prove it. `cargo fmt --all --
--check` clean. `bun run lint:rs` is deferred for unrelated workspace debt.
Links: `TASK-ash-qwen-image21-attention-proof.md`;
`.tmp/research/ash-qwen-image21-implementation-candidate-2026-11-25.md` §6;
`.tmp/research/ash-modern-model-path-2026-11-26.md` §4;
`crates/server/src/license_gate.rs`; `crates/server/src/config.rs`;
`crates/server/src/qwen_image21_admission.rs`;
`crates/server/tests/qwen_image21_license.rs`;
`crates/ash-backend/src/qwen_image21.rs`.
Resources: in-memory fixtures only; no temp paths, residency global, device,
port, database, model download or shared cache. The throwaway compile harness
lived under gitignored `.tmp/` and was removed after the run.

## Scope

Split from `TASK-ash-qwen-image21-attention-proof.md` after its CPU attention and
prefix-reuse slice landed. Two acceptance items remain:

1. Family admission: no curated record or commercial deployment with no auditable
   separate-license evidence must fail closed before any loader/admission/device
   counter changes. Never infer family identity from a filename.
2. Prefix failure paths: corrupt checksum, truncated/partial state and allocation
   failure must miss and force complete uncached execution. Two layers must never
   alias.

## Non-goals

Qwen generation, device proof, tokenizer/VAE/encoder work, new license system,
new routes/DTOs, bundled weights or a Krea/H3/LTX admission claim.


git issue: 0c88f89
