# TASK: Shared Qwen3.5 `tokens -> [T,D]` prefill for image conditioners

Status: in progress (2026-12-16 re-check: shared prefill producer live in `llm/qwen35.rs` as CPU `prefill` (:1227) and GPU `prefill_gpu` (:1238) twins, consumed by `moss_pipeline.rs:136` via `moss_conditioning::condition_with_qwen_prefill` (:319), GPU twin parity-tested at `llm/qwen35/tests.rs:1087`; pinned operator weights/reference and real Base/SFT gate remain)
Priority: P1
Epic: epic-llm-expansion
Owner: ash-modern-model-path (user authorized LLM work in this worktree)
Acceptance: one Qwen3.5+ prefill backend returns final-RMSNorm hidden rows
`[T,4096]` with causal+padding mask from caller-supplied tokenizer/template and
weights; 4096-token bound fails closed; no LM head, sampling, vision tower, or
cross-request KV/recurrent-state reuse. MOSS consumes the result through the
existing `moss_conditioning::condition` seam without a second Qwen runtime,
GGUF reader, tokenizer, cache or residency mechanism.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm
qwen35_prefill`, `cargo test --locked -p honkbox-ash-backend --features
ash-llm,ash-compute moss_conditioning`, opt-in real hidden-state fixture with
operator-supplied Qwen weights; no download or bundled artifact.
Links: `.tmp/research/ash-moss-image-implementation-candidate-2026-11-25.md`
§8, `:140-144`; `.tmp/research/ash-family-implementation-index-2026-11-25.md`;
`.plan/tickets/FEAT-ash-moss-image-family.md`.

## Boundary

The Ash modern-model-path lane already landed MOSS-only template/token binding,
conditioned flow composition, VAE contract and real manifest/device preflight.
On 2026-11-28 the user authorized `llm` implementation in this same worktree, so
the shared producer is now owned here. No fake hidden states, stub provider, LM
head, sampler, vision tower or availability flag may be added to fake progress.

## Downstream gate

Real MOSS Base/SFT generation stays explicitly unmeasured until this prefill
lands. `moss_real` currently proves only manifest admission, exclusive lease
and headless device selection; it must not be read as a generation result.

## Progress 2026-11-28

`bccc84d` landed `llm/qwen35.rs`: portable Gated DeltaNet prefill and gated,
grouped-query, causal attention over caller-normalized rows. Geometry and weight
shapes validate before allocation; padding rows do not update recurrent state;
all states and buffers stay caller-owned. No tokenizer, checkpoint, device, KV
cache, sampler or availability flag was added. Verification: 4/4 local `qwen35`
tests (finite rows/states, GDN causality, mask blocks padding, shape refusal),
fmt clean, clippy zero findings in the changed file, `bun run size` clean.

`566727e` added `Qwen35DenseWeights` and `prefill`: caller-supplied token IDs and
mask, embedding gather, four-block GDN×3/attention×1 motif with SwiGLU FFN, two
residuals per block and final RMSNorm. Shape, vocabulary, branch-exclusivity and
max-token checks fail closed. No LM head, sampler, checkpoint or device state.
Verification: 8/8 `qwen35` tests, fmt clean, clippy zero findings in the changed
file, `bun run size` clean.

`1398eb4` added `moss_conditioning::condition_with_qwen_prefill`: the same
template/`bind_encoded` seam now accepts owned rows from the shared Qwen
prefill, with geometry/spec agreement checked before tokenization. Existing
`condition` keeps borrowed rows and its validation order. `MossConditioning`
uses `Cow<[f32]>`; `moss_flow` consumes it unchanged. Verification: 10/10
`moss_conditioning` + `moss_conditioned_flow` tests with `ash-compute,ash-llm`,
fmt clean, clippy zero findings in changed files, size clean. Worktree rebased
onto `master` before this slice.

`5095e79` added `MossConditioningSpec::from_manifest`: real text width now comes
from an admitted `MossManifest` and must equal 4096; the 4096-token ceiling stays
fixed and wrong widths fail closed. The opt-in `moss_real` preflight binds it
before lease/device work. Verification: 7 passed + 1 ignored across
`moss_conditioning` + `moss_real`, fmt clean, clippy zero findings in changed
files, size clean.

`fb93ce9` added ignored `tests/qwen35_real.rs`: operator-supplied JSON fixture
(geometry, weights, token IDs, expected hidden rows) with optional SHA-256 pin;
no download, bundle or guessed geometry. It runs the shared prefill and compares
final-normed rows under a fixture-declared tolerance. Verification: 0 passed +
1 ignored (compiles clean), fmt clean, clippy zero findings in changed file, size
clean.

`43976d2` added `MossConditioning::project_hidden`: caller-supplied
`[text_width, width]` projection maps final-normed 4096-wide rows into the flow
model width, with shape/finite checks and padding rows preserved. No projection
is synthesized. Verification: 8/8 `moss_conditioning` tests, fmt clean, clippy
zero findings in changed file. `93fdcbe` added `MossSdPipeline`, a synthetic
`SdPipeline` adapter validating manifest geometry, Qwen geometry, projection
shape and caller-supplied weights before generation. Remaining: pinned operator
weights/reference and the real Base/SFT gate.

## Progress 2026-12-16

Re-checked in `tree/feat-ash-vulkan-codegen-2026-12-16` @ `63ddd768`:
`Qwen35DenseWeights::prefill` (`llm/qwen35.rs:1227`) and its GPU twin
`prefill_gpu` (:1238) exist, and the MOSS path consumes the shared producer
(`moss_conditioning.rs:319` -> `moss_pipeline.rs:136`). The GPU twin has a
CPU-oracle parity test (`llm/qwen35/tests.rs:1087`). No pinned operator
weights/reference and no real Base/SFT generation were run; those remain open.


git issue: be7c936
