# TASK: Ash LLM model-fixture policy

Status: done
Priority: P2
Epic: epic-ash-llm-e2e
Owner: finalize-ash-e2e
Acceptance: documented fixture matrix — which GGUF fits the Ash qwen35 gate; a tiny GGUF only helps if it is Qwen3.5-architecture-shaped (a generic tiny GGUF will not load into the hybrid kernels); the honest fixture today is the Q4_K_M Qwen3.5-9B user artifact behind `HONKBOX_ASH_QWEN35_MODEL`; Q8_0/F32 vs Q4_K_M needs stated (only Q8_0 dequant is real today); no CI downloads, opt-in only. Research action A6.
Verification: docs review; `bun run audit:ash-provenance`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §3 A6, §4 row 6; `crates/registry/src/lib.rs` (scan-based `llm:<path>.gguf` registry, no baked slugs); `FEAT-ash-qwen35-dense.md` (verification block with the 9B fixture manifest); `TASK-ash-gguf-reader.md`, `TASK-ash-gguf-q8_0-dequant.md`; `FEAT-ash-llm-decode-e2e.md`; `TASK-ash-llm-kld-parity.md`; `TASK-ash-llm-token-agreement.md`; `TASK-ash-llm-bench-soak.md`
Resources: no CI downloads; GPU opt-in `--include-ignored`; fixture chosen by running `honkbox models show` to pick a local GGUF (`HONKBOX_ASH_QWEN35_MODEL` overrides with a path/slug); lavapipe only for synthetic tests. A local Qwen3.5-9B Q4_K_M GGUF is available; a tiny Qwen3.5-shaped GGUF is still unverified.

## Change

- Document the fixture matrix in the ticket/docs the parity and decode tests reference: artifact shape requirement (Qwen3.5 hybrid), quantization constraints, provenance/digest/license requirements, and the env-var contract.

## Acceptance criteria

- [x] Fixture matrix documented and referenced by the decode/parity tickets.
- [x] `bun run audit:ash-provenance` stays green for the declared fixtures.
- [x] CI downloads nothing; all model access opt-in behind env vars.

## Fixture matrix

Rules for every Ash LLM fixture. Model identity is always family + size + quant;
file names, repository slugs and digest-bearing paths never enter the repo.

| Class | Artifact | Dtypes | Fits the Ash `qwen35` loader today | Used by |
| --- | --- | --- | --- | --- |
| Synthetic bundle | generated in-test `qwen35` GGUF (hidden 8, 2 heads, 3:1 rhythm) with an embedded Unigram tokenizer bundle | F32 | yes — end-to-end (`complete`, stream, cancel, `logits_topk`) | `crates/ash-backend/tests/ash_llm_pipeline.rs` (CI, lavapipe/CPU) |
| Real dense Qwen3.5 | Qwen3.5-9B Q4_K_M (operator artifact, `HONKBOX_ASH_QWEN35_MODEL`) | Q4_K, Q5_K, Q6_K (`output`, every `ffn_down`), F32 norms | no — Q6_K decode is missing, the GDN reference cannot express `ssm_a`/`ssm_dt.bias`/`ssm_norm`, the tokenizer is `gpt2` BPE in GGUF arrays, and f32 weights (~38 GB) exceed 24 GB VRAM | opt-in only, once `FEAT-ash-llm-decode-e2e.md` blockers 1–4 land |
| Q8_0 / F32 Qwen3.5 | would clear the dequant blocker (`decode_gguf_tensor` admits F32/F16/BF16/Q8_0/Q4_K) | Q8_0 / F32 | dequant only; operator, tokenizer and kernel blockers remain | none local |
| Tiny generic GGUF (e.g. `stories260K` class, Llama architecture) | — | — | never: the hybrid kernels are Qwen3.5-shaped; the loader rejects `general.architecture != "qwen35"` by name | nothing |

Quantization constraints: the shared decoder covers F32, F16, BF16, Q8_0 and
Q4_K; Q4_K_M is therefore readable, Q6_K is not (`TASK-ash-gguf-dequant.md`).

Provenance: real artifacts are read-only user files discovered with
`honkbox models show`; the opt-in 9B gate of `FEAT-ash-qwen35-dense.md` still
requires its recorded SHA-256/license manifest. Nothing is bundled or downloaded.

Environment contract (all optional, all opt-in):

- `HONKBOX_ASH_QWEN35_MODEL` — real GGUF path/slug for `bun run test:ash:llm:parity`
  and the bench/soak harness; unset means those legs do not run.
- `HONKBOX_BIN` — `honkbox` binary for the parity script (default: `honkbox` on `PATH`).
- `HONKBOX_LLM_PARITY_PROMPT` — parity prompt file (default: `scripts/llm-bench/kld-prompt.txt`).
- `GGML_VK_VISIBLE_DEVICES=<index>` — pin one GPU for a measurement.
- `HONKBOX_ASH_QWEN35_FIXTURE` / `_FIXTURE_SHA256`, `HONKBOX_ASH_TEST_DEVICE` —
  the existing hidden-state and named-device proofs, unchanged.

Tokenizer bundles: a synthetic GGUF carries `honkbox.ash.tokenizer` (Unigram
asset JSON) and `honkbox.ash.tokenizer_metadata`; a real GGUF has no such keys
and the loader names their absence instead of guessing a vocabulary.

## Outcome

2026-12-03: matrix recorded above; `FEAT-ash-llm-decode-e2e.md`,
`TASK-ash-llm-kld-parity.md`, `TASK-ash-llm-token-agreement.md` and
`TASK-ash-llm-bench-soak.md` link back to it. `honkbox models show` (226
entries) lists exactly one Qwen3.5 text GGUF locally: the 9B Q4_K_M artifact;
no tiny Qwen3.5-shaped GGUF exists on this host. `bun run audit:ash-provenance`
exit 0. The dtype/tensor-role facts come from a read-only header dump of that
artifact (Q4_K ×225, Q5_K ×3, Q6_K ×22, F32 ×177; 427 tensors).

2026-12-11 (e2e-auto-download lane, tree/feat-e2e-auto-download-2026-12-11): the Ash policy above is unchanged — Ash fixtures still never download. A separate server-side e2e helper now exists for the generic (Llama-arch) GGUF slot of the matrix: `crates/server/tests/support/fixture_model.rs` fetches a pinned tiny GGUF through honkbox's own `POST /v1/downloads` path, strictly opt-in via `HONKBOX_E2E_AUTO_DOWNLOAD=1` + `HONKBOX_E2E_DOWNLOAD_MAX_BYTES` (CI never sets either; default stays download-nothing/skip). Verified pinned candidate: `ggml-org/models` `tinyllamas/stories260K.gguf` @ `499bc8821c6b12b4e53c5bffcb21ec206f212d81` (sha256 recorded in the helper table; usable as a generic `llm:` fixture, still NOT qwen35-shaped per the matrix row above).
