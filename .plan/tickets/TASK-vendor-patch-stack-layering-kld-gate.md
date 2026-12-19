# TASK: Layered vendor patch stack + per-patch KLD gate

Status: done
Priority: P1
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: `vendor_patches/README.md` + `vendor.manifest.toml` comments define layered naming F0 ABI → F1 plumbing → F2 kernels → F3 graph/fusion → F4 policy; every future llama.cpp patch carries a layer in its header, a provenance line, and passes the four-step gate (sync dry-run → Vulkan+lavapipe build → prefill-logit KLD vs unpatched build on a pinned tiny GGUF → ceiling-harness t/s before/after) plus a NOTICE entry. No change to `scripts/vendor-patches.ts` tooling unless a gate step proves one needed.
Verification: `bun scripts/vendor-patches.ts sync --dry-run`, one lavapipe build, KLD + t/s runs from `TASK-llm-bench-harness.md`; documentation-only diff otherwise
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §3.4, §1 row 7
Resources: operator axis 1, process half; depends on `TASK-llm-bench-harness.md` for the logits/KLD input; KLD threshold set from measured stock-vs-stock noise on lavapipe (rdna-boosts' threshold is UNVERIFIED)

## Change

- Adapt the rdna-boosts block model (research §3.4): one patch = one
  revertible unit, named `<family><seq>-<slug>.patch`; layers: **F0** ABI
  (op ids, type enums, push-constant layouts, shim entry points) → **F1**
  plumbing (build flags, buffer types, cache wiring, wrapper builders) →
  **F2** kernels (`.comp` + `vulkan-shaders-gen.cpp` variants) → **F3**
  graph/fusion → **F4** scheduler/policy (prefer own-side). A patch may
  depend only on lower layers.
- Per-patch gate order: `sync --dry-run` converges → Vulkan + lavapipe build
  (CI already has a lavapipe smoke, `AGENTS.md:97`) → prefill-logit KLD
  against the unpatched build on the pinned tiny GGUF, same prompt, greedy →
  t/s before/after on the step-1 harness → provenance header on every added
  shader + NOTICE entry.
- Move-the-base flow documented: bump rev → `rm -rf vendor/` + sync →
  regenerate drifted patches lowest layer first.
- Current stack is one llama.cpp patch (`1000-…`, a `build.rs` link
  directive, zero C++ change — research §3.1); classify it F1.

## Acceptance criteria

- [x] README documents layers, gate, provenance, move-the-base (lowest-layer-first regeneration added).
- [ ] First patch that lands after this ticket demonstrates the full gate end to end — the KLD gate step HAS executed against a real model 2026-12-03 (a locally available Qwen3.5-9B Q4_K_M GGUF, RX 7900 XTX; f16 determinism KLD 0.000000, quantized-KV types all PASS); the t/s gate step measurement is not yet run; the tooling (`honkbox logits` from 6bcf039 + `bun run bench:llm:kld`) is in place.
- [x] No `vendor-patches.ts` code change in this ticket.

Deferred 2026-12-19: the KLD gate executed 2026-12-03, but end-to-end demonstration by a later patch remains (dependent patch).

## Outcome

**Process half landed (documentation + gate tooling).**

- `vendor_patches/README.md`: F0 ABI → F1 plumbing → F2 kernels → F3 graph/fusion → F4 policy layer convention, `<family><seq>-<slug>.patch` naming, per-patch header template (`Layer:` / `Upstream-PR:` / `Provenance:` / `KLD:`), the four-step gate (sync --dry-run → Vulkan+lavapipe build → `bench:llm:kld` KLD vs unpatched on the pinned tiny GGUF, greedy → ceiling-harness t/s + provenance/NOTICE), and lowest-layer-first move-the-base.
- `vendor.manifest.toml`: `1000-llama-cpp-sys-4-vendor-hash-link.patch` annotated **F1** (build.rs link directive, zero C++ change); the patch file itself now carries the full header with KLD `n/a` (link-time only).
- `scripts/llm-bench/kld.ts` (new): KLD gate over two `honkbox logits` dumps. Remainder model documented in-file: the dump is top-k only, so per step the union of both sides' top-k ids is compared; ids missing from a side get that side's LOWEST known logit (an upper bound on their mass); both sides softmax over the same union; `covered` = 1 − substituted-mass per side; **fail-closed** when either side's covered mass < `--min-covered` (default 0.95) even at KLD 0. `--max-kld` default 0.05, documented **provisional** until stock-vs-stock noise is measured on lavapipe. Exit 1 on any failure; `--step N` compares a single step. `bun run bench:llm:kld` added to package.json.
- `scripts/llm-bench/kld.test.ts` (new): deterministic in-test-fixture cases (identical dumps → exactly 0; disjoint top-k → finite KLD with covered < 0.95 fail-closed; token swap → --max-kld failure; prompt-hash/step-count mismatches → named failures). `bun test --isolate scripts/llm-bench` → 24 pass / 0 fail; `bunx tsc --noEmit`, `bunx oxlint scripts`, `bunx dprint check` all green; no `vendor-patches.ts` change.

**A GGUF model IS available locally (discover with `honkbox models show`) and the KLD gate HAS been run on a real model** (2026-12-03, a local Qwen3.5-9B Q4_K_M GGUF, RX 7900 XTX RADV NAVI31: f16-vs-f16 determinism KLD 0.000000; bf16/q8_0/iq4_nl/q4_0 vs f16 all PASS, see `.tmp/intercom/FIXED-llamacpp-vulkan-perf-2026-12-03.md`); `--max-kld 0.05` remains provisional until stock-vs-stock noise on lavapipe is measured (research §3.4 item 3).