# TASK: Finalize feat/llamacpp-vulkan-perf and run spec-decode acceptance

<!-- markdownlint-disable MD013 -->

Status: proposed
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: `feat/llamacpp-vulkan-perf` was finalized on master at `c6c76a77` (spill contract resolved in `b898ed0` and landed); speculative decoding is still to be accepted or rejected on measured numbers per the evidence doc §4 — acceptance rate, mean accepted run length, and wall-clock on one fixed prompt set — with ON-vs-OFF exactness as a hard gate; the measurement remains pending on an operator GPU with a local MTP-head GGUF; no new code unless acceptance fails.
Verification: `cargo test --locked -p honkbox-llm-worker`, `bun run bench:llm:ceiling`, `bunx markdownlint-cli2` on the acceptance note
Links: `.tmp/research/llamacpp-remaining-surfaces-2026-12-03.md` §1 R8, `.tmp/research/llm-speculative-decoding-evidence-2026-11-26.md` §4, `TASK-llm-speculative-model-draft.md`, `TASK-llm-bench-harness.md`
Resources: operator GPU plus a local GGUF with an MTP head (discover with `honkbox models show`); no CI model bytes

## Finalization recorded 2026-12-03

- **[FACT]** `feat/llamacpp-vulkan-perf` was finalized onto `master` at
  `c6c76a77` (23 commits); evidence
  `.tmp/intercom/FIXED-llamacpp-vulkan-perf-2026-12-03.md`. Finalization is
  done, not remaining work.
- **[FACT]** The explicit lossy `DropOldest` / `drop_oldest` contract with
  `generation_reserve` is on master in `crates/llm-worker/src/kv_spill.rs`.
- **[FACT]** The three spec-decode numbers (acceptance rate, mean accepted run
  length, wall-clock on the fixed prompt set) and the ON-vs-OFF exactness
  measurement remain pending on the operator GPU with a local MTP-head GGUF;
  no acceptance or speedup claim is made yet.

## Change

- Finalization is recorded above, not pending: spec decode, KV widening, the bench harness, and the drop-oldest contract all landed with the perf branch. This ticket no longer carries finalization work or a code change of its own.
- Then run the acceptance method from the evidence doc §4 on the operator device, per slug, on one fixed prompt set (code-like, repetitive-chat, high-entropy prose): acceptance rate AND mean accepted run length AND wall-clock — acceptance alone is gameable by short drafts.
- Deterministic gate: speculative ON vs OFF with the same seed must yield identical tokens. Any mismatch fails the run regardless of speedup.
- Memory check: peak bytes with the draft loaded versus `vram_budget_bytes`, since draft plus target residency must be admitted jointly.
- No new code unless acceptance fails. EAGLE/Medusa heads stay deferred under the named re-entry condition (a served target family with published support plus a measured acceptance).

## Acceptance criteria

- [ ] The perf branch is finalized and its acceptance note records the three numbers per prompt class, the ON-vs-OFF exactness result, and the model/seed used.
- [ ] A failed acceptance is reported as a negative result with the numbers; the feature stays default-off and no speedup claim is made from a failed run.
- [ ] No speculative-decoding code is added or changed by this ticket unless the acceptance itself fails.

[UNKNOWN] The measured acceptance on the operator device — unknown until the run; the ticket reports whatever is measured, not a target.
