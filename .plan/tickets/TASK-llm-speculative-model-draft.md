# TASK: Model-based speculative draft-verify for LLM worker

Status: in progress
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: wire the wrapper `MtpSession`/`Eagle3Session` (MTP/EAGLE3/DFLASH) into `crates/llm-worker/src/backend.rs` behind a default-off knob, draft ctx `LlamaContextType::Mtp`, adaptive draft depth controller; ngram-mod spike stays the draftless path; measured acceptance rate + t/s on the step-1 harness before any default-on claim; verify-batch behavior exercised through `crates/server` batching.
Verification: `cargo test --locked -p honkbox-llm-worker`, `bun run test:server`, `bun run lint:rs`
Links: `.tmp/research/llamacpp-forks-vulkan-approach-2026-12-02.md` §1 row 4, §3.1 (speculative row, wrapper reachability), §3.3 tier 2 · shim, §4 O-5, §5 item 15; `TASK-llm-speculative-decoding-spike.md`
Resources: `mtp::MtpSession` with `MtpSessionConfig { n_draft_max, n_min, p_min, spec_type: MTP / EAGLE3 / DFLASH }` and `eagle::Eagle3Session` (research §3.1); crate `mtp_shim` patches 0003–0005; Vulkan verify-path performance depends on upstream `2f94007cc` #30190 + `8f24c2288` #32097, both post-0.12.0

## Change

- Update of the existing proposed ticket: the wrapper (not a hand-rolled
  `SpeculativeLlm` over two pipelines) already ships `MtpSession`/
  `Eagle3Session` — wiring replaces the white-room wrapper plan; keep this
  ticket, do not duplicate.
- Draft context via `LlamaContextType::Mtp` / `with_load_mtp`;
  `MtpSessionConfig` is fixed at `new_with_config`, so per-step adaptive
  `n_draft_max` needs a session re-create or an mtp_shim setter (F0/F1
  layer patch per `TASK-vendor-patch-stack-layering-kld-gate.md`, research
  §3.3 tier 2 · shim, §4 O-5).
- Adaptive depth controller (Avalon +5.2% vs fixed 2-draft; rdna-boosts 0013;
  sybil depth sweep per concurrency) only after fixed-depth numbers exist.
- Sybil levers: verify rows must use decode-style attention; spec decoding
  can lose on bandwidth-poor devices (M4 6.35 → 3.25 t/s) — the harness
  gate decides enablement, never a default-on flag (research §2.2).
- Verify batching of speculative runs through `crates/server`
  (`salvo_app.rs`, `salvo_routes/`).
- No change to the ngram-mod path (`TASK-llm-speculative-decoding-spike.md`);
  no default-on speculative decoding.

## Acceptance criteria

- [ ] Default off; enabled only with documented measured acceptance on the operator pair.
- [ ] Metrics per speculative run: acceptance rate, mean accepted run length, resample count; no silent fallback to unverified text.
- [ ] Draft-model VRAM accounted in admission (`memory_demand`).

## Outcome

Compiled and gated (cargo check default + no-default-features variants, clippy -D warnings, cargo test llm-worker 48/48 + api-types 31/31 + server --bin honkbox 328/328, codegen:check, tsc, oxlint, dprint all green); acceptance-rate/t/s measurement pending.

Model-based speculative decoding landed behind the default-off
`spec-decode` (worker) / `llm-spec-decode` (server) cargo features:

- `spec_decode.rs` (worker): `SpecType` (mtp|eagle3|dflash),
  `SpecDecodeSettings` (`n_draft_max`, `n_min`, `p_min`, `draft_model`;
  wrapper defaults `n_min = 0`, `p_min = 0.0` after upstream #23269+),
  `SpecDecodeRequest`, `SpecStats` (drafted/accepted counters mirroring the
  ngram `DraftOutcome` fields), and the pure `DraftDepth` adaptive
  controller (raise at acceptance >= 0.6, lower below 0.3, never below 1,
  per-request `max_draft` caps it) with unit tests.
- `LlmOptions::spec_decode` + `ChatRequest::spec_decoding`; the backend
  builds an `MtpSession` (same-GGUF MTP head via `with_load_mtp` +
  `LlamaContextType::Mtp` + `with_n_rs_seq >= n_draft_max`) or an
  `Eagle3Session`/`new_dflash_with_config` over a separately loaded
  `draft_model` GGUF; EAGLE-3/DFlash without a draft GGUF fall back to MTP
  when the model has a head, else run without speculation (documented
  fallback). `Mtp` on a head-less model is a loud load-time refusal. The
  plain loop is untouched (a separate `run_speculative` drives the
  draft-verify path); counters print on the response path.
- Server: `[llm.spec_decode]` (`type`, `n_draft_max` default 4, `n_min`
  default 0, `p_min` default 0.0, `draft_model`) + `HONKBOX_LLM_SPEC_*`
  env overrides (invalid env warns and keeps the file value; out-of-range
  file values are fatal); `features.spec_decoding` admission
  (`enabled` requires compiled AND configured; `max_draft` <= advertised
  `n_draft_max`); `features.spec_decoding = { enabled, max_draft }`
  capability derived from compiled+configured truth; per-request knob
  rides the worker request. DTOs unchanged (the step-4 `features` shape
  already covers it; generated files stay valid).

NOT DONE - measurement: `--features llm-spec-decode` now compiles and passes clippy `-D warnings` cleanly (`SpecSession` error mapping, `build_draft_context` lifetime split, `accept`/`u16` fixes). Local MTP-head GGUFs are available (discover with `honkbox models show`: a 35B-A3B MoE Q4_K_S GGUF with MTP head and a 27B Q4_K_S GGUF with MTP head); acceptance-rate and t/s measurement not yet run — the earlier `gguf_init_from_reader` `SIGABRT` blocker was fixed by the multi-ggml COMDAT isolation patches `0008`/`2101`. The feature stays opt-in config + opt-in request, never a default.

## Verified (wave23-research-writeback, 2026-12-20 — base master d816e633)

These are research-map pointers, not gate results — a map, not a measurement; nothing was run for this appendix. Source: `.tmp/intercom/RESEARCH-dflash-integration-2026-12-20.md`.
- Seams present today (map §2.1, map lines 69-76): `SpecType::{Mtp,Eagle3,Dflash}`, `DraftPairing`/`DraftDepth` (`spec_decode.rs:34-66, 68-167, 169-247`); llama.cpp session wiring incl. `new_dflash_with_config` and separate draft-GGUF load (`backend.rs:233-295, 875-904`); server config/capability/validation plumbing (`config/llm.rs:19-315`, `capabilities.rs:189-342`, `chat_prep.rs:465-507`); registry draft classification (`registry/src/lib.rs:438-475`).
- Gaps (map §2.2, map lines 77-84): acceptance-rate/tps measurement not run; `DraftPairing` refuses Dflash2 and Qwen4-MTP-sidecar pairings (`spec_decode.rs:134-167`); vendored wrapper semantics unconfirmed (`vendor/` not inspected, map line 81); no Ash DFlash seam, capability gated on llama.cpp serving chat (`capabilities.rs:322-341`, map line 82); no auto target/draft pairing beyond kind classification (map line 83).
- Smallest evidence-producing slice (map §5, map lines 162-170): one manual DFlash measurement through existing knobs; wrapper/vendor work only after that evidence.
