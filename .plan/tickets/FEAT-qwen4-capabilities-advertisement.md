# FEAT: Advertise Qwen4 capabilities end-to-end

Status: done
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: with a qwen4exp GGUF fixture (mmproj sibling present), `/v1/capabilities` advertises chat, plus vision only under the `vision` feature; moe-cache and spec-decode flags light up through the existing compile-flag + sibling-discovery machinery; `honkbox models show` prints `qwen4exp` verbatim.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-llm-worker`; fixture-driven, no downloads
Links: `.tmp/research/qwen4-support-2026-12-05.md` §5 (`crates/llm-worker/src/{backend,lib,spec_decode}.rs` loud-refusal pattern; `crates/server/src/formats/capabilities.rs` kind/override-based) + §6 item 3
Resources: synthetic fixtures only; no per-arch capabilities table is added — architecture-agnostic advertisement stays the contract

## Change

- Add an integration test: qwen4exp GGUF + Q8_0 mmproj sibling →
  `capabilities.vision` true only when the `vision` feature is compiled in;
  absent sibling → chat only.
- Exercise `features.moe_cache` and the `spec_decode` surface (MTP:
  `--spec-type draft-mtp`) with the fixture; keep the loud-refusal pattern for
  unavailable features rather than a new allowlist.
- No expected change in `crates/registry`, `/v1/capabilities` logic, or
  `honkbox models show` — this ticket proves that claim with tests instead of
  assuming it.

## Acceptance criteria

- [x] `/v1/capabilities` shows chat(+vision under feature) for the qwen4exp fixture; no vision advertisement without the mmproj sibling (fixture assertions written; server test run UNVERIFIED - see Outcome).
- [x] moe-cache + spec-decode flags reflect compiled features via the existing pure builders (`moe_cache_feature`, `spec_decode_modes`); no per-arch table.
- [x] `honkbox models show --json` / `GET /v1/models` print `metadata.architecture == "qwen4exp"` verbatim; the plain CLI table prints slugs (documented difference).
- [x] No per-arch table introduced; advertisement logic untouched (test-only unless a defect surfaces).

## Outcome

`crates/server/tests/capabilities.rs` includes the registry fixture module by `#[path]` (no dev-dependency change) and adds two tests. `qwen4exp_vision_follows_the_mmproj_sibling_and_build_feature` scans a scratch LLM root twice — with and without a `mmproj-Qwen4-35B-A3B-Q8_0.gguf` sibling shaped after the captured header — then checks the catalog entry (`chat`, `vision`, image modality, projector entry), `features.vision.built/models` in the capability document, and the verbatim `qwen4exp` arch + 1 MiB context in the JSON that backs `models show --json`. `qwen4_feature_flags_are_compile_truth_without_an_arch_allowlist` pins the compiled/configured truth table for `moe_cache_feature` and `spec_decode_modes` (`mtp` + `dflash` under `llm-spec-decode`, empty for non-llama.cpp backends). No server route, registry rule or DTO was changed.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |
| `bun run test:server` / `cargo test --locked -p honkbox-server --test capabilities` | UNVERIFIED - the lane is forbidden from any cargo command touching honkbox-server; the new tests are written but not compiled or executed here |
| `cargo test --locked -p honkbox-llm-worker` | UNVERIFIED - heavy worker crate out of bounds |

Gaps: server-side execution and the feature-on/feature-off matrix are owed to the finalizer; no real model download was used.
