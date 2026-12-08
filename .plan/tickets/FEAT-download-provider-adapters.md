# FEAT: download provider adapters over the options contract
Status: in-progress
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: HF, llama.cpp and ComfyUI-node source forms resolve through the provider-neutral contract with explicit option support, checksum/resume/cancel semantics preserved where the upstream allows it, and no client-controlled flag passthrough to a managed engine; all weights remain user-supplied and no CI downloads are added.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run test:core`
Links: `TASK-download-options-contract.md`, `.tmp/research/video-audio-reuse-and-download-options-2026-11-24.md`, `crates/server/src/downloads.rs`
Resources: per-test temp model dirs and fake HF/HTTP endpoints; no live Hub token, no shared cache

## Change

- Stage 1 HF: revision (full SHA), tree API filename discovery, `allow_patterns`/`ignore_patterns`, `local_dir` mapping and LFS sha256. Keep the current single-file path as the default.
- Stage 2 llama.cpp: map `-hf <repo>:<quant>`, `--hf-repo` + `--hf-file`, `-mu/--model-url` and `-dr/--docker-repo` into provider options; clients never pass raw flags to a managed server. Auth stays in the operator env.
- Stage 3 ComfyUI-node: support only pre-staged, declared source/weight roots and documented mirror env vars. Do not call ComfyUI-Manager, install node packs, or trigger a node runtime auto-fetch.
- Each adapter rejects options it cannot honor; no adapter silently downgrades checksum or destination confinement.

## Acceptance detail

- A fake HF endpoint proves revision-pinned resolution and sha256 mismatch failure; no real model bytes enter the repo.
- A fake llama.cpp source proves `--model-url` handling without forwarding a client string into a process argv.
- ComfyUI adapter is proven by a manifest/fixture path only; no live custom-node install occurs.


git issue: d0550a0

## Outcome (wave-2 follow-up, 2026-12-08)

Implemented on `feat/download-contract-ux-2026-12-08` (CODEGEN-ONLY, zero cargo):

- Stage 1 `hf` (`downloads/adapters.rs`): `filter_tree` (revision-pinned
  tree-API siblings → glob `allow`/`ignore` filtering → confined local-dir
  mapping), `hf_lfs_sha`/`hf_sibling_size`, `glob_match`. The legacy
  single-file `repo`+`file` path stays the default. Manager now routes tree
  plans through the adapter.
- Stage 2 `llama_server`: `parse_llama_source`/`normalize_llama_request` map
  `-hf <repo>:<quant>` (→ hf tree plan `*<quant>.gguf`), `--hf-repo`+
  `--hf-file`, `-mu`/`--model-url` onto validated hf/direct requests.
  `-dr`/`--docker-repo` and ANY unknown flag are named `BadSpec` rejections,
  so no client string ever reaches a process argv. `DownloadProvider::
  LlamaServer` is un-reserved for exactly this subset (option matrix:
  destination_root/token_env/expected_sha256/dry_run/resume; everything else
  fails closed). Auth stays `token_env` (operator env, NAME only).
- Stage 3 `comfyui_node`: `resolve_prestaged` resolves a declared local
  manifest (`source_root`, `weights[{path,sha256}]`, `mirror_env` NAMES) with
  digest verification; missing/mismatched pre-staged weights are refusals —
  never ComfyUI-Manager, node-pack installs, or a node-runtime auto-fetch.
  Un-reserved for manifest plans only (fetch-shaped sources refused).
- Unit tests in `downloads/adapters/tests.rs` (spec parsing incl. docker and
  unknown-flag rejections, mapping, prestaged resolution/mismatch/missing,
  tree filter + confinement, LFS extraction). `options/tests.rs` and
  `tests/download_options.rs` updated from reserved-refusal to
  adapter-validated expectations.
- Owed cargo: `bun run test:server` equivalents (`cargo test --locked -p
  honkbox-server --test download_options --test downloads`), `bun run
  codegen:check` (DownloadProvider doc comments drifted; gen/api-types.ts NOT
  regenerated — codegen prohibited this round), `bun run test:core`. Fake-HF
  endpoint tree coverage additionally needs the `set_hf_fixture_base` seam
  added to `DownloadManager` (cfg(test)) in a cargo lane.
