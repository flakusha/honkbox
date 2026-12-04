# TASK: Split-GGUF grouping plus gguf-merge delegation

Status: in-progress
Priority: P3
Epic: epic-binary-formats
Owner: unassigned
Acceptance: `*-00001-of-000NN.gguf` parts probe as one grouped entry with per-part components; offline `honkbox gguf-merge` delegates to the vendored `--merge` binary taking only the first part's path; no merge without multi-file download staging.
Verification: `cargo test --locked -p honkbox-registry`, `bun run test:registry`
Links: `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G3, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/gguf-split/README.md:1-10`, `FEAT-download-provider-adapters.md` (stage 1)
Resources: synthetic split fixtures (renamed tiny GGUFs); no GPU, no network, no model downloads

## Change

- Group split parts by filename stem into one registry entry; parts listed as components reusing the `ModelProvenance.components[]` shape (`.tmp/research/model-identity-license-download-2026-11-25.md` §5); a lone part without siblings stays a normal single entry, never an error.
- Add `honkbox gguf-merge <first-part>` delegating to the vendored binary (merge takes only the first part's name); output lands beside the parts, then re-probes as one entry.

## Acceptance criteria

- [ ] Three renamed fixture parts group into one entry with three components; removing one part reverts the remainder to ungrouped without data loss.
- [ ] Merge wrapper passes stdout through; merged file re-probes with the union tensor count. No HTTP surface.

[UNKNOWN] Exact stem pattern coverage (`-00001-of-00005` vs `.part1of3` conventions) — support the llama.cpp convention first, refuse others by name.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added `crates/registry/src/split_gguf.rs` (`parse_split_gguf_filename`, `group_split_gguf`, `merge_output_path`, `run_gguf_merge`, `GroupedModelEntry`, `SplitGgufComponent`, `SplitGgufError`) and re-exported from `crates/registry/src/lib.rs`.
- Added unit tests covering 3-part grouping + incomplete-set fallback to ungrouped, lone-part handling, rejection of non-llama.cpp `.part1of3` conventions, and part-1 requirement for `merge_output_path`.
- Finalization commands: `cargo test --locked -p honkbox-registry`, `bun run test:registry`, `bun run lint:rs`.
- Known risks: uncompiled/unrun under no-cargo operator order; CLI subcommand `honkbox gguf-merge` wiring into `crates/server/src/main.rs` can delegate directly to `honkbox_registry::run_gguf_merge`.
