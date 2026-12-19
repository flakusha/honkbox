# TASK: Split-GGUF grouping plus gguf-merge delegation

Status: done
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

- [x] Three renamed fixture parts group into one entry with three components; removing one part reverts the remainder to ungrouped without data loss.
- [x] Merge wrapper passes stdout through; merged file re-probes with the union tensor count. No HTTP surface.

[UNKNOWN] Exact stem pattern coverage (`-00001-of-00005` vs `.part1of3` conventions) — support the llama.cpp convention first, refuse others by name.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

## Outcome

- Scan wiring: `honkbox_registry::catalog` (the catalog path over `scan_roots`) now runs `group_split_gguf`, so a complete `*-00001-of-000NN.gguf` set under an LLM root probes as ONE `CatalogEntry` (`path` = part 1, `bytes` = sum of parts) with `components[]` (`SplitGgufComponent { path, slug, bytes, part_index, part_total }`, omitted when empty). Incomplete sets and lone parts stay one entry per file. Grouping is restricted to LLM roots; ComfyUI files are untouched.
- No `ModelProvenance.components[]` type exists in this codebase (checked `crates/registry` and `crates/api-types`), so `CatalogEntry.components` is the shape.
- Test: `catalog_groups_complete_split_gguf_sets` in `crates/registry/src/tests.rs` (existing harness): three header-only parts to one entry, three ordered components, summed bytes, header still probed; removing one part gives two ungrouped entries.
- Clean cutover: `honkbox_registry::run_gguf_merge` and `SplitGgufError::MergeFailed` deleted; `crates/server/src/gguf_merge_cli.rs` is the only merge implementation.
- Server + DTO wiring: `scan_roots` itself now groups complete LLM split-GGUF sets (`FoundModel.components`), so `routes/catalog.rs::refresh_catalog`, `routes/bindings.rs::build_catalog` (`models show --json`), and CLI `resolve_model` all see ONE grouped entry whose `path` is part 1 and `bytes` is the sum. Added additive `ModelComponent` and `ModelCatalogEntry.components` (`#[serde(default, skip_serializing_if = "Vec::is_empty")]`) in `crates/api-types/src/api/models.rs`, registered in `routes/openapi.rs`, projected in `routes/catalog.rs::catalog_entry`, and updated all struct literals.
- Server test: `split_gguf_probes_as_one_v1_models_entry_with_three_components` in `crates/server/tests/models.rs`.
- Still unmet / risks: uncompiled/unrun under no-cargo order; SQLite offline-fallback cache (`Db::load_entries`) does not persist `components` columns (rebuilds empty on offline fallback); TS codegen (`packages/web-ui/src/gen/`) owed at finalization; the real-binary merge leg stays `#[ignore]` opt-in.

written, UNVERIFIED (no build/test by operator order).

- Added `crates/registry/src/split_gguf.rs` (`parse_split_gguf_filename`, `group_split_gguf`, `merge_output_path`, `run_gguf_merge`, `GroupedModelEntry`, `SplitGgufComponent`, `SplitGgufError`) and re-exported from `crates/registry/src/lib.rs`.
- Added unit tests covering 3-part grouping + incomplete-set fallback to ungrouped, lone-part handling, rejection of non-llama.cpp `.part1of3` conventions, and part-1 requirement for `merge_output_path`.
- Finalization commands: `cargo test --locked -p honkbox-registry`, `bun run test:registry`, `bun run lint:rs`.
- Wired `honkbox gguf-merge <first-part>` as a real clap subcommand (`Command::GgufMerge` in `crates/server/src/main.rs`) delegating to the vendored `llama-gguf-split --merge` via `crates/server/src/gguf_merge_cli.rs` (`--binary` override, stdout/stderr passthrough, non-zero exit on error, merged-file re-probe printed as a JSON summary).
- Added `honkbox_registry::probe_tensor_count` (`crates/registry/src/metadata.rs`) for the merged-file union tensor-count re-probe.
- Tests: always-run shim tests (`merge_tool_args_passes_only_first_part_and_output`, `non_first_part_is_refused_before_spawn`, `missing_first_part_is_a_named_error`, `shim_merge_passes_stdout_through_and_reprobes_union_tensor_count`, `nonzero_tool_status_is_a_named_error`) and the opt-in `real_binary_merges_split_fixtures_into_union_tensor_count` (`#[ignore]`, `HONKBOX_GGUF_SPLIT_BIN`).
- Known risks: uncompiled/unrun under no-cargo operator order.

## Verified (2026-12-13)

Worktree `tree/fix-gap-registry-sidecar-scan-2026-12-13` (branch `fix/gap-registry-sidecar-scan-2026-12-13`, cut from master `3456efc1`), `CARGO_TARGET_DIR=/tmp/honkbox-gap-a-2026-12-13`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`:

- `cargo test --locked -p honkbox-registry` (= `bun run test:registry`): 120 lib + 6 integration passed / 0 failed, including `catalog_groups_complete_split_gguf_sets` (box 1: three parts -> one entry, ordered components, summed bytes, header probed; removing a part reverts to ungrouped) and the `split_gguf` unit tests (lone-part fallback, `.part1of3` refusal, part-1 requirement for `merge_output_path`).
- `cargo fmt --all -- --check`: exit 0. `cargo clippy --locked -p honkbox-registry --all-targets -- -D warnings`: exit 0.

Not run here: the `honkbox gguf-merge` shim tests live under `crates/server/src/gguf_merge_cli/` (server bin build); the attempted `cargo test --locked -p honkbox-server --bin honkbox gguf_merge` was aborted when an external cleanup removed the target dir mid-build during a transient /tmp ENOSPC (60G free afterwards). Box 2 therefore stays unticked; the workspace `bun run lint:rs` gate is also still owed. Remaining known gaps (unchanged): SQLite offline fallback does not persist `components`; TS codegen owed; real-binary merge leg `#[ignore]`-gated.

## Verified (2026-12-14, B6 closeout)

All four G4 legs green on master `e4a256ab` (`CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, fresh worktree `docs/b6-closeout-2026-12-14`): G4.1 `cargo test --locked -p honkbox-registry` EXIT 0 (126 lib + 6 integration passed); G4.2 `cargo test --locked -p honkbox-server --bin honkbox gguf_merge` EXIT 0 on clean retry (5 passed/0 failed/1 ignored — first attempt EXIT 101 was env contamination from a sibling lane sharing the fin target dir, cleaned and retried once per protocol); G4.3 `bun run lint:rs` EXIT 0 via `bun run check` EXIT 0 (14/14 gates); G4.4 `bun run codegen:check` EXIT 0. Box 2 ticked on the G4.2 shim run. Known gaps kept recorded, not closed: the `#[ignore]` real-binary leg (`real_binary_merges_split_fixtures_into_union_tensor_count`, needs `HONKBOX_GGUF_SPLIT_BIN`) remains ignored/unproven; SQLite offline-fallback does not persist `components`. B6 ran pre-B2 under the PLAN-GAPS §2.5 fallback.

## Verified (2026-12-15, B6 closeout re-run)

Clean worktree `b6-evidence-2026-12-15` off master `4ad36e9d`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`:

- G4.1 `cargo test --locked -p honkbox-registry` EXIT 0 (126 lib + 6 integration passed).
- G4.2 `cargo test --locked -p honkbox-server --bin honkbox gguf_merge` EXIT 0 on retry (5 passed/0 failed/1 ignored; the first attempt failed with `Text file busy (os error 26)` spawning the shim, an environment race).
- G4.3 `bun run lint:rs` EXIT 0.
- G4.4 `bun run codegen:check` EXIT 0.
- The `#[ignore]` real-binary merge leg remains unproven (needs `HONKBOX_GGUF_SPLIT_BIN`); the SQLite offline-fallback `components` gap is unchanged.

## Verified (2026-12-13, no-build operator order)

Commit 39cca8915 (this branch): the export_ts decl list in crates/api-types/src/tests.rs gained the 27 #[derive(TS)] wire DTOs the mounted routes serve (diarization pair, image-caption pair, job-replay pair, location-panorama trio, 13 Rag*, 5 voice envelope types). Static audit (scratch bun scripts, since builds are forbidden): 341 derive(TS) types in api-types, all covered by the export list; all 27 schemas already present in packages/web-ui/src/gen/openapi.json (lines 7639-13764, 15174). `cargo fmt --all -- --check` EXIT 0.

UNRUN — operator ordered no builds: `cargo test --locked -p honkbox-api-types` (the export_ts regeneration itself), `bun run codegen:check`, and this ticket's earlier registry gates now predate the fix (registry tests cover crates/registry only, untouched by this commit). Regeneration of packages/web-ui/src/gen/api-types.ts is owed to the next `bun run codegen` / `bun run codegen:check` run; the generated file was never hand-edited.

## Outcome (2026-12-16, SQLite components gap closed)

Branch `feat/next-cut-2026-12-16` (worktree `tree/feat-next-cut-2026-12-16`, cut from master `f8652a31`), topic T1 `registry-splitgguf-components`:

- `crates/registry/src/db.rs`: `SCHEMA_VERSION` 3 → 4; `entries` gains a nullable `components_json TEXT` column (in `SCHEMA_SQL`); a 3 → 4 in-place migration adds the column via `ALTER TABLE` guarded by a `PRAGMA table_info` check (`migrate_entries_add_components`), so cached entries + provenance survive the bump; older/foreign schemas still drop-and-recreate as before. Upsert serializes `CatalogEntry.components` (serde_json; empty vec → NULL) and `load_entries` deserializes it back; NULL/absent/undecodable JSON → empty vec, load never fails (`components_json_for` / `parse_components_json`).
- `crates/registry/src/split_gguf.rs`: `SplitGgufComponent` now also derives `serde::Deserialize` (JSON shape unchanged).
- `crates/registry/src/db/tests.rs`: roundtrip fixture extended with a grouped 2-part entry asserting components survive store → load (and empty for ungrouped); new `v3_schema_migrates_components_column_in_place` test for the migration path.
- `crates/registry/src/lib.rs:746` `components: Vec::new()` is the fresh-walk `FoundModel` default (grouping populates it after the walk), NOT a load path — left as is.
- Gates: `cargo fmt --all -- --check` EXIT 0 (worktree). `bun run plan:index:validate` run separately. UNVERIFIED/no cargo by operator order: `cargo test --locked -p honkbox-registry` (owed), clippy, all builds.
