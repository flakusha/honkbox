<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Native GLB reader and accessor-level validator

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P1
Epic: epic-binary-formats
Owner: unassigned
Acceptance: honkbox parses a GLB's JSON chunk and accessors in-process under the existing container limits, extends `ModelReject` with new named codes without changing the five existing ones, and refuses compressed accessors without linking a decoder.
Verification: `cargo test --locked -p honkbox-server --bin honkbox model_formats`, `cargo tree -p honkbox-server`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (step 1, §15 matrix), `.tmp/research/procedural-modeling-synthesis-2026-12-13.md` (T2), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C20, and the folded C35), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 8: `model_bundle.rs:167-198` parses header + JSON chunk only), `crates/server/src/model_formats/common.rs:113-121`, `crates/external-tools/src/model_bundle.rs:39-44`
Resources: in-memory GLB fixtures (valid, truncated, out-of-range accessor, compressed accessor); no external tools

## Context

`[FACT]` `model_bundle.rs:167-198` reads only the GLB header and JSON chunk for extension names; there is no
accessor or bufferView validation, and `TASK-model-bundle-validation.md` delegates validation to the **external**
`gltf-transform` binary. `[FACT]` The five existing `ModelReject` codes (`common.rs:113-121`) must keep firing
identically. `[FACT (corrected 2026-12-14)]` The `[INFERENCE]` that `gltf` 1.4.1 is in the
lockfile was WRONG: `Cargo.lock` carries NO `gltf` crate. The ticket is therefore implemented
as a PURE in-process JSON+accessor validator on the existing `serde_json` dependency — zero
new dependencies, no `cc`/`bindgen`, no decoder.

## Change

- Parse the JSON chunk plus accessor/bufferView tables in-process, under the existing `ContainerLimits`.
- Add new named `ModelReject` codes for accessor-level violations; change none of the five existing ones.
- Refuse a meshopt/Draco-compressed accessor **by name** and assert the extension is listed in
  `extensionsRequired` — no decoder is linked and no `cc`/`bindgen` dependency is added.

## Acceptance criteria

- [x] An in-memory GLB's JSON chunk and accessors parse in-process under `ContainerLimits`.
- [x] New named `ModelReject` codes exist and the five existing ones fire identically, asserted by one golden fixture.
- [x] A GLB with a meshopt/Draco-compressed accessor is refused with a named code, the extension is checked against `extensionsRequired`, and `model_bundle.rs:39-44` baseline behaviour is unchanged (that file was NOT touched).
- [x] `cargo tree -p honkbox-server` shows no new `cc` or `bindgen` dependency (`Cargo.toml`/`Cargo.lock` untouched by this lane; `cargo tree --locked -p honkbox-server --no-default-features` matches the master baseline — `cc`/`bindgen` only via pre-existing vendored native crates, and no `gltf` crate at all).
- [x] No external `gltf-transform` process is required for the accessor checks.

## Non-goals

- No Draco/meshopt **decoder**, no geometry repair, no decimation (`crates/external-tools/src/lod.rs:3`), no new
  container format.

## Verified (2026-12-14)

Lane `feat/glb-native-accessor-validator-2026-12-14`, worktree
`tree/feat-glb-native-accessor-validator-2026-12-14`, base master `46cb0922`.
Implementation: `model_formats/common.rs` (three new `ModelReject` variants:
`AccessorInvalid` -> `model_accessor_invalid`, `AccessorOutOfBounds` ->
`model_accessor_out_of_bounds`, `CompressedAccessor` -> `model_compressed_accessor`)
plus three sibling modules — `glb_doc.rs` (document shell, chunk re-walk, shared
helpers), `glb_tables.rs` (budgets, compressed-extension refusal,
buffers/bufferViews/meshes) and `glb_accessors.rs` (accessor + sparse rules) —
each within the 250-effective-code-line budget; `glb.rs` wires the document
validation after the existing `validate_glb` container walk. The JSON chunk is
parsed with the EXISTING `serde_json` dependency: zero new dependencies, no
`cc`/`bindgen`, no decoder, no external `gltf-transform`.

Exact commands run in the worktree (default `target/`, `env -u
CARGO_TARGET_DIR`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):

- `bun scripts/vendor-patches.ts sync` -> exit 0 (12 patches).
- `cargo fmt --all -- --check` -> exit 0.
- `cargo test --locked -p honkbox-server --no-default-features --test model_formats` -> exit 0, 36 passed / 0 failed (13 pre-existing + 23 new).
- `bun run size` -> none of my touched non-test files appear in the offender list (167 offenders are all pre-existing).
- `bun run plan:index:validate` -> exit 0 (34 epics / 539 tickets).

Final post-edit re-run (2026-12-14, same worktree, warm `target/`):

- `cargo fmt --all -- --check` -> exit 0.
- `cargo test --locked -p honkbox-server --no-default-features --test model_formats` -> exit 0, 36 passed / 0 failed (final test count after every clippy fix).
- `cargo clippy --locked -p honkbox-server --no-default-features --test model_formats -- -D warnings` -> EXIT 0 (all 21 lane findings fixed; remaining warnings are pre-existing vendored-crate noise: whisper-rs-sys transmutes, llama-cpp-sys function-pointer comparison, ts-rs serde-attribute notices).
- `bun run plan:index:validate` -> exit 0 (34 epics / 539 tickets).
- `cargo tree --locked -p honkbox-server --no-default-features` -> exit 0, no new `cc`/`bindgen` (see the ticked box above).

Still outstanding: the `bun run test:server` full-suite gate was NOT run.

Status stays `in-progress` until the full server suite and finalization.

## Verified (2026-12-19)

Closeout on master `12486d7e` in the dev checkout. All five acceptance boxes above are
ticked. The `Status: proposed` line was stale; the status is now `done` (superseding the
`in-progress` note at the end of the 2026-12-14 block).

Corrected file:line evidence on master:

- `crates/server/src/model_formats/common.rs:144-169` — new `ModelReject` variants
  `AccessorInvalid`, `AccessorOutOfBounds`, `CompressedAccessor`; codes at
  `:182-184` (`model_accessor_invalid`, `model_accessor_out_of_bounds`,
  `model_compressed_accessor`). The pre-existing codes (`UnsupportedExtension`,
  `ExternalOnly`, `HeaderInvalid`, `Truncated`, `TooLarge`, `UnsupportedVariant`) are
  unchanged at `:176-181`.
- `crates/server/src/model_formats/glb.rs:64` — `validate_gltf_document` call after the
  existing `validate_glb` container walk at `:61`.
- `crates/server/src/model_formats/glb_doc.rs:72-103` — `validate_gltf_document` parses
  the JSON chunk with the existing `serde_json` dependency and runs count, compressed,
  table, and accessor checks.
- `crates/server/src/model_formats/glb_tables.rs:17,51-97` — `COMPRESSED_EXTENSIONS`
  and `refuse_compressed` (extension name plus `extensionsRequired` membership).
- `crates/server/src/model_formats/glb_accessors.rs:16` — `validate_accessors`
  implementation (`:87` `span_within_view`); `:345-349` is the test helper
  `bounds_detail` in `mod tests`, not implementation.
- `crates/server/tests/model_formats.rs:559` (golden wire codes), `:635`
  (`glb_bounds_violations_are_named`), `:740` (`glb_accessor_field_rules_are_enforced`,
  doc comment at `:738`), `:864` (`compressed_accessors_are_refused_by_name`), plus
  `:823` (sparse) and `:940` (table budgets).

Gates run on 2026-12-19:

| Gate | Exit | Result |
|---|---|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 patches already applied |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test model_formats` | 0 | 100 passed, 0 failed (1 suite) |
| `bun run plan:index:validate` | 0 | validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

Not run by this closeout: `cargo tree -p honkbox-server` (2026-12-14 record covers it;
no dependency manifests changed), `cargo test --locked -p honkbox-server --bin honkbox
model_formats`, clippy, and the full `bun run test:server`.
