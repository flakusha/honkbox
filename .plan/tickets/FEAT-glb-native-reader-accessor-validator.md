<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Native GLB reader and accessor-level validator

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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
identically. `[INFERENCE]` `gltf` 1.4.1 is already in the lockfile per the IO research; confirm with `cargo tree`
before relying on it.

## Change

- Parse the JSON chunk plus accessor/bufferView tables in-process, under the existing `ContainerLimits`.
- Add new named `ModelReject` codes for accessor-level violations; change none of the five existing ones.
- Refuse a meshopt/Draco-compressed accessor **by name** and assert the extension is listed in
  `extensionsRequired` — no decoder is linked and no `cc`/`bindgen` dependency is added.

## Acceptance criteria

- [ ] An in-memory GLB's JSON chunk and accessors parse in-process under `ContainerLimits`.
- [ ] New named `ModelReject` codes exist and the five existing ones fire identically, asserted by one golden fixture.
- [ ] A GLB with a meshopt/Draco-compressed accessor is refused with a named code, the extension is checked against `extensionsRequired`, and `model_bundle.rs:39-44` baseline behaviour is unchanged.
- [ ] `cargo tree -p honkbox-server` shows no new `cc` or `bindgen` dependency.
- [ ] No external `gltf-transform` process is required for the accessor checks.

## Non-goals

- No Draco/meshopt **decoder**, no geometry repair, no decimation (`crates/external-tools/src/lod.rs:3`), no new
  container format.
