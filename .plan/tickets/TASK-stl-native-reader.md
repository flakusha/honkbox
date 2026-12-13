<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Replace the hand-rolled STL check with `stl_io`

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: the OpenSCAD path's hand-rolled STL check is replaced by `stl_io` behind the `model_formats` vocabulary, with the existing `MAX_COORDINATE_MM` bound and reject codes unchanged.
Verification: `cargo test --locked -p honkbox-external-tools`, `cargo test --locked -p honkbox-server --test openscad`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (STL section, step 5), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C34), `crates/external-tools/src/openscad.rs:129`, `crates/external-tools/src/openscad.rs:16`, `.plan/tickets/FEAT-openscad-parametric-prop-jobs.md` (done)
Resources: small ASCII and binary STL fixtures; no external tools beyond the existing OpenSCAD probe

## Context

`[FACT]` `openscad.rs:129` (`validate_binary_stl`) carries a hand-rolled STL check on the OpenSCAD path; the bound it enforces is the named constant `MAX_COORDINATE_MM` at `openscad.rs:16`. `[INFERENCE]` A maintained
parser removes a class of bounds bugs; the observable behaviour (reject codes, coordinate bound) must not change.

## Change

- Replace the hand-rolled check with `stl_io` behind the `model_formats` vocabulary.
- Keep the `MAX_COORDINATE_MM` bound and the existing reject codes byte-for-byte in behaviour.
- Parse ASCII and binary STL.

## Acceptance criteria

- [ ] `stl_io` replaces the hand-rolled check and no hand-rolled STL parser remains on the path.
- [ ] The `MAX_COORDINATE_MM` bound and the existing reject codes are unchanged, asserted by a fixture.
- [ ] ASCII and binary STL both parse.
- [ ] No new dependency beyond `stl_io` (confirmed by `cargo tree`).

## Non-goals

- No mesh repair, no unit/axis convention change (OD-22), no new job kind.
