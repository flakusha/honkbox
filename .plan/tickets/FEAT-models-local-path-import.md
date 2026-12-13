<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Import a model file from a local path into the managed root

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: an admin-authorized import copies a local file into the managed root, hashes it with the existing bounded streamer, writes the artifact sidecar and records `user_supplied` provenance — never moving the user's file.
Verification: `cargo test --locked -p honkbox-server --bin honkbox models`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (G-8, §12 draft 8), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C08), `.plan/tickets/TASK-shared-model-library.md` (done — "user files never moved"), `crates/server/src/downloads/options.rs:171-187`, `TASK-model-provenance-contract.md`
Resources: per-test temp model roots and small fixture files; no network

## Context

`[FACT]` A user with a model on disk has no supported way to bring it into the managed root; the shared-library
ticket deliberately never moves user files. `[INFERENCE]` The import must therefore be a **copy**, with the
identity and provenance rules the provenance contract already defines (`user_supplied` by default).

## Change

- `POST /v1/models/import` (admin scope) copies a local file into an allowlisted managed subroot.
- Compute SHA-256 with the existing bounded-buffer streamer; write `<file>.sha256.json`.
- Record `user_supplied` provenance; never infer provider, revision or licence from the filename.
- An existing destination is never silently overwritten; the caller's file is never moved or deleted.

## Acceptance criteria

- [ ] The route copies, hashes, writes the sidecar and records `user_supplied` provenance in one fixture.
- [ ] A path outside the allowed roots is refused with a named code, reusing `validate_relative` (`options.rs:171-187`).
- [ ] An existing destination is refused, not overwritten; the source file is byte-identical after the call.
- [ ] The imported entry appears in `GET /v1/catalog` after the next scan.
- [ ] The route requires `admin` scope and performs no registry mutation on rejection (OD-07 assumes `admin`-only).

## Non-goals

- No air-gap bundle format (OD-06), no quota/pinning, no provenance guessing, no licence determination.
