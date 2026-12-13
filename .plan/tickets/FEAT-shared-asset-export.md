<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Admin-authorized exporter over the shared-library provision planner

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: an admin-authorized exporter turns the existing read-only shared-library planner into a dry-run-able export that fails closed on traversal, symlink escape, cross-filesystem hardlink and no-replace races.
Verification: `cargo test --locked -p honkbox-registry --lib shared_library`, `cargo test --locked -p honkbox-server --bin honkbox models`, `bun run test:server`
Links: `.tmp/research/ModelLoadingManagement.md` (§8 wave 3, topology), `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (DL:208, DL:356), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C17), `crates/registry/src/shared_library.rs:1-489`, `.plan/tickets/TASK-shared-model-library.md` (done — semantics only, no route)
Resources: per-test temp dirs on one filesystem plus one cross-device fixture; no network

## Context

`[FACT]` `shared_library.rs` implements resolve/admission and a provision **planner**, and
`TASK-shared-model-library.md` is done — but no server route consumes the planner, so the library is not wired to
anything. `[UNKNOWN]` The default sharing mechanism is an operator decision (OD-33).

## Change

- Add an admin-authorized export surface over `plan_provision` with a mandatory `dry_run`.
- Plan kinds: symlink, hardlink, verified copy, config-pointer — each reported with its conflict action.
- Fail closed with named codes on traversal, symlink escape, cross-filesystem hardlink and a no-replace race.
- Copy mode is staged, verified and atomically renamed; dangling exports are reported, never silently lost.
- Never write into Hugging Face's internal cache layout; the honkbox-owned ComfyUI block only.

## Acceptance criteria

- [ ] `dry_run` returns source digest/size, method, destination and conflict action, and writes nothing.
- [ ] Traversal, symlink-escape and no-replace races fail closed with named codes, reusing `library_path` (`shared_library.rs:272-290`).
- [ ] A cross-filesystem hardlink is a named refusal, not a silent fallback to copy.
- [ ] Copy mode is staged, verified and atomically renamed; a dangling export is reported.
- [ ] No write touches Hugging Face's internal cache layout (fixture asserts the path set).
- [ ] The route requires `admin` scope; user files are never moved.

## Non-goals

- No cross-process lock (OD-05), no quota/pinning (OD-01), no package manager, no second registry.
