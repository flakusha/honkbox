<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Admin-authorized exporter over the shared-library provision planner

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress (every acceptance box code-verified with a green scoped gate; only the ticket's own `--bin honkbox models` filter and wide `bun run test:server` remain, NOT RUN — operator hold 2026-12-20)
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

- [x] `dry_run` returns source digest/size, method, destination and conflict action, and writes nothing. (`routes/shared_library.rs:128` returns the plan unexecuted when `dry_run`; test `dry_run_returns_digest_size_method_destination_conflict_and_writes_nothing`, `tests/shared_library_export.rs:181-209`)
- [x] Traversal, symlink-escape and no-replace races fail closed with named codes, reusing `library_path` (`shared_library.rs:272-290`). (named codes in `crates/registry/src/shared_library.rs:121-129`; destination routed through `library_path` at `:395`; tests `traversal_is_refused_with_named_code` `tests/shared_library_export.rs:441`, `symlink_escape_is_refused_with_named_code` `:468`, `no_replace_race_is_refused_with_named_code` `:498`)
- [x] A cross-filesystem hardlink is a named refusal, not a silent fallback to copy. (`cross-device-hardlink` code `crates/registry/src/shared_library.rs:125`, 409 at `:157`; test `cross_device_hardlink_is_refused_by_name_without_copy_fallback` `tests/shared_library_export.rs:312-340` against `/dev/shm`)
- [x] Copy mode is staged, verified and atomically renamed; a dangling export is reported. (test `verified_copy_is_staged_verified_and_committed_with_matching_digest` `tests/shared_library_export.rs:349`; `dangling-export` code `crates/registry/src/shared_library.rs:133`, 410 at `:158`, destination dangling refused at `:482-486`; test `dangling_export_is_reported_not_hidden` `tests/shared_library_export.rs:525-568`)
- [x] No write touches Hugging Face's internal cache layout (fixture asserts the path set). (test `export_never_writes_under_hf_cache_source` `tests/shared_library_export.rs:572-603` snapshots the HF tree before/after)
- [x] The route requires `admin` scope; user files are never moved. (`required_scope` returns `admin` for `/v1/shared-library` at `crates/server/src/routes/middleware.rs:184,197`, enforced via `insufficient_scope_response` in `salvo_middleware.rs:68`; test `http_export_requires_admin_and_dry_run_reports_without_writing` `tests/shared_library_export.rs:681-720` asserts a non-admin key gets `insufficient_scope`+`admin`)

## Non-goals

- No cross-process lock (OD-05), no quota/pinning (OD-01), no package manager, no second registry.

## Verified (2026-12-20, lane wave15/l2-tickets)

Route landed in `268a2073`: handler `crates/server/src/routes/shared_library.rs:96`, mounted
`crates/server/src/salvo_routes/models_runtime.rs:224-225`, registered
`crates/server/src/routes.rs:232` and `routes/openapi.rs:134`, route label `metrics.rs:54`.
Scoped gates green on base master `c240d29d` (`CARGO_TARGET_DIR=/tmp/honkbox/cargo`), before the
2026-12-20 operator hold on further checks:

| Gate | Exit | Result |
|---|---:|---|
| `cargo test --locked -p honkbox-registry --lib shared_library` | 0 | 6 passed, 0 failed, 147 filtered |
| `cargo test --locked -p honkbox-server --test shared_library_export` | 0 | 693 passed, 0 failed, 1 ignored |

Still owed (gate not run — operator hold 2026-12-20): `cargo test --locked -p honkbox-server
--bin honkbox models` and the ticket's wide `bun run test:server`. Status therefore stays
`in-progress` naming exactly those two commands as the remainder; every acceptance box above is
code-verified and backed by the green scoped gate.
