<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: redaction-residual-decision

<!-- markdownlint-disable MD013 MD034 -->

**Status:** done
**Priority:** low
**Effort:** Medium
**Epic:** epic-capabilities-contract
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Decide whether the post-redaction residual (raw secret-bearing structs reaching tracing/display sinks) needs new code. The decision was already made in `TASK-secret-redaction-residual-sinks.md` (Status: done): verdict (a) — every residual gap is already covered on master, no new ticket or code. This stub recorded that decision point only and is closed by it.

**Context:**

`[FACT]` `TASK-secret-redaction-residual-sinks.md` Outcome closeout (2026-12-11, R11 decision): userinfo redaction live in `MeshUpstream` `Debug` (`crates/server/src/mesh.rs:280,360-380,424`), regression test `debug_and_resolve_errors_redact_base_url_userinfo` (`crates/server/src/mesh/tests.rs:279`), verdicts documented in `docs/guide/threat-model.md` §4/§6, and a fresh tracing-sink audit (`.tmp/research/redaction-residual-2026-12-11.md`) found no raw secret-bearing struct reaching any tracing sink — "Verdict (a): already covered - no new ticket." `[FACT]` The R11 lane report `.tmp/intercom/FIXED-r11-r12-redaction-loop-lore-2026-12-10.md:44,60` attributes the residual decision to that same done ticket.

**Acceptance Criteria:**

- [x] A decision exists for the redaction residual: no new code needed, residual boundaries documented (`docs/guide/threat-model.md:45-69`).
- [x] The deciding ticket is itself done (`TASK-secret-redaction-residual-sinks.md`, Status: done 2026-12-09, closeout 2026-12-11).
- [x] The residual best-effort boundaries are named in the threat model (transport error strings, signed-URL `sig`, future `diagnostic` producers).

## Outcome (2026-12-24)

Duplicate/covered — decision already recorded and implemented; no gates run (docs-only edit). Read-verified in worktree `tree/wave47-2026-12-24`:

- `MeshUpstream` `Debug` masks `base_url` userinfo and bearer (`crates/server/src/mesh.rs:277-285`).
- Regression test `debug_and_resolve_errors_redact_base_url_userinfo` at `crates/server/src/mesh/tests.rs:278-279`.
- Threat-model verdicts incl. residual boundaries: `docs/guide/threat-model.md:45-69`.

Evidence trail: `.plan/tickets/TASK-secret-redaction-residual-sinks.md` (deciding ticket, done), `.tmp/intercom/FIXED-plan-survey-writeback-2026-12-11.md:40-43` (R11 audit writeup), `.tmp/intercom/FIXED-r11-r12-redaction-loop-lore-2026-12-10.md`. Nothing further to do; closed as done.
