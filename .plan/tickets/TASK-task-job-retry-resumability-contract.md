<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-job-retry-resumability-contract

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** in-progress (wave24 lane D1, 2026-12-20: downloads seam implemented, tests written but NOT run)
**Priority:** high
**Epic:** epic-full-ai-cycle
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Cross-cutting job retry/backoff + resumability contract for the scheduler/journal tickets to converge on. Research: `.tmp/research/job-retry-resumability-2026-12-04.md` (proposed). Only per-seam behavior exists today.

Grounded state: admission RETRY_AFTER_HINT_SECS=1 (`admission.rs:80`), single 429-header source, no retry loop; mesh parse_retry_after (`mesh.rs:513`, `proxy.rs:137-161`) maps hints, never relays; downloads ETag-resume + one cold retry (`downloads/fetch.rs:283-320`), no backoff; downloads seam files `crates/server/src/downloads/fetch.rs`, `crates/server/src/downloads/resume.rs`, `crates/server/src/downloads/state.rs`; Comfy seam single-shot (`workflow_run.rs:425-448`), recovery only via /history/{prompt_id} + /view; idempotency per-route ledgers (blender.rs:129-315, openscad.rs:130-268, commands.rs:55-94, image_ops_dedup.rs:1-43), no shared primitive; journal explicit resume with stage-hash revalidation, orphans marked interrupted never auto-restarted (`job_journal.rs:308-478`).

Contract: (1) classes — retryable = 429/503-admission, 502/503/504 upstream, network errors, cancel-safe pre-commit stages; fatal = 4xx validation, digest mismatch, license/weight absence, post-commit failure (resume not retry); cancel is terminal-by-intent. (2) Backoff — jittered exponential base 1s (matches hint), x2, cap 30s, max 3 synchronous retries; honor larger upstream/admission Retry-After; warn-log every attempt with attempt/reason/next-delay. (3) Idempotency keys — promote Blender/OpenSCAD shape to one shared primitive ((consumer,key)->job_id, same-key-same-request replays, different-request conflicts); optional Idempotency-Key on every mutating route, carried on the journal record. (4) Resume-from-checkpoint — extend journal stage-hash scheme to long stages (diffusion step ranges, prefill KV); resume revalidates plan + completed hashes, replays tail only; no uncommitted-output promotion, no blind resubmit on external-timeout. Open: Comfy history-poll retry bounds, shared-ledger lifetime/GC, max-attempt budget for multi-minute GPU stages.

Priority: P1
Effort: Medium
Caveats: TOCTOU: (consumer,key)->job_id mapping must be atomic; security: keys scoped per consumer, no cross-consumer replay; authorization: unchanged per-route auth; parallelism: bounded retries must not stampede admission (jitter + cap); lock/unlock lifecycle: ledger entries need GC bounds (open question); partial failure: pre-commit retry vs post-commit resume split is the core invariant; rollback: contract converges existing tickets, no flag-day; stale state: stage-hash revalidation before tail replay; data races: shared ledger needs the same mutex discipline as per-route ones; idempotency: this ticket IS the idempotency primitive; observability: warn-log every attempt with attempt/reason/next-delay.

## Downloads seam

The downloads transfer path owns the ETag-resume + one cold retry behaviour quoted in the grounded-state
line above (`crates/server/src/downloads/fetch.rs:283-320`, `crates/server/src/downloads/resume.rs:137-161`,
`crates/server/src/downloads/resume.rs:71-137`). It adopts this ticket's own policy — jittered exponential
base 1s, x2, cap 30s, max 3 synchronous retries — and introduces no second backoff policy. Its failure
classes are the ones named above: a `429` admission response is retryable, a digest mismatch and a full disk
are fatal, and a `404` is a permanent class rather than `network_transient`.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete (downloads seam only; jittered exponential backoff base 1 s ×2 cap 30 s, at most 3 retries, larger upstream `Retry-After` honored (clamped to 300 s), one warn-log per attempt; 429/5xx/transport errors retryable; digest mismatch + disk-full fatal; 404 permanent — see appendix)
- [ ] Tests passing (written, NOT run — see appendix)
- [ ] Documentation updated (`docs/guide/configuration.md` is outside lane D1's owned files; no retry knobs are user-facing config, so nothing else documented)
- [x] A downloads fixture whose transfer path answers `429` with `Retry-After: 1` is retried on the transfer path and then succeeds (one fixture: `tests/download_retry.rs::retry_after_429_is_retried_then_succeeds`; a bare-`503` fixture covers the 5xx class).
- [x] A `checksum_mismatch` outcome and a `disk_full` outcome are never retried (one fixture each: `tests/download_retry.rs::checksum_mismatch_is_never_retried`, `::disk_full_is_never_retried`).
- [x] A `404` response maps to a permanent failure class, never `network_transient` (one fixture: `tests/download_retry.rs::http_404_is_permanent_never_transient`; wire class is the existing `invalid_request` variant — `crates/api-types` is outside this lane, so no new `permanent` variant was added; flagged for review).

## Verified (wave24 D1, 2026-12-20 — tests written, not run)

All code and tests below were written in worktree `tree/wave24-2026-12-20` and are
UNCOMMITTED and UNRUN (no cargo/clippy/rustfmt gates were run per lane rules;
`rustfmt` was applied to the owned files only). Validation happens in the review
session.

- `crates/server/src/downloads/state.rs`
  - `RETRY_BASE`/`RETRY_CAP`/`RETRY_MAX`/`RETRY_AFTER_MAX` constants and the pure,
    clock-free policy fn `retry_delay(attempt, retry_after, jitter)` (~:693-711):
    equal-jitter exponential `[step/2, step)` over `1 s × 2^attempt` capped at
    30 s, at most 3 retries (`attempt >= RETRY_MAX` → `None`), a larger
    `Retry-After` wins. `parse_retry_after` (~:687-692): seconds form only,
    clamped to 300 s. `clock_jitter` (~:716-724): wall-clock nanos mixer,
    production jitter source (no `rand` dep).
  - `AttemptFailure` / `AttemptError` (~:728-819): attempt-level failure with
    retry classification, converted to the terminal `Outcome::Failed` via `From`
    — never escapes the seam (no wire/DTO change; `Outcome` variants unchanged).
  - Unit tests (run wherever the module compiles): retry budget, growth, jitter
    spread, Retry-After larger/smaller, parse+clamp (`mod tests`, tail).
- `crates/server/src/downloads/resume.rs`
  - `negotiate_response` (~:76-152): 429/5xx → retryable `network_transient` with
    parsed `Retry-After` (~:106-123); 404 → permanent `invalid_request`, text
    `source not found (HTTP …)` (~:125-133); other 4xx → permanent
    `invalid_request`; anything else → permanent `unknown`; 416/bad-offset/bad-ETag
    → `AttemptError::RetryCold` (outside the backoff budget).
  - `send_get` (~:226+): transport errors → retryable `network_transient`;
    redirect/token failures → permanent `invalid_request`; cancel race →
    `AttemptError::Cancelled`.
  - `open_part`: part-open / prefix-hash failures → permanent `unknown` (were
    misreported `network_transient`).
- `crates/server/src/downloads/fetch.rs`
  - `fetch_one` (~:342-423): nested retry loop — cold-retry passes `[false,true]`
    (RetryCold breaks, budget untouched), retryable failures warn-log
    (attempt/reason/next-delay) then sleep via cancellation-aware `retry_sleep`
    and re-attempt up to `RETRY_MAX`; permanent failures return immediately;
    cancel during sleep → `Cancelled`.
  - Test hook `HONKBOX_TEST_RETRY_SLEEP_MS` (~:330-351): caps the inter-attempt
    sleep in fixtures (read once per process; production default unset) — same
    runtime-env pattern as `HONKBOX_TEST_PART_FAULT_PREFIX`.
  - Stream transport errors → retryable; write errors → disk-full fatal / other
    permanent `unknown`; flush + commit-rename failures → permanent `unknown`.
- `crates/server/tests/download_retry.rs` (NEW): six fixtures over a local
  `TcpListener` harness (module-include header mirrors `download_disk_full.rs`;
  hook arming re-spawns the binary per the in-repo pattern): 429+`Retry-After: 1`
  retry-then-succeed (counter == 2), bare-503 retry-then-succeed,
  checksum-mismatch never retried (counter == 1, sidecars dropped), disk-full
  never retried (counter == 1, `.part` kept), 404 permanent `invalid_request`
  (counter == 1, explicitly ≠ `network_transient`), transport-error retried then
  exhausted (`network_transient`, 2-6 connects).

Open points for review: (1) the permanent-failure WIRE representation — the
failure-class taxonomy (`crates/api-types`) has no `permanent` variant and is
outside this lane, so 404/4xx map to the existing `invalid_request` variant; a
dedicated variant (e.g. `permanent`/`not_found`) would be an additive wire change
for a later lane. (2) `Retry-After` clamped to 300 s (sanity bound against
parking a semaphore slot) — policy number not in the ticket contract. (3) Local
IO failures (part open/flush/hash-prefix/write/commit-rename) moved from
`network_transient` to `unknown` so the retry loop does not spin on non-network
causes — small wire-class behavior change, texts unchanged. (4) `docs/guide/
configuration.md` untouched per lane rules; no user-facing config was added, so
the docs box stays unticked.
