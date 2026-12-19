# TASK: Joint voice pipeline admission

Status: in-progress
Priority: P1
Epic: epic-audio-streaming
Owner: p1-lane
Acceptance: one admission decision acquires STT + LLM + TTS demand before the
first audio frame; never-fitting demand returns 503 with a named reason and
transient contention returns bounded 429/queue, with no mid-turn slot failure.
Idle-hold timeout is visible in `/v1/memory`, and every terminal path releases
exactly the acquired demand.
Verification: `cargo test --locked -p honkbox-server --test voice_admission`;
`cargo test --locked -p honkbox-residency`; `bun run codegen:check`;
`bun run check`
Links: `.tmp/research/realtime-voice-pipeline-2026-11-26.md` §§2, 5;
`TASK-audio-residency-contention-policy.md`; `TASK-llm-keepalive-knob.md`;
`TASK-inference-cache-correctness.md`; `crates/residency/src/lib.rs`
Resources: test-local `Ledger`; stub STT/LLM/TTS holders; no audio hardware,
model, GPU, fixed port, or global singleton

## Change

- Resolve the triple demand from one immutable profile and acquire it before
  stream start; refuse the whole turn when any member cannot be admitted.
- Extend the keepalive pattern to audio workers with an operator idle timeout;
  publish the held bytes/kind through the existing memory readout.
- Release on cancel, disconnect, timeout, and failure with RAII-style guards;
  never start a later stage after an earlier stage lost its lease.

## Parallel/resource contract

Every test owns its ledger, holders, and temp roots. No process-global slot,
shared worker session, wall-clock ordering assumption, or fixed port.

## Non-goals

No second scheduler, per-utterance re-admission, provider work, device AEC, or
claim of sub-second latency without a measured harness.

## Outcome

written, UNVERIFIED (no build/test by operator order)

- `crates/residency/src/multi_lease.rs`: joint admission primitive
  `Ledger::try_acquire_joint(&[Member])` — every member is checked and
  committed under ONE ledger lock (all-or-nothing; `JointError::Oversized`
  names the member and the binding dimension, `Busy` for contention), plus
  `MultiLease` (drops each member lease exactly once) and
  `Ledger::join_leases` for the queued path.
- `crates/server/src/routes/voice_admission.rs`: one immutable
  `VoiceProfile` (STT + LLM + TTS demands, queue wait, idle hold) resolves
  the triple; `acquire_voice` takes the fast path or waits in the ledger's
  bounded per-kind queues (one `Ticket` per member, cancelled on drop) for
  at most `queue_wait`. Refusals: `voice_demand_never_fits` (503),
  `voice_admission_busy` (429 with `Retry-After`), `voice_turn_cancelled`
  (stream closed while queued). No stage starts before the whole triple is
  held; `VoiceLease` drops the joint lease and its readout row on every
  exit path.
- Idle hold: `DEFAULT_IDLE_HOLD` (60 s) is the keepalive pattern for the
  audio workers; the held kinds/bytes/idle window are published through the
  existing `GET /v1/memory` as the additive `voice_holds` array
  (`VoiceHold` DTO in `crates/api-types/src/api/runtime.rs`).
- Tests written, UNRUN: `crates/server/tests/voice_admission.rs` (7 tests,
  each owning its `Ledger`), 2 unit tests in `multi_lease.rs`.

Finalization commands:

- `cargo test --locked -p honkbox-residency`
- `cargo test --locked -p honkbox-server --test voice_admission`
- `cargo test --locked -p honkbox-server --test capabilities` (readout
  shape untouched there; `voice_holds` is on `/v1/memory` only)
- `cargo clippy --workspace --all-targets -- -D warnings`
- `bun run codegen` then `bun run codegen:check`

Known risks / gaps:

- The profile is a code constant, not yet an `[voice]` config block: the
  "operator" idle timeout and demand values are fixed (`VoiceProfile::DEFAULT`)
  until a config knob is added; no realtime route calls `acquire_voice` yet
  (the transport is owned by the envelope/stream tickets).
- Default profile: STT/TTS ride the CPU-only `rag` bucket (as the audio
  routes do), the LLM slot is the only GPU claim, so a default one-slot box
  admits one voice turn and 429s the second.
- Queued joint waiters hold the members already granted while the rest wait
  (fixed STT, LLM, TTS order, so identical profiles cannot deadlock each
  other; two different member orders could).
- `voice_holds` is a process-wide readout (like the job registry); the
  contract test serializes the tests that assert on it.
- `packages/web-ui/src/gen/` untouched (codegen owed at finalization).

git issue: 69b1c1a

## Verified (2026-12-19) — scoped gates, dev checkout

Status stays `in-progress`: the ticket Verification commands `bun run codegen:check` and
`bun run check` (plus finalization commands `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --locked -p honkbox-server --test capabilities`, and the broad
`cargo test --locked -p honkbox-server`) are outside light-gate scope and were not run.
The scoped residency and `voice_admission` suites are green; this ticket has no acceptance
checkboxes, and the header Acceptance statements are covered by the passing tests below.

| Gate | Exit | Result |
|---|---:|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 4 crate patches + 12 repo patches already applied (0 applied now, 0 deferred) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-residency` | 0 | lib 77 passed; 0 failed; 0 ignored (includes `multi_lease::tests::joint_busy_and_oversized_commit_nothing`, `joint_gpu_grant_never_double_books_a_device`, `joint_grant_holds_every_member_and_releases_all_on_drop`); `lease_fuzz` 2 passed; 0 failed; doc-tests 0 |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test audio_contention --test voice_admission` | 0 | `audio_contention` 683 passed; 0 failed; 1 ignored; `voice_admission` 688 passed; 0 failed; 1 ignored (all 7 voice tests passed) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox metrics` | 0 | 16 passed; 0 failed; 0 ignored; 756 filtered out |
| `bun run plan:index:validate` | 0 | validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

Corrected/confirmed file:line evidence on current master:

- `crates/residency/src/multi_lease.rs:119` `Ledger::try_acquire_joint`, `:181`
  `Ledger::join_leases`, `:176` returns `MultiLease`; re-exported at
  `crates/residency/src/lib.rs:56` (`pub use multi_lease::{JointError, Member, MultiLease};`).
  The earlier scope citation `crates/residency/src/lib.rs:185-188` is `Demand::with_affinity`
  (generic demand builder, not voice admission); the queued path entry point is
  `enqueue_with_demand` at `crates/residency/src/lib.rs:997`.
- `crates/server/src/routes/voice_admission.rs:38` `VoiceProfile` (DEFAULT at `:53-74`,
  members `:77-92`), `:193` `voice_holds`, `:211` `VoiceLease` (Drop `:241-248`),
  `:253` `acquire_voice`, `:259` `ledger.try_acquire_joint(&members)`, `:297-302`
  `wait_in_queue` (enqueue `:334`, poll `:354`, `join_leases` `:368`, cancel `:370-372`,
  queue-wait timeout `:373-377`).
- `/v1/memory` exposure: `crates/server/src/routes/runtime.rs:335`
  (`voice_holds: super::voice_admission::voice_holds()`), DTO
  `crates/api-types/src/api/runtime.rs:194,197,199`.
- Tests: `crates/server/tests/voice_admission.rs` first test starts at `:116` (`#[test]`) /
  `:117` (`one_decision_acquires_the_whole_triple_before_any_frame`); the assertion at `:199`
  (`refusal.reason(), "voice_admission_busy"`) is inside the test starting at `:186` (`#[test]`) /
  `:187` (`contention_with_no_wait_is_a_bounded_429_that_queues_nothing`). Full test set at
  `:117,148,187,216,239,274,295` (7 tests). In-module `multi_lease.rs` tests are in
  `crates/residency/src/multi_lease.rs:196-310`.

Disclosed gates NOT run this lane: `bun run codegen:check`, `bun run check`,
`cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --locked -p honkbox-server --test capabilities`, full
`cargo test --locked -p honkbox-server` (all outside light-gate scope / owed by finalization).
