# TASK: Joint voice pipeline admission

Status: proposed
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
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

git issue: 69b1c1a
