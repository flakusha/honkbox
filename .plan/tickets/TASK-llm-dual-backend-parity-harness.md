# TASK: Dual-backend parity harness — llama.cpp as validation fast-path

Status: proposed
Priority: P1
Epic: epic-ash-server-wiring
Owner: unassigned
Acceptance: same GGUF+prompt through ash AND llama.cpp within calibrated
bounds; refusal surfaces match advertisements; rows recorded per triple.
Verification: opt-in real-checkpoint legs (no CI downloads); test:server
contract legs; sister-lane rows cited (format owned there).
Links: DECISIONS §1.2; epic-ash-llm-e2e steps 5-6; PLAN-ash-default §3;
INTERVIEW M4/M16. Resources: operator checkpoint types (D2).

## Change

- Reuse scripts/llm-bench KLD harness + ash recovery_harness.rs arms.
  Calibrate llama-vs-llama bound FIRST, then ash-vs-llama KLD + greedy
  token agreement on recorded triples (qwen35 + qwen4exp minimum).
- Contract per backend: chat/stream/cancel, capabilities truthfulness,
  sampler refusals (grammar/json/tools refuse by name on ash,
  sampling.rs:77-81) — asserted equal to advertised refusal surface.
- App-level role (D3): queuing/admission/load-balancing/async rows on
  llama path as oracle; recorded as app rows, not tok/s races.

## Acceptance criteria

- [ ] Calibrated bounds recorded; agreement green >=1 real ckpt/family.
- [ ] Ash-vs-llama refusal diff is explicit reviewed list (M16 tabletop).
- [ ] Runs pre-flip and on post-flip rehearsal build.

## Outcome

(pending)

git issue: f13e7a2
