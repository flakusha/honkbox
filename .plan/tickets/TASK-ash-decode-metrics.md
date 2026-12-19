# TASK: Ash decode observability — counters promoted to metrics

Status: proposed
Priority: P1
Epic: epic-ash-server-wiring
Owner: unassigned
Acceptance: existing counters surface as metrics families + golden test;
zero new ash-backend instrumentation.
Verification: server metrics golden suite (families updated together).
Links: DECISIONS §2; INTERVIEW M3; llm.rs:1084-1098; sequence.rs:79-96;
PLAN-mtp §6.5 r4. Resources: none.

## Change

- Emit drafted, accepted (ratio derived at read), prefill_ms, decode_ms,
  charged host/device bytes (admission + StateBytes totals) from
  ChatResponse counters through existing metrics registry.
- backend_id label (ash-llm vs llama-cpp*) for pre/post-flip comparison;
  family/quant labels only where load path already knows them.
- Missing seam => name it in-ticket; do not instrument speculatively.
  Configured-but-never-drafting MTP reads drafted=0, never absent.

## Acceptance criteria

- [ ] Golden pins names/labels/units; docs surface updated same change.
- [ ] Recorded ash request yields all families; llama rows unchanged.

## Outcome

(pending)

git issue: 5f495ee
