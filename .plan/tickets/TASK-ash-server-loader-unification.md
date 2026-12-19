# TASK: Server loader unification — load vs load_lazy_with_options per family

Status: proposed
Priority: P0
Epic: epic-ash-server-wiring
Owner: unassigned
Acceptance: backends.rs selects loader per family from config; defaults
byte-identical; qwen35-lazy spike-or-accept decided+recorded.
Verification: cargo test -p honkbox-server --features ash-llm;
-p honkbox-ash-backend --features ash-llm; golden-logits absent-vs-default.
Links: DECISIONS §2; PLAN-ash-offloading §6 P1 (backends.rs:265-284);
llm.rs:853-934. Resources: synthetic fixtures only.

## Change

- backends.rs:254-289: qwen4exp -> load_lazy_with_options (child b options);
  qwen35 -> load; unknown arch refuses by name (cf. llm.rs:867-874).
  Keep with_prefix_cache_budget identical in both arms.
- qwen35 dense has no lazy loader — decide in-ticket: (i) ACCEPT eager as
  server path (only future consumer is offload P2, deliberately last);
  (ii) SPIKE <=2d lazy dense loader behind llm.rs:857-866, promote only on
  measured per-token read cost at 8 GiB floor. Default: (i).

## Acceptance criteria

- [ ] qwen4exp lazy+options, qwen35 eager, unknown arch named-refused.
- [ ] Golden logits identical absent-vs-explicit-default (both families).
- [ ] Spike-or-accept verdict recorded with numbers or explicit deferral.
- [ ] Llama/attached/managed/stub arms untouched.

## Outcome

(pending)

git issue: 2ba4a20
