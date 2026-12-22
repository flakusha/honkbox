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

Scope-check 2026-12-22 (wave1 P1-3/P2-4): SCHEDULE-READY after the P0-3 options prereq; overlaps P0-3, not P1-1(a)/(b) except for the shared qwen35 loader file. Current state verified on master: crates/server/src/backends.rs:284 Ash arm still calls AshLlmPipeline::load (eager dispatch) for every family, while the lazy seam exists unused by the server at crates/ash-backend/src/llm.rs:901-923 (load_lazy_with_options + Qwen4LoadOptions::default()). The ticket change is bounded to backends.rs:254-289 selection. Sequencing: P0-3 prereq adds cpu_moe to Qwen4LoadOptions (FEAT-llm-ash-config-capabilities Change item 1) through the same llm.rs options seam, so land that type change first (or land this ticket with default options and thread cpu_moe in P0-3); do not run both lanes in the same wave on llm.rs. Spike-or-accept: default (i) ACCEPT eager qwen35 as the server path is already pre-decided in this ticket with explicit deferral wording, satisfying acceptance box 3 without a spike unless the offload P2 lane is pulled forward. P1-1(a) embed packing touches llm/qwen35/loader.rs, which this ticket does not modify (selection only), so no direct conflict beyond wave ordering.

git issue: 2ba4a20
