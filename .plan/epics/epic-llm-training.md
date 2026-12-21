# EPIC: LLM training support and tool-call research model

**Status:** done
Child evidence (2026-12-19): 2 child tickets - 2 done (all children done).
**Priority:** P1
**Effort:** Large
**Type:** epic
**Tags:** llm, training, tools, discovery
**Owner:** unassigned
**Overview:** Train, merge, register and serve a small tool-call model for the loop-lore discovery loop through a trainer-profile sibling of the Fizgig job lifecycle.
Research: `.tmp/research/llm-training-support-2026-11-30.md`,
`.tmp/research/discovery-toolcall-research-model-2026-11-30.md`,
`.tmp/research/llm-support-local-roster-2026-11-24.md`

## Scope

Make honkbox able to train, merge, register and serve a small model tuned for
the loop-lore discovery/tool-call loop, without a second job runner. The train
route is a trainer-profile sibling of Fizgig (`POST /v1/train`) that composes
the existing Fizgig lifecycle (`probe -> 202 -> lease -> supervisor stages ->
cancel -> bundle -> GC`) with the `python_sidecar` child invocation. Serving is
the existing `/v1/chat/completions` path: the merged GGUF registers like any
other model; no adapter hot-swap.

Dataset export, the per-decision eval harness, and the 270M/4B training runs
are loop-lore-owned; honkbox owns the route, provenance, the smoke-eval gate,
the audio attachment kind, and the model registration.

## Ordered dependencies

1. `FEAT-llm-train-route.md` (P1, not started): `POST /v1/train`, `llm-sft` profile,
   allowlists, lease, bundle, manifest. Prerequisite for every training run.
2. `TASK-train-contract-tests.md` (P1, not started): the route matrix; lands with the route.
3. `TASK-train-smoke-eval.md` (P2, not started): T7 in-process eval stage; a broken export
   fails the job instead of shipping.
4. `TASK-toolcall-adapter-provenance.md` (P2, not started): base/adapter/dataset/catalog
   hashes in the job sidecar and registry row.
5. `TASK-gemma4-tool-template-parity.md` (P2, not started): merged GGUF keeps native tool
   tokens through the in-process path.
6. `FEAT-tool-router-model.md` (P2, not started): register the 270M router as an honest
   capability row with per-tool grammar.
7. `FEAT-llm-audio-attachment.md` (P3, not started): audio input chunk kind; the vendored
   `mtmd` already accepts audio bitmaps, the worker contract does not.
8. `TASK-vulkan-llama-opt-spike.md` (P2, parallel, not started): prove Vulkan-native full
   FT through `llama_opt` for the router tier; if it passes, the `llm-opt-vk`
   trainer profile replaces the Python venv for 350M runs.
9. `FEAT-rust-trainer-llama-opt.md` (P2, not started): productize it — `honkbox train`
   subcommand + `crates/llm-train` + a `llama-cpp-4` vendor patch for the
   raw-handle/dataset surface; depends on 8 and on the train route (1).
10. `TASK-train-loss-mask.md` (P2, not started): completion-only masking in the CE forward
    and back (CPU + Vulkan); the Rust trainer ships without it, quality gate
    decides.
11. `TASK-tool-grammar-tier-routing.md` (P2, not started): Tier A routing — named
    `tool_choice` honored, per-tool schema grammar, catalog hash in
    provenance.
12. `TASK-rotation-section-accounting.md` (P2, not started): per-block token accounting and
    rotation-shaped render parity; the serving half of the rotation gap.

## Non-goals

- General chat-model training, frontier distillation, RL/GRPO before the eval
  baseline exists.
- A queue daemon, persistent job registry, multi-user admission, hosted
  trainers, adapter hot-swap, or auto-downloaded weights.
- A second process runner: the train route reuses `supervisor::run`,
  `admission::acquire`, `jobs::write_atomic`, and `python_sidecar`.


git issue: 38b4016

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 12 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
