# TASK: Multi-model managed llama-server — design

Status: done
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: a design decision (this ticket's Outcome) for serving more than one model through managed `llama-server` instances: per-model config entries vs model-switching on one instance, `-hf <repo>` passthrough vs direct `--model` paths, port allocation, per-model mmproj — with capabilities/residency honesty. Design only; no implementation in the filing lane.
Verification: design review; future implementation gates per Outcome
Links: `FEAT-cli-app-manager.md`, `FEAT-llama-server-client-backend.md`, `TASK-llama-server-attach.md`, `TASK-llama-vulkan-default-downgrade.md`, `.tmp/intercom/FIXED-llama-default-downgrade-2026-12-11.md`, `crates/server/src/config/apps.rs`, `crates/server/src/downloads/adapters.rs` (`llama_server` source-spec parser: `-hf <repo>:<quant>`, `--hf-repo` + quant)

## Context

After `TASK-llama-vulkan-default-downgrade` (2026-12-11), the managed
external `llama-server` is the supported Vulkan LLM route under default
builds. Today exactly ONE managed instance exists: `[apps.llama_server]`
carries a single `model` direct path (`ManagedAppConfig.model: Option<PathBuf>`,
`crates/server/src/config/apps.rs`). Operators wanting a second model must
run a BYO attached server via `[tools] llama_server_url`. llama-server
itself supports `-hf <repo>[:quant]` (HF hub refs) and per-instance
`--mmproj`, `--port`, `--ctx-size`, `--n-gpu-layers` — none of which the
managed config can express per-model today (the downloads-side
`llama_server` adapter already parses `-hf` specs for acquisition).

## Design questions (answer in Outcome before any code)

- Shape: `[[apps.llama_server.models]]` per-model entries (name, model
  source, mmproj, ctx/gpu-layers overrides, embedding?) vs one instance
  with runtime model-switching (restart-on-switch semantics, cache loss).
- Model source: direct `--model <abs path>` only (today), `-hf <repo>`
  passthrough (who owns download admission/cache), or both behind one
  typed source spec.
- Ports: ephemeral-per-instance (today's `port = None` behavior) vs pinned
  per entry; conflict detection at config load.
- mmproj: per-model explicit path vs sibling discovery per model file;
  vision capability advertisement per entry, never instance-wide guesses.
- Residency: each live instance books ledger VRAM (two 35 GB models must
  not both claim the single GPU silently); `max_loaded`-style bound?
- Capabilities/routing: `/v1/capabilities` per-model backend rows
  (`llama-server-managed` per entry id?), request model field routing to
  the owning instance, loud 400 for unconfigured model names.

## Non-goals

No implementation in the filing lane. No router/proxy invention beyond the
existing app-manager + attached-client seams. No auto-download policy
change: `-hf` passthrough still goes through operator config, never
request input.

## Outcome (design decision, 2026-12-20)

Design only — no code touched in this slice. Seams read (read-only):
`crates/server/src/config/apps.rs:75-106` (single `ManagedAppConfig`:
`model: Option<PathBuf>`, `port: Option<u16>` at `:90`, `mmproj: Option<PathBuf>`
at `:103` documented as sibling `mmproj*.gguf` discovery, `n_ctx`/`n_gpu_layers`/
`threads`/`embedding` overrides), `ManagedAppsConfig:137-140` (one
`llama_server` entry), `crates/server/src/downloads/adapters.rs:41-215`
(typed `LlamaSource` parser: `-hf <repo>:<quant>`, `--hf-repo` + `--hf-file`,
`-mu`/`--model-url`, exactly-one-mode enforcement),
`crates/server/src/apps.rs:394-407` (each managed start takes its own
`admission::acquire*` lease on `ResourceKind::Llm`),
`crates/server/src/llm_attached.rs:24` (`MANAGED_BACKEND_ID =
"llama-server-managed"`), `crates/server/src/routes/capabilities.rs:239-245`,
`crates/server/src/main.rs:940-969` (managed vs `[tools] llama_server_url`
ownership exclusivity).

1. **Shape — per-model config entries, one supervised instance per entry.**
   `[[apps.llama_server.models]]` (id, source, mmproj, ctx/gpu-layers/threads,
   embedding) replaces the single flat `model`; each configured entry is its own
   supervised `llama-server` child. Runtime model-switching on one instance is
   rejected: a switch means a restart, so every switch drops that instance's
   KV/prompt cache and its in-flight requests, and the switch must be
   coordinated with the admission lease — a per-entry instance keeps lifecycle,
   health budget, and lease one-to-one with the model it serves. Tradeoff
   accepted: N resident processes instead of one, bounded by the residency
   answer (5). One supervised instance per configured entry is the bounded
   direction.
2. **Model source — one typed source spec covering both; acquisition never
   request-driven.** Each entry carries a typed source: `path` (direct
   `--model <abs path>`, today's behavior) or `hf` (`-hf <repo>:<quant>`), parsed
   by the existing `llama_server` adapter (`downloads/adapters.rs:41-215`,
   exactly-one-mode rule reused, not reimplemented). `-hf` acquisition runs
   through the existing downloads/adapter path and operator config only, never
   request input; an entry whose model is unavailable fails by name (start
   error naming the entry id and its spec) instead of triggering an implicit
   request-time download.
3. **Ports — ephemeral per instance by default, optional pinned per entry.**
   Default stays today's `port = None` (OS ephemeral, `apps.rs:90`) so N entries
   cannot collide; a per-entry `port` is allowed for operators who need stable
   endpoints, and config load rejects duplicate pinned ports and pins that
   collide with a reserved/occupied port rather than failing later at start.
4. **mmproj — per-model explicit path preferred; sibling discovery per model
   file only when unambiguous.** Each entry resolves its own `--mmproj`:
   explicit `mmproj` on the entry wins; otherwise sibling `mmproj*.gguf`
   discovery is scoped to that entry's model file and used only when exactly one
   candidate matches (absent or ambiguous ⇒ no `--mmproj`, entry is text-only).
   Vision capability is advertised per entry from that resolution result, never
   as an instance-wide guess.
5. **Residency — every live managed instance books its own ledger demand/lease;
   no silent double-booking.** Each entry's start takes its own admission lease
   on `ResourceKind::Llm` (`apps.rs:394-407` already acquires one per start) with
   a per-entry demand derived from that entry's overrides, so two large models
   cannot both claim one GPU silently. The bound is the existing ledger capacity
   (`LedgerConfig`/`admits`) plus an explicit `max_loaded`-style cap on
   concurrently live managed entries; over-bound starts are refused with the
   existing admission semantics (bounded queue, then 429 `gpu_slot_busy` /
   `queue_timeout`; 503 only for demand that can never fit) naming the entry,
   never queued silently behind an invisible lease.
6. **Capabilities/routing — per-entry rows and per-entry routing.**
   `/v1/capabilities` emits one backend row per configured entry
   (`llama-server-managed` + entry id, plus the embed row for embedding entries)
   advertising that entry's own capability set; a request's `model` field routes
   to the owning entry's instance, and an unknown/unconfigured model name
   returns a loud named 400 (naming the requested model and the configured entry
   ids). Attached `[tools] llama_server_url` behavior is unchanged — it stays the
   BYO single-endpoint ownership mode, still mutually exclusive with managed
   ownership (`main.rs:940-969`).

Non-goals/verification for this design slice: no router/proxy invention beyond
the existing app-manager + attached-client seams, no request-driven `-hf`
download, no new DTO/codegen here. Future implementation must add its own tests
and gates (config-load rejection for duplicate pinned ports and ambiguous
mmproj, per-entry capability rows and named-400 routing, per-entry lease booking
and the `max_loaded` refusal) before any box is ticked.

git issue: 2d3abbb
