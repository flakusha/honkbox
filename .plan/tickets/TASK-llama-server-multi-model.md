# TASK: Multi-model managed llama-server — design

Status: proposed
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
carries a single `model` direct path (`ManagedAppConfig.model: PathBuf`,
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

git issue: 2d3abbb
