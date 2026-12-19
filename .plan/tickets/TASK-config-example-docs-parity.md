# TASK: align config example/docs with FileConfig surface

Status: done
**Scope:** Align honkbox.example.toml and docs/guide/configuration.md with FileConfig surface + parity guard
Priority: P2
Epic: (none)
Owner: unassigned
Acceptance: `honkbox.example.toml` and `docs/guide/configuration.md` cover every implemented `FileConfig` top-level section and the config-stage env overrides, with a verifiable parity check.
Verification: `bun run audit:config-example`; `rg -n "^\\[(core|server|ledger|auth|safety|python|models|discovery|jobs|swap|artifacts|mesh|apps|tools|licenses|llm|vision|downloads)\\]" honkbox.example.toml`; `bun run check`
Links: `.tmp/research/config-cli-env-surface-2026-12-05.md`; `.tmp/research/config-toml-internal-interfaces-2026-12-05.md`; `crates/server/src/config/file.rs:12-62`; `crates/server/src/config/load.rs:67-274`; `crates/server/src/config/staging.rs:56-145`
Resources: docs/example only; no runtime behavior change beyond optional parity test

## Change

- Expand `honkbox.example.toml` from the current subset (`core/models/discovery/server/auth/tools/apps.comfyui`, `honkbox.example.toml:1-63`) to include commented examples/defaults for every `FileConfig` section: `ledger`, `safety.nsfw`, `python`, `jobs`, `swap`, `artifacts`, `mesh`, `licenses`, `llm`, plus `[[models.entry]]` and `[[auth.scopes]]` / JWT / signed-URL auth knobs already parsed by config (`crates/server/src/config/file.rs:12-62`, `config/auth.rs`, `config/llm.rs`, `config/ledger.rs`, `config/mesh.rs`).
- Expand `docs/guide/configuration.md` to document each section's keys/defaults and the config-stage env overrides (`HONKBOX_GC_*`, `HONKBOX_SWAP_*`, `HONKBOX_VRAM_BUDGET`, discovery/path envs, `HONKBOX_LICENSES_*`, `HONKBOX_LLM_*` incl. spec_decode/moe/kv/prefix, `HONKBOX_QUEUE_WAIT_SECS`, `HONKBOX_LEDGER_*`, `HONKBOX_ARTIFACT_MAX_BYTES`, `HONKBOX_LOG_FILE`), matching the precedence rules in `config/load.rs:67-274` and `config/roots.rs:99-221`.
- Fix the existing small doc gap where queue bound is described mainly via env (`docs/guide/configuration.md:115-118`) while `[server] queue_wait_secs` is the file key (`crates/server/src/config/core.rs:98-116`, `config/file.rs:85-88`).
- Add a lightweight parity guard (test or script) that fails when a top-level `FileConfig` section is missing from `honkbox.example.toml`; keep it narrowly scoped to drift prevention.

## Acceptance criteria

- [x] `honkbox.example.toml` contains commented coverage for every top-level section declared by `FileConfig` (`core`, `server`, `ledger`, `auth`, `safety`, `python`, `models`, `discovery`, `jobs`, `swap`, `artifacts`, `mesh`, `apps`, `tools`, `licenses`, `llm`, `vision`, `downloads`) and mentions scoped auth/JWT/signed-URL/file-only model-entry forms where applicable.
- [x] `docs/guide/configuration.md` documents the same sections and config-stage env overrides with correct defaults/precedence (file then env where implemented; file-only where noted: `[[models.entry]]`, scopes, per-kind ledger maps).
- [x] Queue-bound docs name both `[server] queue_wait_secs` and `HONKBOX_QUEUE_WAIT_SECS` with the same semantics (0 disables, clamp/max as implemented).
- [x] A parity check exists and fails on missing example section coverage for `FileConfig` top-level sections.
- [x] No secret values are added to example/docs; env-var NAME semantics remain explicit.

## Caveats

- `core.data_dir` cannot relocate the config file being read (one-pass); docs must keep this footgun explicit (`config/load.rs:85-129`).
- Some knobs are intentionally file-only (structured model entries/scopes/ledger per-kind maps) and must not be implied as env-configurable.
- Keep examples commented/minimal; do not turn the example into a full production config.

## Non-goals

- No runtime config behavior changes or new config keys.
- No config hot-reload.
- No rename of existing env vars/CLI flags.
- No `-f` alias work.


git issue: 348d23e

**Resolved:** 2026-12-07 registry-driven close: git issue 348d23e (registry tip: 27bf13e9 Konstantin Fedotov Close issue)
