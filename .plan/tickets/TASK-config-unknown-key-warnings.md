# TASK: warn on unknown config keys during load

Status: Done
**Scope:** Warn on unknown/typoed honkbox.toml keys during config load
Priority: P3
Epic: (none)
Owner: unassigned
Acceptance: `config::load` reports unknown/typoed `honkbox.toml` keys as warnings with path and key name, without breaking existing valid configs.
Verification: `cargo test --locked -p honkbox-server config::` (add unknown-key warning cases); `bun run check`
Links: `.tmp/research/config-cli-env-surface-2026-12-05.md`; `.tmp/research/config-toml-internal-interfaces-2026-12-05.md`; `crates/server/src/config/file.rs:12-62`; `crates/server/src/config/staging.rs:82-93`; `crates/server/src/config/load.rs:67-274`
Resources: `crates/server/src/config/*` tests only; no config schema break

## Change

- Detect unknown keys/sections when staging `honkbox.toml` (`crates/server/src/config/staging.rs:82-93` parses `FileConfig` with no `deny_unknown_fields`; `crates/server/src/config/file.rs:12-62` and nested file structs are permissive).
- Emit a structured warning through the existing config warning path (`config::load` returns `warnings`; `main` logs them) naming the config file path and the unknown key/section (e.g. `[server] queeu_wait_secs`).
- Keep load successful for unknown keys in this pass (non-breaking). Do not add hard rejection by default.

## Acceptance criteria

- [ ] An unknown top-level section or unknown key in a known section produces a warning containing the config path and unknown key name.
- [ ] Known valid configs (including existing example-shaped configs) load with the same effective settings as before.
- [ ] Unknown-key warnings are surfaced in the `LoadedConfig.warnings` path already emitted by serve/startup command flows.
- [ ] Tests cover at least one unknown top-level key and one unknown nested key; tests assert load still succeeds and warning text is actionable.
- [ ] No secret values are logged; warning includes only key/path metadata.

## Caveats

- This is warning-first for compatibility; a later strict mode (`deny_unknown_fields` or opt-in strict parse) can be filed separately after rollout confidence.
- Serde default-permissive structs may require `serde_ignored` or equivalent deserialization plumbing; implementation must preserve existing field defaults.
- Per-kind/structured sections with intentionally flexible shapes need case-by-case handling; do not silently change semantics.

## Non-goals

- No hard-fail on unknown keys by default.
- No breaking change for existing operator configs.
- No config schema renames.
- No runtime hot-reload.


git issue: 57f62ab

**Resolved:** 2026-12-07 registry-driven close: git issue 57f62ab (registry tip: 3747e15a Konstantin Fedotov Close issue)
