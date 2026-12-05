# TASK: Guard NOTICE vendored-rev drift

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-docs-tooling
Owner: unassigned
Acceptance: `NOTICE` is regenerated so its cargo-about section names `llama-cpp-sys-4`/`llama-cpp-4` 0.12.0, matching `vendor.manifest.toml`; the static "Vendored sources" block in `about.hbs:17-30` is updated to the manifest's current revs; a `notice:check` script runs `bun run notice && git diff --exit-code -- NOTICE` and is chained into `bun run check` (after `codegen:check`, same pattern); the CI `notice` job calls the same script instead of only generating the file. A future rev/version bump that forgets to regenerate NOTICE now fails locally and in CI. No dependency, license-policy, rev or version change.
Verification: `bun run notice:check` (requires the CI-pinned cargo-about 0.9.3); `bun run check`
Links: `.github/workflows/ci.yml:254-272`; `package.json:31,78-79`; `about.hbs:17-30`; `NOTICE:8198-8199,10100-10101,13698-13711`; `vendor.manifest.toml:31-34,59-64,96-103`; `TASK-vendor-llama-cpp-sys-bump-0.12.0.md` (procedure, not a guard)
Sources: `.tmp/research/vendor-applied-state-bump-contract-2026-12-05.md` §§4,6,9
Resources: cargo-about + the already-pinned vendor scratch; no new tool or network fetch.

## Scope

- Regenerate `NOTICE` from the current 0.12.0 pins; today's generated cargo-about section still reports 0.11.0 (`NOTICE:8198-8199,10100-10101`) although `vendor.manifest.toml:59-64` pins 0.12.0. The static block at `NOTICE:13698-13711` mirrors `about.hbs:17-30`, so update both together.
- Add `notice:check` next to `codegen:check` in `package.json:79` and add it to the `check` chain at `package.json:31`, using that gate's `git diff --exit-code` pattern.
- Replace the CI job's bare generate step (`.github/workflows/ci.yml:271-272`) with the same check so CI fails on drift instead of silently rewriting the file.

## Non-goals

- No vendor rev/crate bump, no patch edits, no applied-ledger assertion, no change to accepted license expressions (`about.toml`), and no expansion of the static block to every crate tarball or nested rev.
- No change to `bun run deny` / `bun run spdx` policy or to the NOTICE format beyond rev/version sync.
