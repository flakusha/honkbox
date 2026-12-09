# TASK: Gate `lint:padding` in `bun run check`

<!-- markdownlint-disable MD013 -->

Status: done (2026-12-09; `lint:padding` already wired into the `check` chain with a zero-violation baseline; only the stale AGENTS.md claim fixed)
Priority: P3
Epic: none
Owner: unassigned
Acceptance: `bun run lint:padding` (scripts/check-padding.ts, one blank line after every multiline TS statement) runs as part of `bun run check` immediately after `bun run lint`, exits 0 over the whole repo (`scripts` + `packages/web-ui/src`, `gen/` and `*.test.ts` exempt), and AGENTS.md no longer claims the gate is unwired. The file-size budget gates (`size` / `size:strict`) stay opt-in and out of `check`.
Verification: `bun run lint:padding`, `bun run format`, `bun run lint`, `bun run typecheck`, `bun run test:unit`, `bun run hooks:check`, `bun test --isolate scripts/pre-commit-hook.test.ts`, `bun run plan:index:check`, `bun run plan:index:validate`
Links: `scripts/check-padding.ts`, `package.json` (`check` chain), `AGENTS.md` (Runtime/Tooling Preferences)
Resources: tooling/docs only; no runtime, GPU, port, DB, or network change.

## Scope

- Keep `&& bun run lint:padding` in the `package.json` `check` chain (already present at master `e542a176`; baseline run reports `0 padding site(s) need a blank line`).
- Fix the stale AGENTS.md sentence that said "neither is in `bun run check` yet": state that `lint:padding` is gated while the size budgets remain opt-in for existing files.
- No change to `scripts/check-padding.ts` (its `gen/` exemption already covers generated `packages/web-ui/src/gen/`), no generated-file edits, no cargo gates.

## Outcome

Done 2026-12-09 (chore/ts-padding-lint-gate-2026-12-09). Fresh-master baseline: `lint:padding` exit 0, 0 violations — the wiring was already in the `check` chain, so only the AGENTS.md doc line was corrected. Bun gates all exit 0: format, lint, typecheck, test:unit, lint:padding, hooks:check; pre-commit hook test 17 passed / 0 failed. `size` / `size:strict` deliberately untouched.
