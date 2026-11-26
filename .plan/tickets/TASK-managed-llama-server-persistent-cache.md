# TASK: Managed llama-server persistent prompt cache

Status: proposed
Priority: P1
Epic: epic-persistent-inference-cache
Owner: unassigned
Acceptance: when the deployed llama-server binary verifiably supports disk prompt caching, Honkbox configures one bounded private cache directory per model generation and reports engine-owned hit/restore metrics; unsupported versions keep current behavior.
Verification: `cargo test --locked -p honkbox-server --test managed_llama_cache`; `bun run test:server`; `bun run lint:rs`; documented local version probe with no CI model download
Links: `.tmp/research/persistent-inference-cache-approach-2026-11-29.md` §7.3; `TASK-inference-cache-correctness.md`; `TASK-llm-prefix-kv-reuse.md`; `FEAT-llama-server-client-backend.md`; `crates/server/src/apps.rs:485-625`
Resources: fake binary/help fixtures and per-test data dirs; no GPU, model download, or network

## Change

- Probe the deployed binary's help/version and record the exact supported flag.
- Pass an allowlisted cache-directory option under
  `<data_dir>/cache/llama-server/<model-generation>/` only when verified.
- Keep llama.cpp's native format and identity validation; Honkbox does not
  deserialize or reinterpret engine state.
- Bound directory growth through engine options where available and expose
  bounded hit/restore/error counters without prompt or key labels.
- Unsupported flag/version is a named no-op with current launch behavior.

## Acceptance criteria

- [ ] Supported fixture receives the bounded private directory.
- [ ] Unsupported fixture receives no unknown flag and still launches.
- [ ] Model generation changes select a different directory.
- [ ] No prompt text, raw key, or cross-model state is exposed.
- [ ] Restart restore is measured separately from warm in-process reuse.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

[UNKNOWN] The currently deployed llama-server supports `--cache-disk`; verify
before implementation. Upstream merged PR #28092 is prior art, not proof of the
installed binary.

## Non-goals

No Honkbox-owned llama.cpp state parser, attached-backend tokenizer scoring,
default-on cache, or quality claim without a local workload.

git issue: 497c25e