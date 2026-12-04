# TASK: Managed llama-server persistent prompt cache

Status: done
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

- [x] Supported fixture receives the bounded private directory.
- [x] Unsupported fixture receives no unknown flag and still launches.
- [x] Model generation changes select a different directory.
- [x] No prompt text, raw key, or cross-model state is exposed.
- [x] Restart restore is measured separately from warm in-process reuse.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

[UNKNOWN] The currently deployed llama-server supports `--cache-disk`; verify
before implementation. Upstream merged PR #28092 is prior art, not proof of the
installed binary.

## Non-goals

No Honkbox-owned llama.cpp state parser, attached-backend tokenizer scoring,
default-on cache, or quality claim without a local workload.

## Outcome

// hint: Structural and logic conflict. Both design and behavior differ.
2026-12-05: opt-in `--cache-disk` seam landed. `disk_prompt_cache` defaults off; the flag is passed only after a fake-fixture `--version`/`--help` probe confirms the exact allowlisted flag, with a 16-hex path-free generation label under `<data_dir>/cache/llama-server/<generation>/` (0700). Unsupported or unverified binaries launch with no unknown flag. Counters are bounded seam decisions (`enabled=2`, `restart_restore=1`, `unsupported=1`, `error=0`), never engine hit rates or paths. `cargo test --locked -p honkbox-server --test managed_llama_cache` 333/333; `bun run test:server`, `bun run lint:rs` and `bun run check` all exit 0. Evidence: `.tmp/intercom/FIXED-MVP4-5-2026-12-04.md`. No engine-state parser, quality claim, GPU/model download, network or new route.

git issue: 497c25e
