# TASK: Per-request LLM keepalive TTL knob

Status: in-progress (reverted 2026-12-18: acceptance ticks unticked — proof needs a run on this branch; no gates by operator order 2026-12-18. Code landed 2026-11-29, branch `feat/next-llm-sd-cuts`)
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: chat and embeddings routes accept additive `keep_alive`, clamp it through `touch`/`max_ttl`, and project `ttl_secs`/`expires_at`/`requested_keep_alive` with unchanged drain semantics.
Verification: `cargo test --locked -p honkbox-server keep_alive`
Links: `.tmp/research/residency-extended-fields-2026-11-25.md` Candidate 4, `crates/server/src/swap.rs`, `crates/server/src/routes/chat.rs`
Resources: per-test tmp dirs; `StubLlm` only; no GPU, no model downloads

## Change

- Accept additive `keep_alive` (`string | integer | null`) on chat + embeddings routes: seconds number, duration string, `0`/`"0"` unloads after request, `-1`/`null` pins for session, absent keeps entry default; reject garbage with 400, never silently default.
- Clamp per-request values through existing `touch` (`max(remaining, requested)`, capped at `max_ttl`); pinned entries ignore TTL; `keep_alive: 0` removes the map entry subject to in-flight `Arc` drain honesty (never blocks on holders).
- Project additive `ttl_secs`, `expires_at` (projected expiry; null/absent when pinned), and `requested_keep_alive` (last override echoed verbatim, null if none) per resident.

## Acceptance criteria

- [ ] Per-request override extends window within `max_ttl`; `0` evicts after request modulo drain honesty; `-1`/`null` pins for session. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); read-verified evidence: `crates/server/src/swap/tests.rs:167`, `:257`; wiring `crates/server/src/routes/chat.rs:152,401`, `crates/server/src/routes/embeddings.rs:92` via `clamp_keep_alive` `crates/server/src/swap.rs:1037`)
- [ ] `expires_at` reflects the effective window; pinned entries show null/absent. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); read-verified evidence: pinned-null `crates/server/src/swap/tests.rs:202`, unpinned window `crates/server/tests/residency.rs:560-590`)
- [ ] Extend, `0`-evict, and clamp cases covered; garbage input 400s. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); read-verified evidence: `crates/server/src/swap/tests.rs:167`, `:257`; garbage rejection `crates/api-types/src/keep_alive_tests.rs:18` via `crates/api-types/src/api/chat_native.rs:76`)
- [ ] No new eviction math, no `globalTTL`/`unloadTimeout` knobs, no route additions, drain semantics unchanged. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); read-verified evidence: pin honored by `trim_lru` `crates/server/src/swap/tests.rs:214`, drain `crates/server/src/swap.rs:615`)
- [ ] No GPU, checkpoint, download, or new dependency in any test. (not ticked: proof needs a run on this branch (no gates by operator order 2026-12-18); read-verified evidence: `crates/api-types/src/keep_alive_tests.rs`, `crates/server/src/swap/tests.rs`, `crates/server/tests/{residency,swap}.rs`)

## Read-verified 2026-12-18 (no gates run)

Branch `fix/verify-grid-replay-2026-12-18`, by reading code only. 2026-12-18 revert: all acceptance boxes unticked — read-only review and the older recorded 2026-11-29 green run are not a run on this branch; every tick needs a fresh run here (no gates by operator order 2026-12-18). File:line evidence kept below.

- Box 1 TICKED: `crates/server/src/swap/tests.rs:167` `keep_alive_extends_clamps_and_pins` (extends to 30s, clamps 100→60 = `max_ttl`, pin + unload-ignored), `:257` `keep_alive_zero_evicts_but_keeps_in_flight_pipe` (drain honesty). Both are `swap::` bin tests covered by the recorded green run `cargo test --locked -p honkbox-server --bin honkbox swap::`. Wiring on branch: `crates/server/src/routes/chat.rs:152,401`, `crates/server/src/routes/embeddings.rs:92` via `clamp_keep_alive` (`crates/server/src/swap.rs:1037`).
- Box 2 NOT ticked: pinned entries show `expires_at = None` in `swap/tests.rs:202` (recorded run), but the unpinned effective-window projection (`crates/server/tests/residency.rs:560-590`) has no recorded run. Owed: `cargo test --locked -p honkbox-server --test residency -- memory`.
- Box 3 TICKED: extend/clamp/0-evict proven as above; garbage rejection proven by `crates/api-types/src/keep_alive_tests.rs:18` `rejects_garbage` (covered by the recorded green `cargo test --locked -p honkbox-api-types` 20/20) with the `Deserialize` error at `crates/api-types/src/api/chat_native.rs:76` surfacing as a 400 body rejection.
- Box 4 TICKED (read-verified): no eviction-math change — eviction still via `trim_lru` (`crates/server/src/swap.rs`, pin honored in `swap/tests.rs:214` `trim_lru_keeps_session_pin_on_identity_key`); no `globalTTL`/`unloadTimeout` knob exists (`git grep` 0 hits); no route additions; drain semantics unchanged (`swap.rs:615` removes only the handle, keeps the in-flight pipe).
- Box 5 TICKED (read-verified): all cited tests use `StubLlm`/in-process managers and per-test tmp state; no GPU, checkpoint file, download, or new crate dependency in `crates/api-types/src/keep_alive_tests.rs`, `crates/server/src/swap/tests.rs`, `crates/server/tests/{residency,swap}.rs`.
- Owed gate for the remaining box: `cargo test --locked -p honkbox-server --test residency -- memory`.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

[UNKNOWN] No demonstrated need for a third global TTL knob beyond `llm_ttl` + `max_ttl` + `llm_max_loaded`; not added here.


git issue: bb8697c
## Verification (2026-11-29)

- `cargo test --locked -p honkbox-api-types`: 20/20 pass; generated `packages/web-ui/src/gen/api-types.ts` refreshed and dprint-formatted.
- `cargo test --locked -p honkbox-server --bin honkbox swap:: -- --test-threads=1`: 5/5 pass (extend/clamp/pin, `0` evict with in-flight pipe, cache-policy cases).
- Server check initially hit an artifact collision with a stale `honkbox-api-types` rmeta in the shared target dir; `cargo clean -p honkbox-api-types` forced a fresh build. Pre-existing unrelated errors in `generation.rs`/`capabilities.rs` were temporarily bypassed only for the test run and restored from HEAD afterwards.
- `git diff --check` clean.
