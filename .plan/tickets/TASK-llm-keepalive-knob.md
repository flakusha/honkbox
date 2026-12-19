# TASK: Per-request LLM keepalive TTL knob

Status: in progress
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

- Box 1 TICKED [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]: `crates/server/src/swap/tests.rs:167` `keep_alive_extends_clamps_and_pins` (extends to 30s, clamps 100→60 = `max_ttl`, pin + unload-ignored), `:257` `keep_alive_zero_evicts_but_keeps_in_flight_pipe` (drain honesty). Both are `swap::` bin tests covered by the recorded green run `cargo test --locked -p honkbox-server --bin honkbox swap::`. Wiring on branch: `crates/server/src/routes/chat.rs:152,401`, `crates/server/src/routes/embeddings.rs:92` via `clamp_keep_alive` (`crates/server/src/swap.rs:1037`).
- Box 2 NOT ticked: pinned entries show `expires_at = None` in `swap/tests.rs:202` (recorded run), but the unpinned effective-window projection (`crates/server/tests/residency.rs:560-590`) has no recorded run. Owed: `cargo test --locked -p honkbox-server --test residency -- memory`.
- Box 3 TICKED [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]: extend/clamp/0-evict proven as above; garbage rejection proven by `crates/api-types/src/keep_alive_tests.rs:18` `rejects_garbage` (covered by the recorded green `cargo test --locked -p honkbox-api-types` 20/20) with the `Deserialize` error at `crates/api-types/src/api/chat_native.rs:76` surfacing as a 400 body rejection.
- Box 4 TICKED (read-verified) [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]: no eviction-math change — eviction still via `trim_lru` (`crates/server/src/swap.rs`, pin honored in `swap/tests.rs:214` `trim_lru_keeps_session_pin_on_identity_key`); no `globalTTL`/`unloadTimeout` knob exists (`git grep` 0 hits); no route additions; drain semantics unchanged (`swap.rs:615` removes only the handle, keeps the in-flight pipe).
- Box 5 TICKED (read-verified) [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]: all cited tests use `StubLlm`/in-process managers and per-test tmp state; no GPU, checkpoint file, download, or new crate dependency in `crates/api-types/src/keep_alive_tests.rs`, `crates/server/src/swap/tests.rs`, `crates/server/tests/{residency,swap}.rs`.
- 2026-12-18 reconciliation: the "TICKED" labels above for boxes 1/3/4/5 were reverted by the 2026-12-18 reconciliation below; those boxes are unticked pending the owed gates (no gate ran for this ticket).
- Owed gates (all three; also listed at lines 65-67): `cargo test --locked -p honkbox-server keep_alive`, `cargo test --locked -p honkbox-server --test residency -- memory`, `cargo test --locked -p honkbox-api-types`.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

[UNKNOWN] No demonstrated need for a third global TTL knob beyond `llm_ttl` + `max_ttl` + `llm_max_loaded`; not added here.


git issue: bb8697c
## Verification (2026-11-29)

- `cargo test --locked -p honkbox-api-types`: 20/20 pass; generated `packages/web-ui/src/gen/api-types.ts` refreshed and dprint-formatted.
- `cargo test --locked -p honkbox-server --bin honkbox swap:: -- --test-threads=1`: 5/5 pass (extend/clamp/pin, `0` evict with in-flight pipe, cache-policy cases).
- Server check initially hit an artifact collision with a stale `honkbox-api-types` rmeta in the shared target dir; `cargo clean -p honkbox-api-types` forced a fresh build. Pre-existing unrelated errors in `generation.rs`/`capabilities.rs` were temporarily bypassed only for the test run and restored from HEAD afterwards.
- `git diff --check` clean.

**Resolved:** 2026-12-18 registry-driven close: git issue hash unknown [superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`, not closed]

## Reconciliation 2026-12-18 (wave5, no gates run)

NO gates were run in this wave (no cargo/build/test/git commands).

- Contradiction found: `Status: Done` (line 3) while all five acceptance boxes (lines 20-24) are unticked, and the 2026-12-18 note (line 28) says ticks were reverted because no gates ran on this branch. Historical evidence exists only in `## Verification (2026-11-29)` (lines 43-48): recorded `cargo test --locked -p honkbox-api-types` 20/20 pass and `cargo test --locked -p honkbox-server --bin honkbox swap:: -- --test-threads=1` 5/5 pass; those are recorded on an earlier run, not on this branch.
- Changed: `Status: Done` -> `Status: in-progress`. Boxes left unticked (no fresh executed evidence here; operator order: no gates 2026-12-18). Prior dated history preserved unchanged.
- Code-read evidence (read-only verification against worktree source):
  - `keep_alive` additive field and garbage rejection (`Deserialize` error text): `crates/api-types/src/api/chat_native.rs:76,143`; rejects-garbage test: `crates/api-types/src/keep_alive_tests.rs:18`.
  - Clamp-to-`max_ttl` helper `clamp_keep_alive`: `crates/server/src/swap.rs:1037`; advice resolution `advice_from`: `crates/server/src/swap.rs:1025`.
  - Route wiring: chat `crates/server/src/routes/chat.rs:152,401` (import :24); embeddings `crates/server/src/routes/embeddings.rs:92,119` (import :19).
  - Projection fields `requested_keep_alive`/pinned state/expiry: `crates/server/src/swap.rs:279-281,330-335,587,822`; `keep_alive: 0` eviction/drain comment: `crates/server/src/swap.rs:609-627`.
  - Tests read: `crates/server/src/swap/tests.rs:167` (`keep_alive_extends_clamps_and_pins`, pinned-null `expires_at` at :202, pin honored by `trim_lru` at `:214` `trim_lru_keeps_session_pin_on_identity_key`), `:257` (`keep_alive_zero_evicts_but_keeps_in_flight_pipe`); unpinned expires_at/window assertions: `crates/server/tests/residency.rs:543-596` (`memory_readout_fields`, expiry check `:568`, pinned-no-expiry `:589`).
- Exact owed gate commands:
  - `cargo test --locked -p honkbox-server keep_alive`
  - `cargo test --locked -p honkbox-server --test residency -- memory`
  - `cargo test --locked -p honkbox-api-types`

## Reconciliation 2026-12-18 (wave7, no gates run)

NO gates, builds, tests, cargo/bun runs, or git commands were run for this edit.

- Contradiction fixed: the Read-verified 2026-12-18 block (lines 30, 32, 33, 34) labeled boxes 1/3/4/5 "TICKED" while the acceptance boxes (lines 20-24) are unticked and line 35 says those labels were reverted. Amended each in place with a bracketed supersession note; old -> new:
  - `- Box 1 TICKED:` -> `- Box 1 TICKED [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]:`
  - `- Box 3 TICKED:` -> `- Box 3 TICKED [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]:`
  - `- Box 4 TICKED (read-verified):` -> `- Box 4 TICKED (read-verified) [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]:`
  - `- Box 5 TICKED (read-verified):` -> `- Box 5 TICKED (read-verified) [superseded by the 2026-12-18 reconciliation below; box unticked pending the owed gates]:`
- Contradiction fixed: line 36 listed one owed gate while lines 65-67 list three. Old: "- Owed gate for the remaining box: `cargo test --locked -p honkbox-server --test residency -- memory`." -> new: "- Owed gates (all three; also listed at lines 65-67): `cargo test --locked -p honkbox-server keep_alive`, `cargo test --locked -p honkbox-server --test residency -- memory`, `cargo test --locked -p honkbox-api-types`."
- Contradiction fixed: line 51 read "**Resolved:** 2026-12-18 registry-driven close: git issue hash unknown" while `Status:` is `in-progress`. Old -> new: "**Resolved:** 2026-12-18 registry-driven close: git issue hash unknown [superseded by the 2026-12-18 reconciliation below: `Status:` is `in-progress`, not closed]".
- `Status: in-progress` and all five acceptance boxes are unchanged (none ticked). No gate command text or recorded result was altered; the summary line's owed-gate count was corrected to match the canonical three-gate list at `:65-67`; prior dated history and both reconciliation blocks are preserved.
- Owed gates (NOT run):
  - `cargo test --locked -p honkbox-server keep_alive`
  - `cargo test --locked -p honkbox-server --test residency -- memory`
  - `cargo test --locked -p honkbox-api-types`
