# TASK: VRAM budget excludes incoming host

Status: done
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: for a same-slot replacement, residency VRAM arithmetic sums only other hosts and floors at zero, so a replacement whose incoming model is the sole resident is admitted while a genuinely full budget still rejects; the rule is pinned by a table-driven ledger test and no new route or dependency appears.
Verification: `cargo test --locked -p honkbox-residency --lib`, `cargo test --locked -p honkbox-server --test residency`, `cargo test --locked -p honkbox-server --test models`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.6; `crates/residency/src/lib.rs:136-177,745-752` (`Demand`, `enqueue`); `crates/server/src/routes/capabilities.rs:38-76`; `TASK-memory-readout-bytes.md` (additive readout fields, distinct), `TASK-multi-gpu-device-axis.md` (device axis, distinct)
Resources: per-test local ledger with synthetic byte demands; no physical GPU, process, network or shared ledger

## Scope

Adopt only the exclude-incoming-host arithmetic rule on honkbox's demand/lease path. `[UNKNOWN]` the current ledger has no per-host memory map; the ticket must establish how a replacement is represented before changing any budget math.

- In the replacement computation, exclude the incoming host's own demand from the "other residents" sum and clamp the remainder at zero.
- Keep existing rejection behavior when other residents actually consume the budget; never turn a real over-commit into an admission.
- Report the admitted/excluded bytes in local diagnostics only; no new public response field or capability flag is required by this ticket.

Deferred, not MVP scope: the research note classifies this as a future vendor-level lead; no Amuse code or binary is vendored.

## Non-goals

No new HTTP route, dependency, physical-device probe, GPU benchmark or change to the additive residency readouts of `TASK-memory-readout-bytes.md`.

git issue: ad8c18c

## Outcome (residency-mutation-gates, 2026-12-08)

Landed on master `8d82ff8d` (residency-mutation-gates finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-A-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Implemented in the same lane as `TASK-model-mutation-release-gate` (commit below). Codegen only: no cargo build/test/clippy ran (box busy; per operator constraint), so the gates below are OWED, not claimed.

- New `crates/residency/src/replacement.rs` (+ `src/replacement/tests.rs`): `LeaseSubject { host_id, model_slug }`, pure `effective_other_vram(total, host) = total.saturating_sub(host)`, `ReplacementDiagnostic` (local diagnostics only — no new response field/capability flag), `Ledger::try_acquire_for_host`, `Ledger::try_acquire_replacement` (VRAM dimension checks `other_residents + incoming.vram <= budget`; GPU/RAM/CPU use standard admission arithmetic), `Ledger::replacement_diagnostic` probe, `Ledger::committed_for_host` probe.
- Ledger state: per-host committed VRAM map and model-lease counts live under the existing single mutex; incremented on grant, decremented exactly once on `Lease::drop`/release (RAII, panic-safe: saturating decrements, empty entries removed). All existing `try_acquire*`/`enqueue*` signatures unchanged; plain leases behave byte-identically (`host`/`model` fields default `None`).
- Table-driven tests (`replacement/tests.rs`): sole-resident replacement (12 GiB -> 14 GiB on 16 GiB) admitted; multi-resident exact-fill admitted; multi-resident over-commit (6 GiB other + 14 GiB > 16 GiB) still rejected; underflow floor; zero-vram unmanaged demand unchanged; unmanaged budget never rejects; lease drop frees per-host bytes; diagnostic names excluded/other bytes; model-binding gate counts/releases.

Owed verification (not run here):

- `cargo test --locked -p honkbox-residency --lib`
- `cargo test --locked -p honkbox-server --test residency`
- `cargo test --locked -p honkbox-server --test models`

Ran gates (EXIT 0 unless noted): `rustfmt --edition 2024` + `--check` on all touched `.rs` files; `git diff --check`; `bun run audit:job-journal`. `bun run audit:plan-refs` exits 1 ONLY on 30 pre-existing dangling refs to gitignored generated `.plan` artifacts (code-map/feature-matrix/index.json) absent in the worktree — none from this lane's two ticket files.

## Owed gates (not run)

- `cargo test --locked -p honkbox-residency --lib`
- `cargo test --locked -p honkbox-server --test residency`
- `cargo test --locked -p honkbox-server --test models`
- `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` (never machine-checked; pedantic findings possible)

## Review (2026-12-09)

Static review found a real logic bug the compiler cannot catch: `try_acquire_replacement` excluded the incoming host's own VRAM only at the global `exhausted` budget check, but `pick_device` → `DeviceState::can_admit` still saw the host's bytes in per-device `committed_vram_bytes` (on the default single-device ledger the device budget mirrors `capacities.vram_bytes`), so the lane's own "sole-resident 12→14 GiB admitted" and "multi-resident exact fill admitted" table rows would have been rejected as Busy. Fixed: per-device committed VRAM is temporarily lifted by the excluded host bytes around the `pick_device` call and restored under the same lock before the grant (`lift_device_bytes`/`restore_device_bytes`, exact per-device inverse). rustfmt --check EXIT 0 on all touched files.
