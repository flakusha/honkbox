# BUG: external_process cancel is marker-only; drain join can hang past deadline (RF-F4)

Status: done (2026-12-13)
- Verified: `cargo test --locked -p honkbox-external-tools` (206 passed / 0 failed, 13 ignored); `cargo test --locked -p honkbox-server --bin honkbox idol` (11 passed / 0 failed — full-target idol run blocked twice by /tmp ENOSPC link Bus error on unrelated integration targets, bin scope is the idol scope); `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` 0; `cargo fmt --check -p honkbox-external-tools` 0; `bun run plan:index:validate` PASS.
Priority: P1
Epic: epic-external-tools
Owner: unassigned
Acceptance: cancelling a supervised external process (`external_process::run`) terminates its whole process group promptly — the same SIGTERM-grace-then-SIGKILL path as the deadline kill — instead of merely writing a cancel marker file and running until the job deadline (up to 15 min for the splat turntable render). The marker is still written for cooperative children and `RunResult.cancelled` observability. RF-F4 folded in: after the group is killed, the stdout/stderr drain threads are joined with a bounded wait, so a grandchild holding a pipe open cannot hang `run()` past deadline+grace; the group SIGKILL plus the bound guarantee return. Distinguished by test: cancel during a sleeper child returns far before the deadline, and a grandchild-holds-pipe fake returns within deadline+grace+margin.
Verification: `cargo test --locked -p honkbox-external-tools` (full); `cargo test --locked -p honkbox-server idol`; clippy `-D warnings` and fmt on touched crates; `bun run plan:index:validate`.
Links: `crates/external-tools/src/external_process.rs:86-88,131-169,190-198`; `crates/external-tools/src/material_generator.rs:9-13,105`; `crates/external-tools/src/material_generator/tests.rs:249-272`; `crates/external-tools/src/splat_turntable.rs:260-296`; `crates/server/src/routes/idol/bundle.rs:62-76`; `crates/server/src/routes/idol/tests.rs:411-443`; `.tmp/intercom/WORKORDER-kill-on-cancel-2026-12-12.md`.
Resources: fake sleeper/grandchild shell+python children on unix; no real vendor binary, GPU, or network needed.

## Evidence

- Supervisor poll loop (`external_process.rs:138-143`) writes the cancel marker and keeps polling; only the deadline branch (`144-157`) calls `kill_group`. A binary that never reads the marker (Material Maker is the documented case) runs to its deadline after cancel.
- Idol turntable render deadline is 15 min (`splat_turntable.rs:264`); cancelling mid-render therefore waits for the fake/real renderer to notice `cancel` or the quarter-hour deadline. The ffmpeg pack has the same flaw at 120 s with `cancel: None`.
- Drain joins (`external_process.rs:160-161`) are unbounded `join()`s over `recipe::drain` (`read_to_end`, `recipe.rs:223-227`). A grandchild inheriting stdout keeps the pipe open after the direct child is reaped (deadline SIGKILL covers only the direct child when there is no setsid session, and TERM-ignoring grandchildren survive the group TERM), so `run()` hangs past deadline+grace — RF-F4.
- `material_generator` module docs honestly admit the weakness (B2, `material_generator.rs:9-13`) and its cancel test pins it (`tests.rs:249-272`: "if kill-on-cancel is ever implemented this fails by design — update doc + test together then").

## Fix

- Extract one `terminate_group` helper (TERM group → 5 s grace polling `try_wait` → SIGKILL group + direct child → `wait`) shared by the deadline and cancel triggers; on first cancel observation, write the marker, then terminate.
- Bound the drain joins (2 s overall budget, `is_finished` polling, detach on timeout) so RF-F4 grandchildren cannot hang the supervisor.
- Update B2 docs in `material_generator` and invert its cancel test to assert a fast kill; audit all `run_process` consumers (10 modules — see workorder) and the idol fake, which stays valid (TERM kills the marker-polling fake, same error naming).

## Non-goals

- Parallel marker-only loops that do not use `external_process::run` stay unchanged with their structured stage-boundary result contracts: `blender_assets::run_recipe`/`wait_with_cancel` and `scene_render::wait`. Their python recipes write structured cancelled results at boundaries; killing Blender mid-stage would break that contract. (Doc drift at `blender_assets.rs:402-403` claiming kill-on-cancel for that loop is pre-existing and flagged in the workorder, not fixed here.)
- `sherpa_diar` passes a hard-false cancel flag (`sherpa_diar.rs:208`); making diarization cancellable is a separate consumer change.


git issue: 3284f5d
