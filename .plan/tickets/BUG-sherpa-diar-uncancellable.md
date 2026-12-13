# BUG: sherpa_diar passes a hard-false cancel flag; diarization is supervisor-uncancellable

Status: done (2026-12-13)
- Verified: `cargo test --locked -p honkbox-external-tools` (207 passed / 0 failed, 13 ignored, incl. new `cancelling_a_hanging_adapter_returns_far_before_the_deadline`); `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` 0; `cargo fmt --check -p honkbox-external-tools` 0; `bun run plan:index:validate` PASS.
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: `sherpa_diar::diarize` accepts the caller's cancel flag (`cancel: &AtomicBool`, the sibling external-tools entry-point shape) and forwards it to the `external_process::run` supervisor call, so cancelling during a diarization run terminates the adapter's process group promptly under kill-on-cancel (marker write, SIGTERM, grace, SIGKILL) instead of running to the 120 s deadline. A test with a fake long-running adapter child proves a cancel issued mid-run returns far before the deadline. No other hard-false sites are changed: the five 15 s version-probe sites in external-tools and the documented-deliberate server sites are audited and listed in the workorder, not fixed here.
Verification: `cargo test --locked -p honkbox-external-tools` (full); clippy `-D warnings` and fmt on `honkbox-external-tools`; `bun run plan:index:validate`.
Links: `crates/external-tools/src/sherpa_diar.rs:193-209`; `crates/external-tools/src/external_process.rs:86-92`; `crates/external-tools/src/splat_turntable.rs:267,287`; `crates/server/src/routes/idol/bundle.rs:62-81`; `.tmp/intercom/WORKORDER-sherpa-cancel-2026-12-12.md`; `.tmp/intercom/WORKORDER-kill-on-cancel-2026-12-12.md:76,178`.
Resources: fake shell adapter child (`exec sleep 30`) on unix, following the external_process cancel test pattern; no real sherpa-onnx adapter, model, GPU, or network needed.

## Evidence

- `sherpa_diar.rs:208` passes `&std::sync::atomic::AtomicBool::new(false)` — a fresh flag dropped at the end of the call expression, which nothing can ever set. `diarize` takes no cancel parameter at all, and its `RunRequest.cancel` is `None`, so neither the flag channel nor the marker channel can stop a run early.
- The only bounds on a diarization run today are the adapter finishing or the 120 s `DEFAULT_DEADLINE` kill (line 46).
- Every sibling external-tools entry point (`blender_rigging::run`, `external_edit::run`, `external_upscale::run`, `imagemagick::run`, `material_generator::run`, `model_bundle::validate`, `polyhaven::fetch`, `splat_turntable::run`, `svg_generator::run`) takes `cancel: &AtomicBool` and forwards it to `run_process`. Server job runners bridge the jobs-registry `CancellationToken` into such a flag with a watcher thread (idol bundle, panorama job).
- `diarize` has no production caller today (only its own tests call it; the server diarization route uses the in-process audiocpp engine), so the fix is the signature/forwarding change plus tests — a future server caller bridges its job token the same way idol does.
- Kill-on-cancel landed in `cf408aec3` (`BUG-external-process-cancel-marker-only`), whose landing notes recorded this hard-false flag as a residual defect.

## Fix

- Add `cancel: &AtomicBool` to `diarize` and pass it to `run_process` instead of the fresh hard-false flag.
- Set `RunRequest.cancel: Some(cwd.join("cancel"))` for sibling parity, so the supervisor writes the marker before terminating the group and a cooperative operator adapter can exit at its stage boundary during the grace.
- Update the existing test callers and add a cancel test: fake adapter `exec sleep 30`, cancel set from a thread after 120 ms, assert `diarize` fails fast (< 5 s) against the 120 s deadline.

## Non-goals

- The five standalone 15 s version-probe hard-false sites (`external_edit::version`, `external_upscale::probe`, `imagemagick::probe`, `material_generator::probe`, `svg_generator::probe`): bounded probes whose APIs take no cancel flag and have no job context to thread one from. Audited in the workorder; revisit only if a caller needs probe cancellation.
- Server hard-false sites that are documented deliberate (CLI `generate` with nobody to cancel; the non-interruptible images-edit job) stay as they are.
- No server call site is added: no route calls `sherpa_diar::diarize` today.


git issue: 8179feb
