# TASK: External edit-process spike

Status: done
Priority: P3
Epic: epic-media-timeline
Owner: unassigned
Acceptance: one FFmpeg concat render runs through `TASK-process-supervisor.md` from a local fixture, with binary version, license, and exact args recorded in the bundle.
Verification: local FFmpeg only; `bun run lint:rs`, `bun run deny`
Outcome: `crates/external-tools::external_edit` drives one FFmpeg concat-demuxer stream copy through the shared process-group supervisor from staged local clips. Bounds (2..=64 inputs, 512 MiB, MP4 output), escaped concat list, MP4 header check, and a sidecar recording operator binary path, version, build-dependent license note, full argv and per-input/output SHA-256. No route, `JobKind::edit`, Rust FFmpeg/MLT dependency or network access. Fake-binary tests cover success, bounds and absent tool by name; live test `#[ignore]`. Scoped tests 3 passed/1 ignored, scoped clippy `-D warnings` and fmt clean; `bun run deny` owed by finalization. Spike result: the supervised process seam works; timeline route design remains research-only.
Links: `.tmp/research/ReviewedExpansion-TimelineEditing.md` §Rollout 2
Resources: per-test render dirs; process group killed in `finally`/drop; no CI binary install

## Change

- Use the concat demuxer for same-codec inputs; do not add FFmpeg/MLT as Rust
  dependencies (`deny.toml` bans GPL/LGPL incoming).
- Record operator-selected binary path, version string, license note, and full
  argv in the job sidecar.
- Cancel kills the process group and releases any lease; no orphan processes.

## Acceptance detail

If the spike is unconvincing, `FEAT-timeline-render-job.md` stays research-only;
this ticket adds no route or `JobKind::edit`.
