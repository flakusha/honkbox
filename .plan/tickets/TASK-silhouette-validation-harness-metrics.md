<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Silhouette IoU / contour Chamfer / boundary F-score harness, metrics only

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-17; all acceptance boxes verified by scoped gates; downloads capability test drift fixed, `cargo test --locked -p honkbox-server --test capabilities downloads_capability_rows_are_honest` EXIT 0; full `bun run test:server` not run)
- Verified: `cargo fmt --all -- --check` EXIT 0; `cargo check --locked -p honkbox-server --all-targets` EXIT 0; `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0; `cargo test --locked -p honkbox-server --test silhouette_metrics` EXIT 0 (11 passed / 0 failed, post-review contract fixes). Original `--bin honkbox silhouette` does not reach this test-only `#[path]` module.
Priority: P2
Epic: epic-model-feedback
Owner: unassigned
Acceptance: the harness reports silhouette IoU, contour Chamfer, boundary F-score and mask-area ratio with the declared τ, working resolution, alignment matrix and both input digests; `incomparable` is a first-class outcome and no pass/fail threshold is asserted.
Verification: `cargo test --locked -p honkbox-server --test silhouette_metrics` (the module is test-only; `--bin honkbox silhouette` does not reach it), `bun run test:server`
Links: `.tmp/research/procedural-modeling-image-reference-maps-2026-12-13.md` (§8 harness, §7.2 verdicts), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C37), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§5 area-D gap: no contour/silhouette/shape-validation ticket)
Resources: small reference/render mask fixtures with known alignment; no estimator weights, no corpus

## Context

`[FACT]` No contour, silhouette or shape-validation ticket exists. `[INFERENCE]` Metrics are contract work;
thresholds are not, because τ must come from a labelled reference corpus that does not exist. `[UNKNOWN]` Which
silhouette **source** is used (matting sidecar, segmenter, or an edge filter) is OD-28, and where the report
lives is OD-15.

## Change

- Report silhouette IoU, contour Chamfer, boundary F-score and mask-area ratio.
- Every report carries the declared τ, working resolution, alignment matrix and both input digests.
- `incomparable` (missing camera, missing reference mask, mismatched resolution) is a first-class outcome and
  never a pass.
- The report never says "matches".
- An estimated map entering the pipeline is a first-class artifact with its own sha256 and estimator pin.

## Acceptance criteria

- [x] All four metrics are reported with the declared τ, working resolution, alignment matrix and both input digests.
- [x] `incomparable` is returned for a missing camera, a missing reference mask and a mismatched resolution, and is never a pass.
- [x] No report string claims a match; the verdict vocabulary is `consistent` / `outline_differs` / `incomparable`.
- [x] The harness report type has no threshold field (asserted by a fixture that constructs a report and checks its fields), while the declared τ is reported as a metric input.
- [x] An estimated map entering the pipeline carries its own sha256 and estimator pin.

## Non-goals

- No depth/normal/segmentation producer (OD-13/OD-14, `RecKind` wire change), no reprojection metric, no
  conditioning path, no canny/edge producer before OD-28 names a consumer.
- The metric harness asserts no threshold: τ comes from a labelled reference corpus that does not exist yet, and
  the ticket names that measurement.
