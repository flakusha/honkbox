<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-rescan-assert

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Assert-only: upscaler download targets land under a scanned root. Rescan hook already fires per committed file via rescan_signal (crates/server/src/downloads/manager.rs:55-59) into routes/catalog.rs:42-49; no new wiring, add a test asserting models/upscale_models targets trigger rescan. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 4. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Outcome:**

- Verified 2026-12-11 on `feat/upscale-hf-rescan-2026-12-11`: no new wiring
  was needed. `DownloadManager::rescan_signal` is notified on every committed
  file (`downloads/fetch.rs`) and `routes::rescan_on_downloads` consumes it;
  `DownloadKind::Upscaler` targets `models/sd/upscale_models`, inside the
  managed `models/sd` ComfyUI scan root.
- Test `upscaler_download_fires_rescan_and_registry_sees_it`
  (`crates/server/tests/downloads.rs`): after a committed upscaler download
  the rescan signal fires, `honkbox_registry::scan_roots` reports the file as
  category `upscale_models` with slug
  `comfy:upscale_models/RealESRGAN_x4plus_anime_6B.pth`, and
  `routes::refresh_catalog` yields a `ModelKind::Upscaler` entry at the
  downloaded path - the kind/path `resolve_upscaler` matches on (its 400/501
  arms are already covered by `crates/server/tests/images.rs`).
- `cargo test --locked -p honkbox-server --test downloads upscaler` EXIT 0
  (5 passed / 0 failed).

**Acceptance Criteria:**

- [x] Implementation complete (assert-only; no wiring change)
- [x] Tests passing
- [x] Documentation updated (ticket Outcome; no user-facing surface changed)
