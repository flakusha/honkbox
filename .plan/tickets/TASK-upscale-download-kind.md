<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-download-kind

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add DownloadKind::Upscaler plus metrics 5th slot: extend DownloadKind in crates/api-types/src/api/downloads.rs:12-22, map Upscaler to models/upscale_models in target_dir (crates/server/src/downloads/manager.rs:365-376), add 5th KIND_LABELS entry and kind_slot arm in crates/server/src/downloads/metrics.rs:8,18-25 (currently fixed at 4, exhaustive match goes non-exhaustive otherwise). Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 1. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

Implemented 2026-12-11 (lane `feat/upscale-dlkind-2026-12-11`): the R8
"deferred per design" was scope-only, not a verdict — the ground docs
recommend this slot (upscale-models section 5 pickup 2, claim-check seam 1/4).
Path deviation from the Summary: `Upscaler` maps to
`models/sd/upscale_models`, NOT the literal `models/upscale_models`, because
the managed scan roots (`config/roots.rs:append_managed_roots`) register
`models/sd` as a `ComfyUI` base while no root covers `models/upscale_models`;
only `sd/upscale_models` hits the registry `upscale_models` category and the
rescan hook. Alternatives considered: literal ticket path (rejected —
unscanned dead weight, invisible to `resolve_upscaler`), relying on
ComfyUI-root manual drops (status quo, kept working; the slot is additive).
UI picker (`packages/web-ui/src/downloads.ts:18 KINDS`) still lists four —
follow-up, API path unblocked.

**Outcome:**

- `DownloadKind::Upscaler` (`api-types/src/api/downloads.rs`, serde
  `upscaler`, appended last so slots 0-3 are unchanged) with the
  five-modality doc correction.
- `target_dir` arm → `models/sd/upscale_models` (`manager.rs`); `KIND_LABELS`
  5th `upscaler` + `kind_slot` arm 4 (`metrics.rs`).
- Test `upscaler_download_lands_in_scanned_upscale_models_slot`
  (`server/tests/downloads.rs`): cold-fetch via local fixture, asserts bytes
  at `sd/upscale_models/<name>`, no `models/upscale_models` created, and the
  `kind="upscaler"` exposition series. Execution owed: shared-registry
  bindgen/syn env breakage blocks every `honkbox-server` build (see evidence).
- Docs: `docs/guide/configuration.md` download namespace 4 → 5.
- Generated drift owed: `api-types.ts` regenerated via the sanctioned
  `cargo test -p honkbox-api-types` export; `openapi.json` regen needs a
  server build (`codegen-openapi-check.ts` runs `cargo run -p honkbox-server`),
  blocked by the same env failure — rerun `bun run codegen:check` when green.

**Acceptance Criteria:**

- [x] Implementation complete
- [ ] Tests passing (written; execution env-blocked, see evidence)
- [x] Documentation updated

Deferred 2026-12-19: tests are written but execution is env-blocked (quiet cargo slot) per the box itself.
