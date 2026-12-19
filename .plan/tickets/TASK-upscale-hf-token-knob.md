<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-hf-token-knob

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** done
**Follow-up:** host scoping is tracked by BUG-download-bearer-host-scoping (an `Authorization` header must not be forwarded to a redirect host that is not the provider).
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add outbound HF token knob for gated weight repos: send_get does bare client.get with no Authorization ever attached (downloads/resume.rs:147-158); URL is the public resolve endpoint (downloads/manager.rs:509-510, bases downloads/state.rs:29-31); no HF_TOKEN/bearer knob in the download stack (inbound Bearer hits are API-key middleware only). Gated repos (ByteDance-Seed, kopper) 401/403 into generic Outcome::failed. Add env Bearer knob scoped to huggingface.co, or document scoped manual-drop plus expected_sha verification (manager.rs:1096-1150 resolves published checksums). Ground: upscale-video-seam-answers-2026-12-04.md U8-knob, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Outcome:**

- Verified 2026-12-11 on `feat/upscale-hf-rescan-2026-12-11` (master
  451e43f9): the outbound credential knob is `DownloadRequest.token_env`
  (NAME only), resolved at fetch time in `downloads/resume.rs` and sent as
  `Authorization: Bearer <value>`; it is never stored, logged, or echoed.
  `provider_supports` admits it for `hf`, `direct`, `llama_server`, and
  `comfyui_node`, so an upscaler `POST /v1/downloads` (repo/file or URL) can
  use it. No new wiring was needed: the ticket's "no Authorization ever
  attached" gap was closed by TASK-download-options-contract.
- Test `upscaler_download_sends_token_env_bearer_without_leaking`
  (`crates/server/tests/downloads.rs`): an upscaler-kind download with
  `token_env` carries the bearer exactly once and leaks the sentinel into
  neither the DTO nor the surviving sidecars.
- Docs: `docs/guide/configuration.md` states the gated-weight procedure
  (`token_env` naming e.g. `HF_TOKEN`; published/caller sha256 still
  enforced) and the manual-drop alternative into
  `models/sd/upscale_models/`.
- Host-scoping the header to `huggingface.co` was not added: the knob is an
  explicit operator choice per request (not an implicit HF_TOKEN), and
  scoping would break the documented direct/llama-server bearer use. The
  ticket offered scoping or documentation; documentation was chosen.
- `cargo test --locked -p honkbox-server --test downloads upscaler` EXIT 0
  (5 passed / 0 failed).

**Acceptance Criteria:**

- [x] Implementation complete (existing `token_env` path covers upscaler downloads)
- [x] Tests passing
- [x] Documentation updated
