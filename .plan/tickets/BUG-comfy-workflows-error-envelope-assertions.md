# BUG: comfy_workflows tests assert plain-text errors routes no longer return

<!-- markdownlint-disable MD013 MD034 -->
Status: done
Priority: P1
Epic: epic-comfyui-managed-runtime
Owner: unassigned
Acceptance: `cargo test --locked -p honkbox-server --test comfy_workflows` exits 0 with the error-body contract made explicit (see Decision needed below); no other test in the suite changes result.
Verification: `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo test --locked -p honkbox-server --features no-vulkan-tests --test comfy_workflows`
Links: `crates/server/src/routes/apps/support.rs`, `crates/server/src/routes/openai_constraints.rs`, `crates/server/src/routes/apps/workflow_run.rs`, `crates/server/tests/comfy_workflows.rs`
Resources: none; existing fake-ComfyUI fixtures only

## Problem

`cargo test --locked -p honkbox-server --test comfy_workflows` exits 101 with
exactly 3 failures, all of the same shape: the test asserts the error body is
the bare plain-text message, while the route returns the JSON OpenAI error
envelope. Observed by the user (twice, identical failure set on re-run after an
unrelated fix); confirmed statically at base commit `716ea472` — this is a
master-side break from an earlier lane, not a regression from the codegen wave
(see Evidence).

The three assertions (line numbers at `716ea472`; `2080`/`2447`/`2869` at the
codegen-wave tip `79d7bb2a`, same assertions):

- `crates/server/tests/comfy_workflows.rs:2083` —
  `assert_eq!(text, "output does not match its declared container")`
  (`audio_without_container_magic_never_publishes`)
- `crates/server/tests/comfy_workflows.rs:2450` —
  `assert_eq!(text, "output does not match its declared container")`
  (`video_without_container_magic_never_publishes`)
- `crates/server/tests/comfy_workflows.rs:2872` —
  `assert_eq!(text, expected, "{name}")` (`expected` is a bare message such as
  `"slot generated_gain_db expects i64"`)

Evidence at `716ea472`:

- `crates/server/src/routes/apps/support.rs:31-33`: the doc comment on
  `text_response` reads "Error body in the documented `OpenAI` envelope
  (status codes unchanged)", and the body delegates to
  `crate::routes::openai_constraints::openai_error_response(status, message, None)`.
- `crates/server/src/routes/openai_constraints.rs:28-31`:
  `openai_error_response` builds an `OpenAiError` and returns
  `json_response(status, body)` — i.e. a JSON envelope, not plain text.
- The producers the tests exercise already route through that helper, e.g.
  `crates/server/src/routes/apps/workflow_run.rs:631-634` returns
  `text_response(StatusCode::BAD_GATEWAY, "output does not match its declared container")`
  for the container-magic failures.
- The codegen wave did not touch any of this: `git diff 716ea472..79d7bb2a`
  over `crates/server/src/routes/apps`,
  `crates/server/src/routes/openai_constraints.rs`, `crates/api-types`, and
  `crates/server/src/routes.rs` is empty.

## Root-cause hypothesis

The assertions are stale relative to an earlier envelope migration of the apps
routes: `text_response` now emits the documented OpenAI JSON envelope
(status codes and messages unchanged), but the three `comfy_workflows`
assertions still compare the whole body against the bare message string.
Whether the envelope or plain text is the *contract* for these routes is not
decided by this ticket — see Decision needed.

## Decision needed

Which body shape is the contract for the apps/comfy workflow error routes?

- **Option A (preferred if the envelope is the contract):** update the three
  assertions to parse the JSON envelope and assert the message inside it
  (e.g. `body["error"]["message"]`), keeping the status assertions. Pointer:
  the `support.rs:31` doc comment calls the envelope "documented" and notes
  status codes unchanged, which reads as an intentional migration the tests
  were not updated for.
- **Option B (only if plain text was the contract):** revert the apps error
  path (`support.rs` `text_response` and its callers) to bare-text bodies.
  Pointer needed before choosing this: a named consumer or doc that specifies
  plain-text errors for these routes. None was found when filing; `grep` the
  route docs/OpenAPI surface for the apps error responses before deciding.

Do not decide unilaterally if the evidence stays ambiguous — record the
decision and its pointer in this ticket when made.

## Decision: Option A (recorded 2026-12-18)

The envelope is the contract for the apps/comfy workflow error routes. Both
pointers confirmed on master `f0eaeef8`:

- `crates/server/src/routes/apps/support.rs:31`: `text_response`'s doc
  comment says "Error body in the documented `OpenAI` envelope (status codes
  unchanged)" and the body delegates to `openai_error_response`.
- `docs/guide/api-error-envelopes.md` row 8 ("ComfyUI and managed apps") and
  the "easy to misread" note mark the family envelope-first; its plain-text
  carve-outs name only the apps *read* routes (`invalid view parameters`,
  `unknown app`), not the workflow-run error path these tests exercise. The
  failing tests themselves are wire evidence: the body on those routes is
  the JSON envelope.

Not ambiguous, so no Option B consideration applies.

## Acceptance criteria

- [x] Decision recorded above (Option A) with its evidence pointer.
- [x] `cargo test --locked -p honkbox-server --test comfy_workflows` exits 0;
      the 3 named tests pass (`audio_without_container_magic_never_publishes`,
      `video_without_container_magic_never_publishes`, and the slot-type
      rejection cases in the third assertion's loop).
      Observed 2026-12-18 on `fix/comfy-envelope-2026-12-18`: exit 0,
      720 passed / 0 failed / 2 ignored. The `[[test]] comfy_workflows`
      target requires `--features no-vulkan-tests`
      (`crates/server/Cargo.toml:31`), so the feature-enabled command is the
      real Verification. The 717 passed / 3 failed figure is the pre-fix
      baseline, run on the master checkout at `f0eaeef8` before this
      branch's edits: the featureless cargo invocation there errors at the
      cargo layer (`requires the features: no-vulkan-tests`) without
      running assertions.
- [x] No other test's result changes; the diff is confined to
      `crates/server/tests/comfy_workflows.rs` (a shared `error_envelope`
      helper plus the three assertions), no production code touched.

## Related lanes

- Codegen wave (`lane/codegen-2026-12-18`, tips `045d4d6f`..`79d7bb2a`):
  exonerated by the empty diff above; its `[::1]` loopback fix
  (`79d7bb2a`) touches `comfy_workflows.rs` but not these assertions.
- `epic-comfyui-managed-runtime`: this suite is the workflow pipeline's
  integration coverage.
