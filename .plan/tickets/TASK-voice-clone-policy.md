# TASK: Voice cloning consent policy

Status: in progress
Priority: P3
Epic: epic-voice-identity
Owner: feat/p3-comfy-media
Acceptance: a written consent/license policy exists and any reference voice without recorded consent is rejected with a named error; no cloning route is added by this ticket.
Verification: `cargo test --locked -p honkbox-audio-worker voice_consent`;
`bun run docs:check`; `bun run spdx`
Links: `.tmp/research/ReviewedExpansion-VoiceIdentity.md` §Gate before any feature
Resources: none (policy ticket)

## Change

- Require explicit, recorded consent and operator-supplied reference audio;
  forbid cloning from arbitrary STT input or a fetched URL.
- State that `FEAT-voice-clone-job.md` must carry license/consent metadata in
  the bundle sidecar and a VRAM estimate before it can be promoted.
- Name the rejection error (e.g. `voice_reference_consent_required`).

## Acceptance detail

No impersonation path exists by default; policy is discoverable from docs and
from the named error contract.

## Outcome

Status: in progress — gates unrun — unverified (no build/test by operator order). [SUPERSEDED 2026-12-18: `voice_consent` tests and `bun run docs:check` ran green; see Verified block below. `bun run spdx` remains unrun.]

- Policy page: `docs/guide/voice-clone-policy.md` exists (indexed at
  `docs/README.md:31`). Recorded consent for exactly the reference bytes,
  operator-staged audio only, no request flag counts, no override, no default
  admission.
- Code: `crates/audio-worker/src/voice_consent.rs` exists and is exported by
  `pub mod voice_consent;` at `crates/audio-worker/src/lib.rs:26`.
  `ConsentRecord` at lines 55-68 with `invalid_reason` at lines 80-97 and
  `is_valid` at lines 100-102; `admit` at lines 207-252 applies source ->
  consent -> digest binding and returns `AdmittedVoice` (lines 120-131) or a
  `Rejection` (lines 135-155) whose `code()` (lines 159-165) is the contract:
  `voice_reference_source_forbidden`, `voice_reference_consent_required`,
  `voice_reference_consent_mismatch` (constants at lines 17, 13, 15).
  `POLICY_DOC` at line 20; every message cites the policy page.
- Tests: `crates/audio-worker/src/voice_consent/tests.rs` (mounted at
  `voice_consent.rs:254-256`) has six tests at lines 26, 35, 45, 75, 85, 98.
- No cloning route, job kind or model exists, so nothing calls `admit` yet;
  it is the seam `FEAT-voice-clone-job` must use.
- `FEAT-voice-clone-job.md` does not exist on this base. Its promotion
  conditions (bundle sidecar `voice_reference` metadata + VRAM estimate +
  source refusal) are written in the policy page instead of the feature
  file.
- The ticket's research link `.tmp/research/ReviewedExpansion-VoiceIdentity.md`
  is gitignored scratch and absent in this worktree; that section is not
  verifiable here, while the live policy page is the contract.
- Consent is per purpose (`clone`, `synthesize`) and per subject; consent
  for other bytes is a mismatch, not an admission.
- No record storage or parsing: records have no on-disk format until a
  route needs one; `admit` takes them as values.
- Owed gates (unrun — unverified): [SUPERSEDED 2026-12-18: `voice_consent` and `docs:check` ran green; `bun run spdx` still unrun.]
  - `cargo test --locked -p honkbox-audio-worker voice_consent`
  - `bun run docs:check`
  - `bun run spdx`
- Known risks: the doc table names the record fields as the contract; a
  future route must not rename them without updating the page.

## Verified 2026-12-18 (reviewer gates, branch `lane/wave4-2026-12-18`)

Worktree `/home/flak/git-ai/honkbox/tree/lane-wave4-2026-12-18`; `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, flock-serialized on `/tmp/honkbox-cargo.lock`; `bun scripts/vendor-patches.ts sync` EXIT 0 first.

- `cargo fmt --all -- --check` EXIT 0 (clean).
- `cargo test --locked -p honkbox-audio-worker voice_consent` EXIT 0: 6 passed; 0 failed; 0 ignored; 33 filtered out.
- `bun run docs:check` EXIT 0: 31 files, links ok.
- Remaining unrun gate: `bun run spdx` (excluded from this wave). Status stays `in progress` until it runs.

## Gate close-out 2026-12-19 (recorded evidence only; no gates run this turn)

Status stays `in progress`: `bun run spdx` remains unrun. This ticket has no `- [ ]` acceptance checkboxes; its header Acceptance is covered by the policy page and named error contract verified in the block above.

- Ticket Verification `cargo test --locked -p honkbox-audio-worker voice_consent` EXIT 0 (6 passed; 0 failed; 0 ignored; 33 filtered out) — `FIXED-wave4-2026-12-18.md` gate j.
- `bun run docs:check` EXIT 0 (31 files, links ok) — `FIXED-wave4-2026-12-18.md` gate k; `FIXED-wave4-land-2026-12-18.md:36`.
- Implementation re-verified on master `12486d7e`: `docs/guide/voice-clone-policy.md`; `docs/README.md:31`; `crates/audio-worker/src/lib.rs:26`; `crates/audio-worker/src/voice_consent.rs:13-20,55-102,120-165,207-256`; tests `crates/audio-worker/src/voice_consent/tests.rs:26,35,45,75,85,98`; `FEAT-voice-clone-job.md` and `.tmp/research/ReviewedExpansion-VoiceIdentity.md` remain absent as stated.
- `bun run spdx` is not recorded in the allowed evidence for this change; no license/SPDX gate claim is made here.

## Owed gates (2026-12-19)

- `bun run spdx`
