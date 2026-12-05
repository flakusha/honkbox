# TASK: Voice cloning consent policy

Status: in-progress
Priority: P3
Epic: epic-voice-identity
Owner: feat/p3-comfy-media
Acceptance: a written consent/license policy exists and any reference voice without recorded consent is rejected with a named error; no cloning route is added by this ticket.
Verification: documentation review + `bun run spdx`; no code gate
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

written, UNVERIFIED (no build/test by operator order).

- Policy: `docs/guide/voice-clone-policy.md` (indexed in `docs/README.md`).
  Recorded consent for exactly the reference bytes, operator-staged audio
  only, no request flag counts, no override, no default admission.
- Code: `crates/audio-worker/src/voice_consent.rs` (`pub mod`, one line in
  `lib.rs`). `ConsentRecord::invalid_reason` validates a record;
  `voice_consent::admit` applies source -> consent -> digest binding and
  returns `AdmittedVoice` (with the evidence for the bundle sidecar) or a
  `Rejection` whose `code()` is the contract:
  `voice_reference_source_forbidden`, `voice_reference_consent_required`,
  `voice_reference_consent_mismatch`. Every message cites the policy page.
- No cloning route, job kind or model exists, so nothing calls `admit` yet;
  it is the seam `FEAT-voice-clone-job` must use.
- `FEAT-voice-clone-job.md` does not exist on this base. Its promotion
  conditions (bundle sidecar `voice_reference` metadata + VRAM estimate +
  source refusal) are written in the policy page instead of the feature
  file.
- Consent is per purpose (`clone`, `synthesize`) and per subject; consent
  for other bytes is a mismatch, not an admission.
- No record storage or parsing: records have no on-disk format until a
  route needs one; `admit` takes them as values.

Finalization: `cargo test --locked -p honkbox-audio-worker voice_consent`,
`bun run docs:check`, `bun run spdx`, scoped clippy.

Known risks: the doc table names the record fields as the contract; a
future route must not rename them without updating the page.
