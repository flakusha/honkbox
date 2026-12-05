# Voice cloning consent policy

Status: policy in force. No voice cloning route, job kind or model exists in
honkbox (epic `voice-identity`); this page is the rule set any future
cloning feature must satisfy, and the named errors below are its contract.

## The rule

A reference voice may be used only with an **explicit, recorded consent for
exactly those bytes**. honkbox never infers consent, and a flag on a request
is not consent: the evidence is a consent record an operator application
wrote after collecting the subject's agreement out of band.

## Consent record

| Field | Meaning | Required |
| --- | --- | --- |
| `subject` | Who consented (operator-chosen label) | non-empty |
| `reference_sha256` | SHA-256 of the exact reference audio bytes | 64 lowercase hex |
| `purpose` | `clone` or `synthesize`; consent is per purpose | one of the two |
| `license` | License of the reference recording | non-empty |
| `recorded_by` | Who recorded the consent | non-empty |
| `consent` | The subject's explicit agreement | `true` |

## What is refused

| Code | When |
| --- | --- |
| `voice_reference_source_forbidden` | The audio came from STT input or a fetched URL. Only operator-staged audio can be a reference voice. |
| `voice_reference_consent_required` | No valid consent record exists for this subject and purpose, or the record is unusable (empty subject, `consent` not `true`, bad digest, empty license or recorder). The message names the failing field. |
| `voice_reference_consent_mismatch` | Consent exists, but for other reference bytes. |

Every message cites this page. There is no override flag and no default
admission: with no records, every reference voice is refused.

## Code

`crates/audio-worker/src/voice_consent.rs` holds the contract:
`ConsentRecord::invalid_reason` validates one record and
`voice_consent::admit` applies the rule to one reference voice, returning
either the admitted voice with its evidence or a `Rejection` carrying the
code above. A future cloning route must call `admit` before any model
touches the reference audio and must copy the admitted record into the job
bundle.

## Before a cloning feature can be promoted

`FEAT-voice-clone-job` must, before it leaves proposal:

- carry the admitted consent record in the job bundle sidecar under
  `voice_reference` (`subject`, `reference_sha256`, `purpose`, `license`,
  `recorded_by`);
- state a VRAM estimate for the clone and synthesis steps;
- refuse reference audio from STT input and fetched URLs by construction.

## Responsibility

The operator application collects and records consent and chooses the
license. honkbox verifies the record against the bytes and keeps it with
the output. Whether a voice may be cloned at all (public figures, likeness
rights, local law) is the operator's call; honkbox keeps no speaker
identity database and offers no impersonation path.
