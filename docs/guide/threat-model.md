# Operator threat model

What honkbox protects, what it does not, and how to check. No gate
below is a guarantee: the gates refuse known-bad inputs, and the job
records are how you verify what was decided.

## 1. The bearer key

With `[server] auth = "bearer"` and `[auth] api_key_env` set, every
route requires the key. With the default (`auth = "none"`) nothing
requires it — that posture is safe only because the default bind is
the loopback (`--host` defaults to `127.0.0.1`): on a shared machine,
any local user can reach the server, and the loopback exemption in
`check_bind_auth` deliberately does not distinguish between them.
A non-loopback bind with `auth = "none"` refuses to start; passing
`--allow-unauthenticated-bind` acknowledges the exposure, it does not
remove it.

## 2. Cleartext inside TLS-or-localhost

honkbox serves plain HTTP and terminates no TLS itself: prompts,
images, audio, and model traffic cross in cleartext on the wire. The
default loopback bind keeps that cleartext on-host. A non-loopback
bind must sit behind operator-terminated TLS (reverse proxy or
equivalent); without it, bearer keys and prompts are readable by the
network path.

## 3. Tripwire, classifier, consumer gate — none alone is a guarantee

The safety surface is three independent refusals, checked in this
order: the prompt tripwire (the minors phrase blocklist refuses
exact-phrase matches before admission — deliberately dumb, ASCII
case-folding only, evasions pass it by construction), the NSFW
classifier (`[safety.nsfw]`: off unless enabled, with a pinned
policy, threshold, and classifier id; annotations ride the job
events, decisions are reported, never silently dropped), and the
consumer gates (capability advertisement plus named 501s — a route
restates, in its error, the same boundary `GET /v1/capabilities`
advertised). Do not reason from any single gate: the check is the
audit trail — the job records (`GET /v1/jobs`, the `job_result`
frames with `sha256`, the bundle manifests, the annotations on the
events). A refusal you cannot find in the records did not happen;
an allowance no record explains is the hole to close.

## 4. Secret material in logs, records, and `Debug` output

Secret VALUES never live in config: `[auth]` stores env-var NAMES
(`crates/server/src/config/auth.rs:33-55,98-109`), and the only literal secret is
`[[mesh.upstreams]] bearer_token` (`mesh.rs`). Both `Debug` layers
redact it — the file-stage `FileMeshUpstream` and the resolved
`MeshUpstream` print `<redacted>` (`mesh.rs:276-287,324-335`), and a
regression test pins both (`mesh/tests.rs`:
`debug_redacts_bearer_token_at_file_and_resolved_stages`). URLs with
embedded credentials (`https://user:pass@host` in `base_url`) are
masked the same way in both `Debug` layers and in config-error messages,
which echo the raw operator string (`mesh/tests.rs`:
`debug_and_resolve_errors_redact_base_url_userinfo`).

Records stay value-free by construction: job journal entries store
hashes and sizes, never request bodies (`job_journal.rs`); the
free-form `diagnostic` field is bounded caller text whose only
producers are fixed strings and engine-subprocess output — no path
carries config-secret bytes today. Auth failures are fixed named
envelopes (`invalid_api_key`), metric labels come from closed grids,
and no tracing call binds a token, key, or HS256 secret. The residual
best-effort boundaries (transport error strings inside
`MeshError::Display`, the signed-URL `sig` in returned URLs, and any
future producer writing a secret into `diagnostic`) are documented in
`.tmp/research/secret-material-redaction-contract-2026-12-05.md`.

## 5. Reference voices and face images need consent records

Face detection requires an explicit per-subject consent assertion
(`consent: true`, otherwise the named `face_consent_required` 403
before any bytes decode); honkbox never infers consent from an
upload, a job request, or an API key, and face input is never
retained past the call. There is no reference-voice input today —
TTS voices are fixed names, not uploads — so any future voice
surface inherits the same rule: the operator application collects
consent out of band and asserts it per request; the consent record
is load-bearing, not paperwork.

## 6. `allow_unauthenticated_bind` stays fail-closed

The flag exists for exactly one case: a non-loopback bind the
operator deliberately leaves unauthenticated (an isolated network,
a demo behind other controls). The default stays fail-closed —
`false` unless passed — and no other knob implies it. If the server
starts unauthenticated on a reachable address, that is an explicit
operator acknowledgement, recorded in the launch flags, not a
default anyone inherits.
