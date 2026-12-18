# TASK: Operator threat-model page

Status: done
Priority: P2
Epic: epic-trust-safety
Owner: decision-lane
Acceptance: `docs/guide/threat-model.md` states the bearer-key boundary and
loopback exemption, cleartext prompts/models inside TLS or localhost, the
tripwire + classifier + consumer-gate split with audit-trail lookup, the
consent-record requirement for reference voices and face images, and the
fail-closed `allow_unauthenticated_bind` default; no gate is called a guarantee.
Verification: `bun run docs:check`; `bunx markdownlint-cli2 docs/guide/threat-model.md`
Links: `.tmp/research/safety-audit-transparency-contract-2026-11-26.md` §4;
`TASK-content-record-provenance.md`; `TASK-voice-clone-policy.md`;
`TASK-face-detection-policy.md`
Resources: none; documentation only

## Change

- Add the five operator paragraphs under `docs/guide/` and link it from
  `docs/guide/operations.md` or `docs/README.md` using the existing nav pattern.
- Use the audit trail as the checking mechanism; do not claim safety from any
  single gate or imply classifier accuracy that was not measured.

## Parallel/resource contract

Docs-only: no tests, ports, fixtures, or shared state.

## Non-goals

No new safety gate, classifier, UI, region/age policy, or API surface.

## Outcome

Written, UNVERIFIED (no docs check by operator order). Five
paragraphs per research §4, each verified against code before
writing: bearer default + loopback exemption (`config/auth.rs`
`check_bind_auth`), no in-process TLS (no rustls/acme in
`salvo_app.rs`/`main.rs`), tripwire (`routes/images_inputs.rs`
phrase list) + classifier (`[safety.nsfw]`, default off) +
consumer gates (capabilities + named 501s), face consent 403
(`routes/recognition.rs`), no reference-voice surface (fixed TTS
names only), fail-closed bind flag (`ServeArgs`, default host
`127.0.0.1`). Docs-only per the ticket contract — no new test;
the boundary is already pinned by `check_bind_auth_is_fail_closed`
(`config/tests.rs:805`). Finalization: `bun run docs:check`,
`bunx markdownlint-cli2 docs/guide/threat-model.md`. Risk: the
`policy-decisions.jsonl` audit-trail file is a research proposal,
not built — the doc points at the job records that exist.

git issue: b096920

## Verified (2026-12-18, lane/wave3-2026-12-18)

Acceptance boxes checked against `docs/guide/threat-model.md`:

- [x] Bearer-key boundary and loopback exemption — `docs/guide/threat-model.md:7-17` (bearer with `api_key_env` requires the key on every route; default `auth = "none"` does not, safe only because `--host` defaults to `127.0.0.1`; the loopback exemption in `check_bind_auth` deliberately does not distinguish local users; non-loopback with `auth = "none"` refuses to start).
- [x] Cleartext prompts/models inside TLS or localhost — `docs/guide/threat-model.md:19-26` (plain HTTP, no in-process TLS; prompts, images, audio, model traffic cross in cleartext; default loopback bind keeps that on-host; non-loopback must sit behind operator-terminated TLS).
- [x] Tripwire + classifier + consumer-gate split with audit-trail lookup — `docs/guide/threat-model.md:28-43` (three independent refusals in order: prompt tripwire, `[safety.nsfw]` classifier, consumer gates; audit trail is `GET /v1/jobs`, `job_result` frames with `sha256`, bundle manifests, event annotations).
- [x] Consent-record requirement for reference voices and face images — `docs/guide/threat-model.md:71-81` (face requires explicit `consent: true`, otherwise `face_consent_required` 403; no reference-voice input today, TTS voices are fixed names; any future voice surface inherits the same out-of-band consent record rule).
- [x] Fail-closed `allow_unauthenticated_bind` default — `docs/guide/threat-model.md:83-91` (`false` unless passed; no other knob implies it; unauthenticated reachable bind is explicit operator acknowledgement).
- [x] No gate is called a guarantee — `docs/guide/threat-model.md:3-4,28` ("No gate below is a guarantee"; heading "none alone is a guarantee").

Nav entry: `docs/README.md:36` lists `guide/threat-model.md`.

Commands observed:
- `cd /home/flak/git-ai/honkbox/tree/lane-wave3-2026-12-18 && bun run docs:check` → EXIT 0 (`docs:check: 31 files, links ok`).
- `grep -n markdownlint package.json` → EXIT 1 (no markdownlint entry in `package.json`; no script added per task).
- Reviewer (2026-12-18): `bunx markdownlint-cli2 docs/guide/threat-model.md` → EXIT 0 (markdownlint-cli2 v0.24.2, 0 issues); one-off only, no `package.json` change.

Status set to `done`: every acceptance box is proven by the document content and `docs:check` exits 0.
