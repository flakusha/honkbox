# TASK: Operator threat-model page

Status: in-progress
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
