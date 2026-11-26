# TASK: Operator threat-model page

Status: proposed
Priority: P2
Epic: epic-trust-safety
Owner: unassigned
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

git issue: b096920
