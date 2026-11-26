# TASK: Safety policy decision audit trail

Status: proposed
Priority: P1
Epic: epic-trust-safety
Owner: unassigned
Acceptance: every safety-relevant decision (minors prompt gate, NSFW score gate,
face path, voice-consent check, capability row at decision time) writes one
append-only canonical-hashed `policy-decisions.jsonl` into the job bundle with a
manifest pointer, version pins for list/classifier/threshold/policy/consent
record, and a named reason on rejection; silent allow or drop is a failure.
Verification: `cargo test --locked -p honkbox-server --test policy_decisions`;
`bun run test:server`; `bun run codegen:check`; `bun run check`
Links: `.tmp/research/safety-audit-transparency-contract-2026-11-26.md` §§1–4;
`TASK-safety-surface-minors.md`; `TASK-nsfw-score-signal.md`;
`TASK-face-detection-policy.md`; `TASK-voice-clone-policy.md`;
`TASK-content-record-provenance.md`
Resources: per-test job/bundle temp roots; in-process router or port 0; no GPU,
model, network, fixed port, or process-global policy state

## Change

- Add one fixed-schema record: job id, decision point, named action/reason,
  matched-rule or classifier id, versions, threshold, policy, and wall time.
- Append before the terminal job record; the bundle manifest points at the file
  and its canonical digest. Never rewrite an accepted record.
- Return the named reason plus list/threshold version in the rejection body;
  record every allow with the same schema.
- Keep operator policy in existing config. No new policy engine, classifier, or
  safety route; no prompt text beyond a hash and the matched rule.

## Parallel/resource contract

Each test owns a unique bundle root and a local policy config snapshot. Tests do
not mutate process-global capability or admission state, use fixed ports, or
depend on order. Teardown removes temp roots in `finally`/RAII.

## Non-goals

Classifier training, CSAM hashing, age-gate UI, C2PA signing, new safety routes,
and storing attempted prompts in cleartext.

git issue: edd16da
