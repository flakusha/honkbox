# TASK: Safety policy decision audit trail

Status: in progress (landed slice verified 2026-12-18; `voice_consent`
outstanding — still reserved, no route exists per TASK-voice-clone-policy)

- Wave14 d2 (2026-12-19, lane wave14/d2-safety-audit): the batch
  per-variant C2PA pointer gap and the NSFW deny-path test gap below are
  closed (see Outcome and the two CLOSED gap bullets). `voice_consent`
  stays reserved. Scoped gates RUN 2026-12-19 (after the geometry lane
  compiled; the earlier 14 geometry.rs compile errors were that lane's
  mid-edit state, none in this slice's files): `cargo test --locked -p
  honkbox-server --bin honkbox policy_decisions` EXIT 0 (4 passed / 0
  failed); `cargo test --locked -p honkbox-server --test
  policy_decisions` EXIT 0 (697 passed / 0 failed / 1 ignored, including
  the three new d2 tests; one earlier failure was a wrong fixture count
  in the new pointer test, fixed in the TEST only); `cargo clippy
  --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0;
  `cargo fmt --all -- --check` EXIT 0. Logs: worktree
  `.tmp/gate14/d2-*.log`.

- Verified 2026-12-18 (lane plan-scout-impl): `cargo test --locked -p
  honkbox-server --test realtime_envelopes --test policy_decisions` EXIT 0 —
  both integration suites pass; the same invocation ran the full server bin
  unittest set (685 passed / 0 failed / 1 ignored), which includes the four
  `policy_decisions_tests` unit tests (chain + verify, tamper detection,
  append-only flush + pointer digest, policy-only bundle pointer).
  `cargo fmt --all -- --check` EXIT 0; `cargo clippy --locked -p
  honkbox-server --all-targets -- -D warnings` EXIT 0 (only vendored
  `whisper-rs-sys` bindings warnings, pre-existing). The "edited without
  compiling" risk is closed: the call sites compile and the bin suites pass
  under this invocation.

Priority: P1
Epic: epic-trust-safety
Owner: p1-lane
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

## Outcome

written; verified 2026-12-18 for everything except the reserved
`voice_consent` decision point (see Status header)

- `crates/server/src/jobs/policy_decisions.rs`: the fixed-schema
  `PolicyDecision` record (job id, decision point, named action + reason,
  matched rule / classifier, list / classifier / threshold / policy /
  consent-record pins, score, capability row at decision time, prompt
  sha256, wall time) in an append-only hash-chained
  `policy-decisions.jsonl` (`prev_hash` -> `hash` over the canonical record;
  `verify()` re-reads a trail and rejects a modified record or a broken
  chain; `flush` appends only records not yet on disk).
- `write_bundle_with_policy` commits the trail BEFORE the artifact, manifest
  and sidecar; the C2PA manifest gets a `honkbox.policy_decisions` assertion
  and the sidecar a `policy_decisions` pointer (file + digest + count).
  `write_policy_only_bundle` persists refusals that produced nothing.
  Batch bundles get the file plus `policy-decisions.pointer.json`.
- `crates/server/src/routes/safety.rs`: the landed gates record here —
  minors prompt tripwire (`images_inputs::minors_match` names the matched
  phrase; list version `minors-facing-phrases-v1` in the record AND the
  400 message, labelled a tripwire), NSFW score gate
  (`nsfw::classify_for_image` now returns the `NsfwGateRecord` — policy,
  threshold, model version, score, `available` row — with every outcome),
  and the face consent check in `/v1/recognize`. Allows use the same
  schema (`prompt_clear`, `nsfw_allowed` / `nsfw_not_classified`,
  `face_consent_asserted`); every deny is persisted before it is returned.
- Wired into `/v1/images/generations` and `/v1/images/edits` (inline,
  artifact and batch bundle writers take the trail).
- Tests written, RUN 2026-12-18 (both suites pass; see the Verified
  line in the Status header): `crates/server/tests/policy_decisions.rs` (4
  contract tests) and `crates/server/src/jobs/policy_decisions_tests.rs`
  (4 unit tests: chain + verify, tamper detection, append-only flush and
  pointer digest, policy-only bundle pointer).
- Wave14 d2 (2026-12-19, added and RUN green; see the Status header): three tests in
  `crates/server/tests/policy_decisions.rs` —
  `batch_variant_manifests_carry_the_policy_pointer` (direct writer, no
  model: two variants with a failed-slot gap; both
  `final_XX_c2pa_manifest.json` carry the `honkbox.policy_decisions`
  assertion with the trail digest, sidecars match, and the
  `policy-decisions.pointer.json` equals the file sha256),
  `nsfw_block_denial_records_the_trail_and_publishes_no_success_artifact`,
  and `classifier_unavailable_denial_records_the_trail_with_score_none`.
  No production code changed in this slice: the per-variant pointer
  threading already existed on the branch base; the work was verification
  (tests) plus honest ticket closeout.

Finalization commands:

- `cargo test --locked -p honkbox-server --test policy_decisions`
- `cargo test --locked -p honkbox-server --bin honkbox policy_decisions`
- `cargo test --locked -p honkbox-server` (images/edits/recognition suites
  exercise the changed call sites)
- `cargo clippy --workspace --all-targets -- -D warnings`

Known risks / gaps:

- Voice-consent check: the `voice_consent` seam exists on master
  (`crates/audio-worker/src/voice_consent.rs`, `admit()` + named errors,
  landed in `ab562d09`; `TASK-voice-clone-policy` is in-progress), but no
  server route calls it yet, so the `voice_consent` decision point is not
  emitted; it stays reserved in the schema.
- CLOSED (wave14 d2, 2026-12-19): the two NSFW denial paths are now
  exercised by deterministic tests with a fake classifier (a shell script
  printing one JSON row — no model, no network, no GPU):
  `nsfw_block_denial_records_the_trail_and_publishes_no_success_artifact`
  (policy `block`, score 0.9 → 422, denial on disk, no success bundle /
  contact sheet / C2PA manifest / rendered artifact) and
  `classifier_unavailable_denial_records_the_trail_with_score_none`
  (no classifier bin → 501, deny record with `score: null`, honest
  `available: false` capability row). Both live in
  `crates/server/tests/policy_decisions.rs`.
- The rejection body carries the list version inside the `error.message`
  text; `OpenAiError` gained no new field (adding one would change every
  error envelope).
- CLOSED (wave14 d2, 2026-12-19): every batch per-variant C2PA manifest
  now carries the `honkbox.policy_decisions` assertion —
  `write_batch_bundle_with_meta` threads `Option<&PolicyPointer>` into
  `write_bundle_variant` (`crates/server/src/jobs.rs:905`), which pushes
  the assertion next to `c2pa.actions`/`honkbox.generation`
  (`crates/server/src/jobs.rs:834-843`); the route passes
  `policy.pointer()` (`routes/images_generate.rs:437-447`) and the
  bundle-level `policy-decisions.pointer.json` records the same digest.
  Asserted by `batch_variant_manifests_carry_the_policy_pointer`.
- `images_generate.rs` / `jobs.rs` / `nsfw.rs` / `images_edit.rs` /
  `recognition.rs` / `images_inputs.rs` were edited without compiling.
- Policy stays in the existing config; no new policy engine, classifier or
  route was added.
git issue: edd16da
