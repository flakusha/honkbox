# TASK: Admission dedupe analysis

Status: Done
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: design-only dedupe-key field list plus must-NOT-coalesce counterexamples; implementation explicitly gated
Verification: `giwt plan check-links`
Links: `.tmp/research/determinism-extended-fields-2026-11-25.md`, `TASK-determinism-contract.md`
Resources: per-test tmp dirs; port 0; no shared state

## Change

- Design-only: define the in-flight admission dedupe key (content hash plus backend id, determinism profile, and output-format dims) with singleflight-style in-flight-only coalescing semantics; finished-artifact reuse is out of scope (separate cache decision).
- Document must-NOT-coalesce counterexamples: same content hash on different backends, streaming vs sync delivery expectations, side-effecting requests, and volatile-key-only differences that MUST coalesce [UNKNOWN: key completeness pending owner review].

## Acceptance criteria

- [x] Dedupe-key field list is published in the ticket.
- [x] Each counterexample states share vs no-share behavior.
- [x] Implementation is explicitly gated: no product code in this ticket.

## Dedupe-key field list (design, grounded in master e542a176 code)

The in-flight admission dedupe key is the tuple below. Every component is a real, already-computed value; nothing new is invented.

1. **Content hash** — `determinism::bundle_record_hash(inputs)` (`crates/server/src/determinism.rs:233`) over the canonical record (`bundle_record`, `determinism.rs:198-203`): canonical JSON (`canonical_json`, sorted keys, `VOLATILE_KEYS` dropped — ulid/job/request ids, wall-clock, queue position, `determinism.rs:79-90`) covering prompt, negative prompt, seed, sampler/scheduler, steps, cfg, dims, recipe, hires, LoRA entries, `model_sha256`, `engine_version`, `record_version`, `code_version`. This is the same canonicalization the inline image cache already uses for the request component (`generation_cache_key`, `crates/server/src/routes/images_generate.rs:120-137`, fed by `canonical_hash` at `:132`).
2. **Backend id** — `inputs.backend_id` (`determinism.rs:202`), already a first-class record field; also the leading component of the existing cache key (`images_generate.rs:130`).
3. **Determinism profile** — `determinism_profile: profile_for_sd_backend(backend_id).label()` (`determinism.rs:203,346`): a `seeded` request and a `contract`-only request with the same content hash are NOT interchangeable, so the profile must join the key explicitly (research doc C6, `.tmp/research/determinism-extended-fields-2026-11-25.md:139`).
4. **Output-format dims** — carried by the request hash today (`ImagesGenerationRequest.size`/`output_format`/`output_compression`, `crates/api-types/src/api/images.rs:62,89,97`); published as an explicit named field so a future key that hashes fewer request fields cannot silently drop delivery shape.
5. **Checkpoint identity** — the verified `InferenceIdentity.key()` (`images_generate.rs:797`) replacing the whole-catalog hash, plus verified LoRA adapter digests (`:771-785,799`) and the ash CLIP tokenizer digest (`ash_tokenizer_digest`, `:106-114`).
6. **Provenance scope pins** — `record_version` and `code_version` inside the content hash (`determinism.rs:200-201`); they version the key itself across server upgrades.

**[UNKNOWN: key completeness pending owner review]** chat/LLM, embeddings, audio (STT/TTS), and recognition requests do not produce `BundleInputs` today (determinism contract Pending: "Bundle records for non-image kinds", `TASK-determinism-contract.md:65-68`), so their key components are unspecified here; owner must confirm whether non-image kinds dedupe at all in v1 or are excluded with `dedupe: never`.

## In-flight-only coalescing semantics (singleflight shape)

- Leader: first request with key K admits normally (lease acquire/enqueue, `crates/residency/src/lib.rs:826,878`) and registers K in a process-local in-flight map.
- Followers: a request matching K while the leader is in flight attaches to the leader's job and receives the same terminal artifacts/streams when the leader finishes — it never acquires a second lease and never waits in a second queue. This mirrors Go singleflight `Group.Do(key, fn)` returning the shared result plus a `shared` flag.
- Entry removal: the map entry is deleted on the leader's terminal path (success, failure, cancel, timeout). A request arriving after removal is a fresh admission — **finished-artifact replay is out of scope** (that is the response cache, `TASK-image-response-cache-identity`, a separate decision).
- Failure is not coalesced into success: followers observe the leader's real outcome, including errors, so no follower silently renders nothing while believing it succeeded.

## Must-NOT-coalesce counterexamples

1. **Same content hash, different backend — NO SHARE.** The sd-cpp and stub (or ash) pipelines are different `backend_id` key components (`images_generate.rs:130`); identical prompt/seed on two backends MUST both execute because backends do not promise byte parity (determinism L3 explicitly unsupported, `TASK-determinism-contract.md:32-33`). Coalescing would return the other backend's artifact as if it were this backend's.
2. **Streaming vs sync delivery — NO SHARE.** A `POST /v1/chat/stream` SSE consumer and a sync `POST /v1/chat` consumer with identical bodies have different delivery contracts (chunk-by-chunk vs buffered response, `crates/server/src/routes/chat.rs:1,311-322`); a sync follower attached to a streaming leader would miss every intermediate chunk, so delivery mode is a key component for stream-capable kinds.
3. **Side-effecting requests — NO SHARE.** Requests that write bundles (`jobs::write_bundle` into `<data_dir>/jobs/<ulid>/`), download artifacts, mutate external tool state, or enqueue downloads must each run: two requests writing two distinct job bundles is correct behavior, and attaching a follower would silently drop one bundle/artifact or double-write under one ULID. Default for any non-idempotent or artifact-producing kind: `dedupe: never`.
4. **Volatile-key-only differences — MUST COALESCE.** Two requests differing only in `VOLATILE_KEYS` values (client-supplied `request_id`/ULID, timestamps, queue position — `determinism.rs:79-90`) hash identically by construction, so they are the SAME key and MUST attach to one execution; issuing both GPU renders because the client regenerated a request id is exactly the waste dedupe exists to prevent. Same for a re-issued identical request while the first is queued behind the admission queue (`enqueue_with_demand`, `lib.rs:878`).

## Outcome

Design-only (2026-12-09, docs/plan-header-reconcile-2026-12-09 lane): dedupe-key field list, singleflight in-flight-only semantics, and four share/no-share counterexamples published above, each grounded to file:line on master e542a176. No product code written or modified in this ticket; implementation remains explicitly gated behind a separate ticket. Gates not run: none apply beyond `giwt plan check-links` (link check deferred to finalize); no cargo, no builds.

Closed 2026-12-10 (Wave 1 R7): all acceptance boxes above were already [x]; Status flipped proposed -> done. The grounded analysis text also landed with the consumer-contracts lane (canonical `dfdb42b9`, see `docs/guide/consumer-contracts.md`); no implementation was done here, per the ticket gate.


git issue: 292d8d1
