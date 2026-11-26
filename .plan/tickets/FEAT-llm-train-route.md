# FEAT: LLM train route (trainer-profile sibling of Fizgig)

**Status:** Not Started
**Priority:** high
**Effort:** Large
**Epic:** epic-llm-training
**Tags:** llm, training, route, supervisor, provenance
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add `POST /v1/train` (and `GET /v1/train/jobs/{id}`,
`POST /v1/train/jobs/{id}/cancel`) as a trainer-profile sibling of the Fizgig
route. It borrows the Fizgig lifecycle verbatim and invokes the trainer child
through `python_sidecar` (`<venv>/bin/python -m honkbox_train -- job.json`).
It is not a Fizgig family: Fizgig's dataset TOML and
`Latents/Text/Train` stages are image contracts (`fizgig_run.rs:72-92`).

**Context:** Honkbox already owns the supervised job lifecycle and the python_sidecar child contract; training is a second workload on that seam, not a new runner.
**Acceptance Criteria:**

- Disabled or unprobed backend answers a named 501 and creates no job.
- `base`/`dataset_dir` are canonicalized and confined to
  `HONKBOX_TRAIN_MODELS` / `HONKBOX_TRAIN_DATASETS`; a refusal spawns nothing.
- One `Training` reservation lease per live job
  (`crates/residency/src/lib.rs:77,83-107`), released on every terminal path.
- Stages run through `supervisor::run` with process-group teardown; cancel
  follows `fizgig_run.rs:178-234` (soft sentinel, then hard kill after grace).
- Bundle contains `job.json`, stage logs, `result.json`, `adapter/` and the
  merged GGUF; per-job and total artifact caps plus terminal-record GC.
- Trainer guard: Gemma 4 E2B/E4B run with `use_cache=True` (or the Unsloth
  patched path) because `use_cache=False` corrupts logits (transformers
  #45242); the smoke stage treats loss 13–15 as normal for these bases.
- Manifest carries base, dataset, adapter and catalog hashes
  (`.tmp/research/llm-training-support-2026-11-30.md` §5).
- `/v1/capabilities` reports a train row only when the probe passes; the
  `llm-sft` profile is allowlisted by `HONKBOX_TRAIN_TRAINERS`.

**Route contract:** `.tmp/research/llm-training-support-2026-11-30.md` §1-§2
(endpoints, DTO fields, env table, 400/404/412/501 semantics).

**Change:**

- `crates/api-types/src/lib.rs`: `TrainRequest`, `TrainStatus`, `TrainStage`.
- `crates/server/src/routes/train.rs` + `train_run.rs`: copy-adapt of
  `fizgig.rs:143-215,368-437,467-625` and `fizgig_run.rs:72-92,168-343`.
- `crates/server/src/routes/train_config.rs` or `runtime_config.rs`: env
  resolution; `crates/server/src/routes/mod.rs` route wiring;
  `crates/server/src/salvo_version.rs` and generated TS.

**Out of scope:** dataset export, eval harness, the training runs themselves,
adapter hot-swap, hosted trainers, queue persistence, multi-user admission.


git issue: 35735df
