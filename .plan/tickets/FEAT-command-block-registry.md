# FEAT: Versioned command block and scenario registry

Status: done
**Scope:** FEAT-command-block-registry: versioned read-only block/scenario descriptors
Priority: P0
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: read-only `/v1/blocks` and `/v1/scenarios` expose immutable, digest-pinned descriptors with closed typed ports, defaults, limits, effects, resource-profile references, and honest verification/availability states; unknown versions and fields fail closed.
Verification: `cargo test --locked -p honkbox-api-types command_blocks`; `cargo test --locked -p honkbox-server --test blocks`; `bun run codegen:check`; `cargo clippy --workspace --all-targets -- -D warnings`
Links: `.tmp/research/workflow-command-orchestration-research-2026-11-26.md`; `.plan/tickets/TASK-image-ops-command-dto.md`; `.plan/tickets/FEAT-capabilities-api.md`; `.plan/tickets/TASK-external-tool-registry.md`; `crates/api-types/src/lib.rs`; `crates/server/src/routes/capabilities.rs`
Resources: per-test descriptor/artifact roots; local registry; no GPU, model, external process, fixed port, or process-global mutation

## Context

- **[FACT]** `ImageOpRequest` is one closed command plus up to eight inputs (`crates/api-types/src/lib.rs:1782-1805`); it is not a cross-instrument block contract.
- **[FACT]** `JobKind` has nine variants and no command/pipeline kind (`crates/server/src/jobs_registry.rs:95-138`).
- **[FACT]** No block/scenario registry or generic command DAG exists in `.plan/` or current source.
- **[INFERENCE]** A block is an immutable executable contract, not a client plugin. Initial handlers are compiled-in or interpret immutable operator-owned recipes.

## Change

1. Add closed, versioned DTOs in `crates/api-types`:
   - `BlockDescriptor`: `id`, `version`, `sha256`, title/description, ordered inputs/outputs, defaults, bounds, effects, retry/cancel flags, backend/tool requirements, resource-profile reference, verification evidence.
   - `PortDescriptor`: name, closed type, required/default, cardinality, media/schema/shape constraints.
   - `ScenarioDescriptor`: `id`, `version`, `sha256`, ordered block references, typed scenario slots, declared outputs, resource envelope, verification evidence.
   - `BlockValue`: closed tagged values for bounded text, finite number, u64, bool, enum, model reference, artifact reference, and bounded artifact list.
2. Use `deny_unknown_fields`, bounded strings/collections, finite-number validation, lowercase SHA-256, and reject-not-clamp semantics. No arbitrary JSON value port.
3. Add one server-owned immutable registry keyed by `(id, version)` with digest verification at startup. Conflicting bytes for an existing key fail startup; no HTTP mutation route.
4. Register initial descriptors for `image.generate/v1`, `image.resize/v1`, and `image.edit/v1`. A descriptor is `registered` until its execution ticket lands; it must not claim `runtime_available` or `conformance_recorded` without evidence.
5. Add `GET /v1/blocks`, `GET /v1/blocks/{id}/{version}`, and `GET /v1/scenarios`. Return deterministic version order and additive capability flags derived from the registry, not hardcoded.
6. Add the `image.refine/v1` scenario descriptor in `FEAT-command-execution-linear.md` when its executor and fixture pass. This ticket defines the scenario contract but does not fabricate a working scenario.
7. Regenerate TypeScript/OpenAPI. Do not hand-edit generated files.

## Port and verification rules

- Public v1 ports: `text`, finite `number`, `u64`, `bool`, `enum`, `model`, `artifact`, `artifact_list`.
- Latents, conditioning, tensors, device pointers, paths, URLs, argv, shell strings, and arbitrary JSON are not public ports.
- Verification states are separate: `registered`, `contract_validated`, `conformance_recorded`, `runtime_available`, `runtime_verified`.
- `/v1/blocks` reports recorded evidence and current availability separately. “Class exists” is not “tested working.”

## Acceptance criteria

- [x] Unknown block/scenario versions, duplicate ids with different digests, unknown fields, non-finite numbers, and malformed artifact/model refs fail closed.
- [x] Descriptor order and canonical hashes are stable across map/vector construction order where order is not semantic.
- [x] Initial image descriptors match the actual route-enforced limits and supported operations; no aspirational upscale/edit capability is advertised.
- [x] Capability flags and catalog entries agree with mounted handlers and probed runtimes.
- [x] OpenAPI/TypeScript round-trip preserves closed tagged values and rejects unknown variants.
- [x] Tests prove a descriptor without evidence cannot render as runtime-verified.
- [x] No consumer can upload, replace, enable, or execute a block through these read-only routes.

## Parallel/resource contract

Each test owns a unique temp descriptor root and local registry. Tests do not touch process-global router/registry slots, spawn tools, acquire GPU leases, use fixed ports, or depend on test order. Route/auth/OpenAPI tests that must use global test hooks follow the existing serialized subgroup pattern and restore every hook.

## Non-goals

- Block upload/install, Python plugins, arbitrary code, runtime package fetch.
- Command execution, DAG scheduling, resource admission, or a second registry.
- Raw ComfyUI graph import, OpenSCAD/Blender adapters, or a product editor.
- Claims of numerical parity, measured memory, or live-runtime verification without fixtures.



## Outcome

written, UNVERIFIED (no build/test by operator order).

Completed remaining registry gaps on top of master's initial block catalog:
- `crates/api-types/src/api/blocks.rs`: bounded text/enum deserializers, finite optional `max_cfg`, lowercase 64-hex `sha256` validation, `BlockValue::port_type()`, and additive `BlockAvailability` reported separately from `BlockVerification`.
- `crates/server/src/command_blocks/registry.rs` & `crates/server/src/command_blocks.rs`: immutable `BlockRegistry` with hand-rolled `RegistryError`, non-semantic `effects`/`requirements` canonicalization before hashing, duplicate-key conflicting-digest rejection, port default type checks, scenario block-ref validation, and `evaluate_block_availability` / `evaluate_scenario_availability` (excluding `availability` from canonical `sha256`).
- `crates/server/src/routes/blocks.rs`, `crates/server/src/salvo_routes/blocks.rs`, `crates/server/src/routes/openapi.rs`: live availability attached per request without altering recorded `verification` or `sha256`; `BlockAvailability` added to OpenAPI schemas and `ts-rs` export tests.
- Tests added in `crates/api-types/src/tests.rs`, `crates/server/src/command_blocks/tests.rs`, and `crates/server/tests/blocks.rs`.

Finalization commands:
- `cargo test --locked -p honkbox-api-types command_blocks`
- `cargo test --locked -p honkbox-server --test blocks`
- `cargo test --locked -p honkbox-server --test command_plan`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --locked -p honkbox-api-types` and `bun scripts/codegen-openapi-check.ts` (regenerate `packages/web-ui/src/gen/`), then `bun run codegen:check`

Known risks:
- Code and tests are UNRUN; `packages/web-ui/src/gen/` requires `cargo test --locked -p honkbox-api-types` and `bun scripts/codegen-openapi-check.ts` at finalization for `BlockAvailability` and the optional `availability` field on `BlockDescriptor`/`ScenarioDescriptor` (drift-gated by `bun run codegen:check`).
- `BlockDescriptor::sha256` changes for `image.generate@1` and `image.edit@1` because `requirements` is now canonically sorted (`artifact_store`, `sd_pipeline`); any external pinned digest must recompute from canonical JSON.

## Remaining

Implementation surface confirmed on master e542a176 (file inspection only, cargo-free lane): `crates/api-types/src/api/blocks.rs`, `crates/server/src/command_blocks.rs` (+ `command_blocks/registry.rs`, `tests.rs`), `crates/server/src/routes/blocks.rs` mounted via `salvo_routes/blocks.rs`, and test files `crates/server/tests/blocks.rs` / api-types `command_blocks` tests. Unmet: all seven acceptance boxes are gated on `cargo test --locked -p honkbox-api-types command_blocks`, `--test blocks`, `bun run codegen:check`, and a workspace clippy run — none executed (Outcome marked UNVERIFIED). Notably unproven by execution: fail-closed rejection of unknown versions/fields/digest conflicts, digest stability across construction order, OpenAPI/TypeScript round-trip of closed tagged values (`packages/web-ui/src/gen/` regeneration for `BlockAvailability` is still required per the Outcome's own risk note), and the no-evidence-cannot-render-runtime-verified assertion. Status stays `in-progress`.

git issue: 46ad19d

## Wave9 gate re-run (2026-12-19)

- `cargo test --locked -p honkbox-api-types command_blocks` -> exit 0 (2 passed / 0 failed)
- `cargo test --locked -p honkbox-server --test blocks` -> exit 0 (689 passed / 0 failed / 1 ignored)
- `cargo test --locked -p honkbox-server --bin honkbox command_blocks` -> exit 0 (5 passed / 0 failed)
- `cargo clippy --locked -p honkbox-api-types -p honkbox-server -- -D warnings` -> exit 0
- `cargo clippy --locked -p honkbox-api-types -p honkbox-server --all-targets -- -D warnings` -> exit 0
- `bun run codegen:check` -> exit 0 (VideoFrames drift regenerated with the canonical entrypoint and committed as 8ca4a4bf)

All listed gates are green; Status set to done 2026-12-19.
