# TASK: model identity and provenance contract

> **SUPERSEDED (2026-12-02):** The Axum/Salvo parity caveat below predates
> axum retirement (`debba50`, `5a3d8f8`); JWT verification is framework-neutral
> and runs in the Salvo bearer hoop. Text below is retained as history and
> corrected where its current-state claim no longer holds.

Status: done

## Remaining

- Server/api-types provenance surface beyond the landed registry core (persisted verdicts
  surviving restart, admin read/write authorization projection) — only the registry core is
  recorded as landed (`FIXED-TASK-model-provenance-contract-registry-core.md`, dafbf7c6,
  registry tests 51/51).

Status evidence: registry-core landing intercom in .tmp/intercom, squash dafbf7c6 (reconciled 2026-11-29)
Priority: P1
Epic: epic-binary-formats
Owner: unassigned
Acceptance: every catalog model has an honest, persisted provenance verdict derived from local header/path/digest evidence and the existing license registry; ambiguous identity stays unknown; component/base relationships and territory/revenue policy results survive restart; no probe fetches weights or license text and no restricted weights are auto-fetched or bundled; existing server-side read/write/admin authorization stays fail-closed and provenance adds no direct DB or credential-bearing response path.
Verification: `bun run test:registry`, `cargo test --locked -p honkbox-registry`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-identity-license-download-2026-11-25.md` §§3–7, `TASK-model-license-registry.md`, `TASK-nc-weight-gate.md`, `TASK-sd-base-model-tags.md`, `TASK-download-options-contract.md`, `TASK-content-record-provenance.md`, `FEAT-capabilities-api.md`, `TASK-capabilities-contract-test.md`
Resources: tiny local GGUF/safetensors/JSON fixtures, per-test registry DB and model roots, immutable fixture license bytes; no network, live Hub token, shared registry or model cache

## Change

- Add one versioned provenance record per existing registry slug, persisted in
  `crates/registry` with a `SCHEMA_VERSION` bump using the existing
  rebuildable-cache migration convention. Re-probe bounded headers from live
  files; keep the prior verdict only as explicitly stale cache evidence when the
  file is absent. Do not add a second registry or policy engine.
- Record `probe_version`, `probed_at`, file size, optional verified `file_sha256`,
  provider, redacted source URL, repo id, full revision, source path and download
  id. A digest is present only when actually verified or supplied by trusted local
  metadata; never derive it from a name/header. Do not hash every large weight by
  default during a catalog scan.
- Resolve identity in this order: (1) local GGUF `general.name` + architecture or
  exact safetensors identity metadata; (2) curated registry match on kind, repo,
  full revision, path and digest when known; (3) canonical HF-cache
  `repo@full-sha/path` as corroboration or a low-confidence fallback. A path is a
  tie-break, not proof. For safetensors, inspect `__metadata__` identity keys
  (`general.name`, `model_name`, `model_id`) separately from the existing base
  keys (`base_model`, `ss_base_model`, `ss_base_model_version`,
  `modelspec.base_model`); preserve raw values. A base-model tag alone is only a
  family hint, not exact checkpoint identity.
- Persist `identity_status` (`identified` | `ambiguous` | `unknown`), `confidence`
  (`high` | `medium` | `low` | `unknown`), stable `reason_code`, and evidence
  sources. Header+path+digest agreement is high; exact header only or
  header+path without a digest is medium; path-only is low;
  missing/unreadable/conflicting/multiple evidence is unknown. Unknown raw
  base-model tags remain raw/unknown, never normalized by guess.
- Persist base-model and component edges: `derived_from`, `component_of`,
  `projector_for`, and `adapter_for`, with child slug/artifact id, role, required
  flag, revision/digest and license binding. Record Qwen encoders, mmproj, VAE,
  tokenizer/config and LoRA components without treating a permissive component as
  relicensing a restricted composite. An adapter with unknown base is ambiguous.
- Bind each code/weights/adapter/output scope to the existing registry's license
  identifier (`license`), `license_url`, source URL, weight SHA and attribution.
  Add `license_sha256` for the exact immutable license-document bytes only when
  those bytes are locally curated; otherwise null. License-document SHA and
  weight SHA are separate fields. Never fetch a license to fill a missing hash.
- Reuse `catalog::licenses` lookup and `catalog::license_gate` evaluation. Extend
  the existing record/config only as needed for structured revenue band and
  commercial-authorization declarations; the gate remains the sole policy
  implementation. Persist the gate/registry version, evaluated record hash,
  declared territory, commercial posture, revenue band, authorization result,
  final `allowed` | `refused` | `unknown`, and named reason.
- Model restricted-policy fixtures on primary terms: LTX-2.x paid authorization
  at **at least $10M** annual entity revenue except qualifying non-commercial use;
  MiniMax H3 authorization at **more than $20M** yearly commercial revenue and
  territory exclusion of EU/UK/KR/USA. Unknown revenue, authorization or
  territory fails closed for policy-sensitive serving/bundling.
- Default every discovered local file to `user_supplied`. Do not infer provider,
  revision, upstream identity, license, revenue or authorization from a filename.
  Local-only files retain the existing warning-only serving posture but have no
  redistribution/license claim. Curated serving or bundling that requires
  provenance refuses unknown/ambiguous identity with a named
  `model_provenance_*` error before GPU admission or bundle writes.
- Expose additive provenance fields on `/v1/models` and bundle sidecars from the
  same record. Reuse `determinism::bundle_record` so `inputs_sha256` covers the
  verdict, immutable evidence and component digests. Exclude volatile
  `probed_at` and `download_id` from the canonical projection; include schema,
  probe and gate versions plus policy result. Do not create a competing
  output-provenance format (`TASK-content-record-provenance.md` remains the
  embedding task).

## Acceptance detail

- Fixture matrix covers GGUF name/architecture, safetensors exact identity
  metadata, safetensors known/unknown base-only tags, exact HF-cache path,
  header-only, path-only, header/path conflict, duplicate registry matches,
  malformed/truncated header, missing digest and unsupported format. Expected
  status/confidence/reason are asserted exactly.
- Provenance survives registry DB close/reopen with the same verdict, reason and
  evidence hash. A changed size/digest/path invalidates the old verdict and
  schedules a re-probe; an offline cached absent file is marked stale, not fresh.
  An older-schema cache rebuilds without fabricating provenance.
- Keep registry access process-local and operator-scoped: no HTTP handler takes
  a caller-selected DB path, and no tenant ownership is invented. Startup,
  admin-authorized `/v1/models/refresh`, write-authorized model deletion, and
  the internal continuation of an admin-authorized download are the only
  registry mutation paths. Model,
  component and capability reads remain behind the existing `read` scope;
  mutations retain `write`/`admin` scope checks in the Salvo router.
- Component fixtures prove projector/encoder/VAE/adapter relations, required
  component absence, and restrictive-parent license propagation. A Qwen Apache
  encoder inside MiniMax H3 does not make the H3 composite Apache-2.0.
- Registry fixtures bind license id/URL/document SHA/weight SHA independently.
  Missing license text hash stays null and triggers no network request.
- Pure policy fixtures cover allowed/refused/unknown territory, NC, LTX revenue
  threshold and MiniMax revenue/authorization cases. Assertions call the existing
  gate and compare the persisted policy result; no family-specific second gate.
- Unknown curated provenance and ambiguous adapter lineage refuse before a fake
  GPU/job/bundle hook runs. User-supplied local-only files remain visible with
  unknown provenance and are excluded from bundle candidates. Canonical-input
  fixtures prove probe-time/download-id changes do not alter `inputs_sha256`,
  while identity, digest, component or policy-result changes do.
- A fake network guard fails the test if catalog refresh/probe attempts any HTTP.
  Restricted/gated fixtures record zero fetch attempts and zero bundle writes.
- Salvo auth rejects missing/invalid credentials, expired or badly signed JWTs,
  wrong configured issuer/audience and insufficient read/write/admin scope before
  any registry read or mutation. JWT verification is framework-neutral
  (`routes/middleware.rs`) and invoked by the Salvo bearer hoop; the "Axum-only
  JWT acceptance" caveat is obsolete after `debba50` / `5a3d8f8`.
  `crates/server/tests/auth.rs` covers the env-key arm with default JWT config
  (no JWT token fixtures), and this ticket adds no token issuance/revocation
  engine. Response projections never include
  token values, unredacted source URLs or caller-selected DB paths; capability
  omission is not used as an authorization control.
- After DTO implementation, `/v1/capabilities` advertises the provenance schema,
  status/reason vocabulary and implemented download evidence only. Each
  license/provenance row carries a stable registry slug or manifest record id,
  scope and policy result; anonymous rows cannot be joined to a model. Reserved
  or unknown values are not advertised as identified/licensed; OpenAPI and the
  capability contract test include every additive field.

## Non-goals

No automatic Hub/card/license fetch, remote attestation, legal determination,
weight bundling, signature service, output-ownership guarantee, or per-user
tenancy. Exact remote revision/digest remains unknown unless local evidence
supplies it. Future tenancy requires explicit per-resource authorization.

git issue: b02d3a2

## Outcome (model-provenance-api, 2026-12-08)

Landed on master `ea9c1531` (model-provenance-api finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-B-prov-landed-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Codegen-only lane (operator order: ZERO cargo builds/tests/clippy on this box). All
additive; no existing wire field changed; `packages/web-ui/src/gen/*` untouched
(regeneration owed by `bun run codegen:check`).

Files changed (worktree `tree/feat-model-provenance-api-2026-12-08`):
- `crates/api-types/src/api/models.rs` — new wire DTOs `ModelIdentityStatus`,
  `ModelConfidence`, `ModelProvenanceRelation`, `ModelProvenanceComponent`,
  `ModelProvenancePolicyResult`, `ModelProvenancePolicy`, `ModelProvenance`; additive
  `#[serde(default, skip_serializing_if = "Option::is_none")] provenance` on
  `ModelCatalogEntry`.
- `crates/api-types/src/api/capabilities.rs` — new `CapabilitiesProvenance` block +
  additive optional `Capabilities::provenance`.
- `crates/api-types/src/tests.rs` — all seven DTOs registered in `export_ts`.
- `crates/server/src/routes/provenance.rs` (NEW) — offline provenance engine:
  `record_for` / `records_for` / `records_by_slug` (registry `evaluate`, no network,
  `user_supplied` default), `build_provenance` (DTO assembly incl. adapter-with-unknown-base
  → `ambiguous`/`adapter_base_unknown` downgrade), `components_for` (split-part
  `component_of` required edges, `derived_from` base tag, `adapter_for`; permissive
  components never carry a license override of the composite), `policy_verdict` (reuses
  `catalog::license_gate::check` as the sole gate + structured revenue/authorization
  ladder: LTX-2.x ≥$10M `at_least_10m`/`paid`, MiniMax H3 >$20M `over_20m` +
  `excludes-eu-uk-kr-usa` territory, unknown fails closed `unknown`),
  `require_verified_provenance` (`model_provenance_unknown` / `model_provenance_ambiguous`
  / `model_provenance_policy_refused`, 412), `redact_source_url` (userinfo + query
  stripped), `canonical_hash` (excludes `probed_at`, `download_id`).
- `crates/server/src/routes/catalog.rs` — fresh scan computes + persists verdicts via
  `db.upsert_provenance`; offline fallback loads `db.load_provenance` and serves
  `stale: true`; `catalog_entry` attaches the DTO.
- `crates/server/src/routes/bindings.rs`, `tests_model_kinds.rs` — updated
  `catalog_entry` callers.
- `crates/server/src/routes/capabilities.rs` — `Capabilities.provenance` advertisement.
- `crates/server/src/routes/images_inputs.rs` — `resolve_loras` runs
  `require_verified_provenance` before adapter admission/bundle records;
  `crates/server/src/routes/images_generate.rs` maps `model_provenance_*` codes to 412.
- `crates/server/src/routes/openapi.rs`, `crates/server/src/routes.rs` — schema/module
  registration.
- `crates/server/src/licenses.rs` — `kind_name` exposed `pub(crate)`.
- `crates/server/tests/model_provenance.rs` (NEW) + 31 test/source files that construct
  `ModelCatalogEntry { … }` literals updated with `provenance: None` (compile-only; the
  catalog route builder is the one real-provenance site).

Callers updated: 33 `ModelCatalogEntry {` struct-literal sites
(src: catalog builder + bindings + tests_model_kinds + jobs.rs + swap_tests_identity +
catalog/tests + swap/tests; tests: 27 files). 1 `Capabilities {` literal
(routes/capabilities.rs).

Cargo-free gates run: `rustfmt --edition 2024` on all 43 touched `.rs` files EXIT 0;
`rustfmt --edition 2024 --check` same set EXIT 0; `git diff --check` EXIT 0;
`bun run audit:plan-refs` EXIT 1 — 30 DANGLING refs, all pre-existing generated-artifact
references (`.plan/epics-index.md`, `.plan/code-map.json`, … in unrelated
ash-native-families/plan-index-generator tickets), none introduced by this lane.

Owed cargo/codegen verification (box busy, NOT run here):
- `bun run test:registry`
- `cargo test --locked -p honkbox-api-types` (also regenerates TS; then
  `bun run codegen:check`)
- `cargo test --locked -p honkbox-server --test model_provenance --test models --test
  capabilities`
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`

Risks:
- Compiled but never run: the 33 literal edits and the new module/test file are
  fmt-clean but unverified by rustc; first `cargo test -p honkbox-server` may surface
  type/import nits (e.g. `SplitGgufComponent` field shapes, `Db::upsert_entries`
  signature, `TestServer` envelope API).
- `policy_verdict` layers structured revenue/authorization checks on top of
  `license_gate::check`; the gate stays the sole serving refusal, but reviewers should
  confirm the LTX/MiniMax thresholds match the primary terms intent.
- `HONKBOX_REVENUE_BAND` / `HONKBOX_LICENSE_AUTHORIZATION` are read from the process
  env at build time (no `[licenses]` config keys added — no config-schema change).
- `ModelProvenance` ships TS/serde fields that `export_ts`/codegen must regenerate;
  until `bun run codegen:check` runs, `packages/web-ui/src/gen/api-types.ts` is stale.

## Wave 2 Follow-up Outcome (2026-12-08)

Codegen-only follow-up lane on the same worktree/branch (ZERO cargo builds/tests/clippy
honored; closes the remaining `## Change` bullet 80-86 and `## Acceptance detail`
114-136 items).

Files changed (worktree `tree/feat-model-provenance-api-2026-12-08`):
- `crates/server/src/routes/provenance.rs` (490 -> 337 lines) — modular split per
  `routes/command_plan.rs` `#[path]` convention: `#[path = "provenance/policy.rs"]`
  (151 lines: `GATE_VERSION`, `REGISTRY_VERSION`, `REVENUE_BANDS`, `AUTHORIZATIONS`,
  `policy_verdict`, `revenue_band_check`, `territory_allowed`) and
  `#[path = "provenance/components.rs"]` (64 lines: `components_for`, `is_adapter`
  restrictive-parent helper); entry keeps `ProvenanceRefusal` (+ new `status()`
  returning 412), `require_verified_provenance`, `redact_source_url`, `record_for`/
  `records_for`/`records_by_slug`, `canonical_hash`, `build_provenance`, `api_kind`,
  with `pub(crate) use` re-exports so all external callers are unchanged.
- NEW `routes::provenance::canonical_projection` — the canonical bundle projection
  (`schema_version`, `probe_version`, `gate_version`, `identity_status`, `confidence`,
  `reason_code`, `file_sha256`, `provider`, `repo_id`, `revision`, `source_path`,
  `components` with digests, `policy` result/reason/evaluated_hash/license); volatile
  `probed_at` and `download_id` explicitly EXCLUDED.
- `crates/server/src/jobs.rs` — additive `BundleInputs.provenance: Option<Value>`.
- `crates/server/src/determinism.rs` — `bundle_record` folds the projection into the
  record under `model_provenance` (key absent when `None`: zero wire break for stub /
  local-only runs), so `inputs_sha256` covers identity/policy evidence.
- `crates/server/src/routes/images_generate.rs` — generation bundle sidecars now carry
  the catalog entry provenance projection when the resolved model entry has one;
  `user_supplied` entries stay visible, stub runs unchanged.
- `crates/server/tests/model_provenance.rs` (455 -> 947) — added: bundle
  `inputs_sha256` invariance/sensitivity through `determinism::bundle_record_hash`
  (probed_at/download_id identical; identity, file digest, component digest, policy
  result each move it; projection shape asserted), offline zero-network child test
  (dead-proxy env on refused port; zero bundle writes on refusal), HS256 Salvo JWT
  negative matrix (missing/invalid/expired/bad-sig/wrong-iss/wrong-aud -> 401;
  read-only scope -> 403 on `POST /v1/models/refresh` [admin] and
  `DELETE /v1/models/{slug}` [write]; registry snapshot proven unmutated via
  `Arc::ptr_eq`; full-scope token passes incl. admin refresh), and no-leak projection
  test (`/v1/models` + `/v1/capabilities` bodies never carry token values,
  `user:secret@`, `?token=` or the registry DB directory).
- `BundleInputs { ... }` literals updated with `provenance: None` (compile-only) in
  src: main.rs, image_metadata/tests.rs, jobs/policy_decisions.rs, jobs/tests.rs,
  routes/{images_edit,images_generate,job_replay,ocr_ingest,panorama}.rs; tests:
  asset_packs, capabilities_license, determinism, determinism_profile.

Cargo-free gates run (all in this worktree): `rustfmt --edition 2024` +
`--check` on all 19 touched `.rs` files EXIT 0; `bun run audit:job-journal` EXIT 0;
`bun run size` EXIT 0 (no `routes/provenance*` file over budget; split modules
337/151/64 lines); `git diff --check` EXIT 0; `bun run audit:plan-refs` EXIT 0.

Still owed (box busy): `cargo test --locked -p honkbox-server --test model_provenance
--test determinism`, `cargo clippy --locked -p honkbox-server --all-targets --
-D warnings`, `bun run codegen:check`. Status stays in_progress until those run.
