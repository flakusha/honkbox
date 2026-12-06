# FEAT: local model alias provision

Status: implemented (2026-12-06; branch `feat/p2-local-model-alias` — not finalized)
Priority: P1
Epic: none
Owner: alias-provision-lane (2026-12-06)
Acceptance: a local operator can bind one canonical registry slug to N advertised names (stable logical alias and versioned/quant variant) with an explicit default/advertise_as marker, validation/collision rules, and deterministic resolve + `/v1/models` id/alias behavior; no implicit fallback.
Verification: `cargo test --locked -p honkbox-server --lib config::`; `cargo test --locked -p honkbox-server --lib routes::bindings`; `cargo test --locked -p honkbox-server --test models_list` (or the nearest existing models/catalog harness); `bun run codegen:check`
Links: `.tmp/research/federation-model-name-capability-mapping-2026-12-05.md` §1/§4/§4.1; `crates/server/src/config/models.rs:14-60`; `crates/server/src/config/entries.rs:6-110`; `crates/server/src/routes/bindings.rs:45-68,110-225`; `crates/server/src/routes/catalog.rs:153-307`
Resources: per-test temp config/model dirs; no network, no GPU, no shared state

## Change

- Define local operator-facing model-name provision beyond the raw registry slug: one canonical registry slug (`llm:…` / `comfy:…` / etc., as today) binds to N advertised request names. Names cover a stable logical alias and versioned/quant variants (example: `qwen4-35b` as the stable alias, `qwen4-35b-q4_0` as a specific variant) while the canonical slug remains the identity the registry/loader resolves.
- Add an explicit default/advertise_as marker on `[[models.entry]]` (the name served as `id` in `GET /v1/models` and the default resolution target). Do not infer default from first-alias order; first position remains display/order only unless it equals the explicit marker.
- Validation/collision rules (startup/config-load errors, not silent rewrites): exactly one target per entry (slug or file_match, as today); advertise_as must be a member of the declared name set (or the single implicit name); no duplicate advertised name across entries or against any canonical slug of a different entry; no empty/whitespace-only names; collision errors name both the conflicting entry and the existing owner.
- Resolve/catalog behavior: request resolution accepts the canonical slug and every declared alias/name; `/v1/models` advertises the explicit default as `id` and exposes the full alias/name set (additive field) so clients can discover stable and variant names without guessing. No implicit fallback to another entry/model when a name is unknown or ambiguous — unknown name is a named 4xx, ambiguity is a config error.
- Config sketch (extends existing `[[models.entry]]` in `crates/server/src/config/models.rs` / parsed in `crates/server/src/config/entries.rs`, bound in `crates/server/src/routes/bindings.rs`):

  ```toml
  [[models.entry]]
  slug = "llm:hf:Qwen/Qwen4-35B-GGUF:qwen4-35b-q4_0.gguf"
  aliases = ["qwen4-35b", "qwen4-35b-q4_0"]
  advertise_as = "qwen4-35b" # explicit default; must be in aliases (or the slug)
  ```

- Keep capability overrides per entry as today; aliases never carry their own capability meaning (capability is a property of the bound slug/entry).

## Acceptance criteria

- [ ] One canonical slug binds to N advertised names; stable logical and versioned/quant variant names resolve to the same bound entry.
- [ ] `advertise_as` (explicit default marker) selects the `/v1/models` `id` and default resolution target; missing/implicit first-alias ordering is not the source of truth.
- [ ] Config validation rejects duplicate names across entries, collisions with another entry's canonical slug, advertise_as not in the name set, and ambiguous/empty names, with errors that name both sides.
- [ ] `/v1/models` advertises the default id plus the alias/name set; request resolution accepts slug + all declared names; unknown names return a named 4xx (no implicit fallback).
- [ ] Existing slug-only and single-alias entries keep their current behavior when `advertise_as` is absent/migrated by an explicit compatibility rule documented in the change.
- [ ] No weights downloaded; no network/GPU in tests; per-test temp dirs only.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

- Name resolution is a security/authorization surface: aliasing must not let a request reach a different bound model than the operator declared, and collision checks must run on the full merged config (not per-file) to prevent TOCTOU/stale-read splits between scan and bind.
- Parallel request resolution reads the bound catalog; the binding table must be built atomically at startup/reload and then treated as immutable read-only state (no data races, no partial map visibility).
- Rollback/compat: existing configs with `aliases = [...]` and no `advertise_as` need a deterministic migration rule (either explicit backfill or a documented one-release compat default) so startup does not fail spuriously; document the rule in code and ticket outcome.
- Observability: resolution failures and collision errors must name the requested name, the candidate slug(s), and the config source entry; do not silently pick a winner.
- Idempotency: reloading the same config yields the same binding map; no duplicate alias accumulation across reloads.

## Non-goals

- No implicit fallback to a "closest" model/name.
- No remote peer model-id mapping or federation binding (see `TASK-remote-model-id-capability-mapping.md`).
- No runtime download/provisioning of weights; names bind only to locally present registry slugs/matches.
- No capability semantics inferred from alias strings.

## Outcome (2026-12-06, lane `feat/p2-local-model-alias` — implemented, NOT finalized)

- **`advertise_as` marker.** `ModelEntryConfig` (`crates/server/src/config/models.rs`) gained
  `advertise_as: Option<String>`; `[[models.entry]] advertise_as = "…"` parses in
  `crates/server/src/config/entries.rs`. The marker must be one of the entry's `aliases` or its
  own `slug` (config error naming the entry and its declared names otherwise).
- **Default selection.** `ModelBindings` (`crates/server/src/routes/bindings.rs`) carries a
  slug → default map; `display_alias` returns the explicit default, and only falls back to the
  first alias when no marker is declared. **Compat rule:** an entry without `advertise_as`
  behaves exactly as before (first alias is the served `id`) — no migration is required and no
  existing config fails to load.
- **Merged-config name rules (config load, before any scan).** One advertised name belongs to
  exactly one entry; no entry may claim another entry's canonical slug; empty/whitespace-only
  names are errors instead of silently dropped names. Errors name both sides. The scan-dependent
  rules (two entries binding one file, an alias colliding with another model's registry slug, a
  name-bearing `match` hitting several files) stay hard errors in `bind_entries`.
- **Catalog + resolve.** `ModelCatalogEntry` gained the additive `aliases` name set
  (`crates/api-types/src/api/models.rs`, skipped when empty, regenerated TS in
  `packages/web-ui/src/gen/api-types.ts`). One predicate — `ModelCatalogEntry::matches_name` —
  now backs every resolution site (`routes/openai_chat.rs::resolve_model_entry`,
  `swap::CachePolicy::for_request`, `swap::catalog_llm_inputs`), so `id`, `slug` and **every**
  declared name resolve to the same bound entry; an unknown name resolves to nothing and stays
  the route's named 4xx (no implicit fallback).
- **Registry-cache roundtrip.** The cached `aliases` rows carry the served `id` first (and a
  `(slug, slug)` marker row when the default names the entry's own slug), so the offline
  fallback still advertises the declared default. Known ceiling: the cache has no default
  column, so the fallback's name order is default-first rather than declaration order
  (`ponytail:` note in `bindings.rs`).
- **Tests.** `config::tests::models_entry_advertise_as_and_name_collisions`,
  `routes::tests_bindings::advertise_as_selects_the_served_id`, and
  `tests/bindings.rs::cache_roundtrips_aliases_overrides_and_explicit_default`; every existing
  `ModelCatalogEntry`/`ModelEntryConfig` literal was updated for the new fields.


git issue: d2c0f3c
