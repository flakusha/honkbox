# TASK: audit runtime facts: enforcement vs advertisement

Status: proposed
Priority: P2
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: `docs/guide/configuration.md` gains a runtime-fact table tracing each fact published from `runtime_config` (NSFW, python/rerank, signed URLs, scopes) from config source through accessor and `GET /v1/capabilities` field to the enforcing call site with its named refusal; every row is classified "enforced", "advertise-only", or "middleware-only" with code evidence, and no new gate or runtime behavior change lands.
Verification: `bunx markdownlint-cli2 docs/guide/configuration.md`; `bun run check`; `rg -n 'nsfw_facts|python_enabled|rerank_supported|signed_url_facts|scope_facts' crates/server/src` cross-checks the accessor list.
Links: `.tmp/research/config-toml-internal-interfaces-2026-12-05.md:63,65,69`; `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md:42`; `.tmp/research/honkbox-gap-tickets-review-2026-12-05.md:50`; `TASK-runtime-env-doc-contract.md` (env-var docs only); `BUG-capabilities-rerank-flag-without-ranker.md` (one fact only).
Resources: doc-only; no runtime code, no new capability field, no model/GPU/network.

## Change

- Add a table section that names the interface split: `LoadedConfig` resolves `nsfw`/`python`/`auth_facts` (`crates/server/src/config/load.rs:257-268`) and `runtime_config` publishes the shared facts (`crates/server/src/runtime_config.rs:156-179`), while `AppConfig` carries only the auth config, not `auth_facts` (`crates/server/src/routes/state.rs:96-99`). State that this split is intentional, not a missing gate.
- Trace NSFW: advertised from `nsfw_facts` at `crates/server/src/routes/capabilities.rs:522-531`; enforced in the single classifier path `crates/server/src/nsfw.rs:74-112` (`Decision::Blocked`, named 501 reasons "nsfw classifier binary is not configured" / out-of-range score) called by `routes/images_generate.rs:1079-1086` and `routes/images_edit.rs:626-634`. Mark `policy = off` / disabled as "no annotation", never as an unproven refusal.
- Trace python/rerank: advertised at `crates/server/src/routes/capabilities.rs:439-441,522-531`; enforced at `crates/server/src/routes/python_sidecar.rs:16-30` (named 501 marker `python sidecar unavailable:`, capability row in the message). Keep `features.python_sidecar` and `features.rerank` as separate rows with their distinct predicates, as pinned by `BUG-capabilities-rerank-flag-without-ranker.md`.
- Trace signed URLs: advertised at `crates/server/src/routes/capabilities.rs:533-536`; enforced at `crates/server/src/routes/content_urls.rs:77-90` with named 503 codes `signed_urls_disabled` / `signed_url_unavailable`, and read again at `routes/job_content.rs:271`. State that the fact carries an env NAME, never a secret value (`runtime_config.rs:156-172`).
- Trace scopes: advertised at `crates/server/src/routes/capabilities.rs:537-543`; enforced in `crates/server/src/salvo_middleware.rs:76-91` (`insufficient_scope_response`, including the `read` check when a request mints a credential) and mapped for consumer identity at `crates/server/src/routes/middleware.rs:129-140`. State that scope env entries are names, not values.
- For each row, record the refusal status/message or code as implemented today; where a fact is published but has no request-time enforcement, say so explicitly and name the capability-only reason. Do not add a new predicate, gate, or status code to make a row look enforced.

## Acceptance criteria

- [ ] All four facts (NSFW, python/rerank, signed URLs, scopes) have a row with config source, accessor, capability field, enforcement site (or explicit "advertise-only"/"middleware-only"), and named refusal.
- [ ] The NSFW row names `Decision::Blocked`, both image call sites, and the two named 501 reasons; it does not claim enforcement on routes that never call the classifier.
- [ ] The python/rerank row keeps `python_sidecar` distinct from `rerank_supported` and names the 501 marker; no new "true flag ⇒ working route" assertion beyond what `BUG-capabilities-rerank-flag-without-ranker.md` already pins.
- [ ] Signed-URL and scope rows name the implemented named codes/`insufficient_scope_response` and state env-NAME-only semantics.
- [ ] No secret values, no new capability fields, no runtime behavior change; env-var documentation stays in `TASK-runtime-env-doc-contract.md`.

## Caveats

- This is a truth audit, not a normalization ticket: a mismatch found here is recorded, not silently fixed by editing a route.
- `runtime_config::FACTS` is a first-wins `OnceLock`; do not describe runtime edits as reloadable.
- Keep the table inside the existing configuration guide; no new doc family for one table.

## Non-goals

- No new enforcement gate, refusal, or capability field.
- No config schema/example generator (the generated-schema parity idea was deliberately narrowed in `TASK-config-example-docs-parity.md`).
- No env-var inventory (`TASK-runtime-env-doc-contract.md`) and no per-fact code fixes (`BUG-capabilities-rerank-flag-without-ranker.md` is done).
