# TASK: Shared model library semantics

Status: done (2026-12-06; infra-contracts-lane)
Priority: P3
Epic: epic-external-tools
Owner: unassigned
Acceptance: library resolve/admission semantics defined for method, routing, conflicts, and dangling targets; user files never moved
Verification: `cargo test --locked -p honkbox-registry --lib shared_library`
Links: `.tmp/research/api-provisioning-extended-fields-2026-11-25.md` §2; `crates/registry/src/lib.rs`; `crates/llm-runtime/src/memory.rs`
Resources: per-test tmp dirs; fixture JSON; port 0; no shared state

## Change

- Semantics only, no package-manager build: `method` is `symlink` (unix data-dir default) vs `config-pointer` (JSON path ref where symlinks need privilege); never copy or move user files silently.
- Model-type routing: `<data>/Models/<category>/` where category is the registry scan root (reuse `comfy:`/`stt:`/`tts:`/`ocr:` roots).
- Collision: same digest dedupes/refcounts; same slug with different digest returns `409 slug-conflict` naming both digests; never silent overwrite.
- Dangling target (moved file/broken link) resolves as `410 gone` plus catalog `missing` flag; admission refuses with `404 model-missing`; no auto re-download.
- Library sidecars `<target>.library.json` (renamed 2026-12-24 (wave47 F2): avoids the `<target>.sha256.json` admission-sidecar collision) carry `{sha256, bytes, mtime, generator}`; derived-weight fingerprint schema is [UNKNOWN].
- Library root is read-only to consumers; writes only via the provisioning route.

Neural-network weight/tokenizer license and inference-use applicability are the responsibility of the operator; honkbox records digest/source and never clears, grants, or assumes a license.

## Acceptance criteria

- [x] Symlink-vs-config-pointer method selected per platform without moving user files.
- [x] Same-slug/different-digest returns 409 naming both digests; dangling target returns 410 with `missing` flag.
- [x] Sidecar fields recorded; no verbatim checkpoint/weight filenames in code or tickets.


git issue: ef0f495

## Outcome

Added `crates/registry/src/shared_library.rs` (exported from `lib.rs`): a
read-only consumer catalog with named `LibraryError` codes and HTTP statuses
(`slug-conflict`/409 naming both digests, `gone`/410 with the `missing` flag,
`model-missing`/404 for admission, `invalid-slug`/400 for traversal),
`method_for_platform` (symlink on Unix, config pointer elsewhere),
`library_path` routing into `<data>/Models/<category>/` for the five registry
roots, and a read-only `plan_provision` that dedupes same-digest entries,
refuses conflicts/missing targets and never copies, moves or creates a user
file. Sidecar JSON carries exactly `{sha256, bytes, mtime, generator}`;
derived-weight fingerprint schemas remain [UNKNOWN] and were not invented.
No provisioning HTTP route, dependency or write path was added: writes stay
with the provisioning route, and license responsibility stays with the
operator (only digests/sources are recorded).

Six library tests cover platform method and read-only planning,
dedupe/refcount, named conflict, dangling-target `gone` vs admission
`model-missing`, sidecar round-trip and root routing/traversal. All passed in
both the filtered and full scoped suites: 6/6 and 71/71, 0 failed.

Gates: `rustfmt --edition 2024 --check` exit 0;
`CARGO_TARGET_DIR=/tmp/cargo-honkbox-codegen flock -w 600 .../serialize-codegen.lock timeout 20m cargo test --locked -p honkbox-registry --lib` exit 0. No server/ash/sys crate was built by this lane.
