# TASK: Narrow verification gates for llama-cpp-sys link-source

<!-- markdownlint-disable MD013 MD034 -->

Status: in progress (2026-12-06; validator landed, gate evidence open)
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: after `FEAT-llama-cpp-sys-link-source.md` and `TASK-llama-cpp-sys-prebuilt-identity-manifest.md` land, the narrow gate set is green and recorded in this ticket: negative fixtures for missing path, relative path, wrong ABI sentinel, wrong patch hash, and unchanged default `vendor`; `cargo test --locked -p honkbox-llm-worker` under default and `--no-default-features`; `bun scripts/check-default-link.ts`; native attribution via `cargo deny check licenses bans advisories`, `bun run notice:check` and `bun run spdx`. A Linux Vulkan/lavapipe smoke is optional and only runs when a real prebuilt exists — none exists today. No full-suite rerun, no C++ rebuild benchmark, no KLD/t/s numbers, no model download.
- (OPEN GAP) No recorded run of the full negative-fixture table (missing path, relative path, wrong ABI sentinel, wrong patch hash, unchanged default `vendor`), `cargo test --locked -p honkbox-llm-worker` in both feature shapes, `bun scripts/check-default-link.ts`, `cargo deny check licenses bans advisories` or `bun run spdx` exists in this ticket. Patch unit tests at `vendor_patches/1200-llama-cpp-sys-4-link-source.patch:662-694` cover only sentinel and patch-hash cases.
Verification: commands above; record exit codes and the negative-fixture table in this ticket's Outcome.
Links: `scripts/check-default-link.ts:1-20,218-228`; `crates/llm-worker/src/tests.rs`; `package.json:17-24,31,44`; `about.toml:1-7`; `deny.toml:5-14`; `NOTICE:8198-8199,10100`; `.github/workflows/ci.yml:167-195`; `.tmp/ci-link-2026-12-01.log:12,261`
Sources: `.tmp/research/llama-cpp-sys-linkage-options-2026-12-05.md` §§1.3, 2 row C, 4; `.tmp/research/llama-cpp-sys-system-lib-feasibility-2026-12-05.md` §§5, 6.4, 6.5
Resources: existing stub suite and link gate; fixture strings only (no GGUF, no network, no new dependency).

## Scope

- Drive the validator through one fixture table: missing directory, relative instead of absolute path, wrong/missing `llama_cpp_rs_decode_hooks_abi_v1`, one altered source-patch hash, and unset/`vendor` producing the current source build. Each row names the expected named error or the no-change assertion; no real llama model and no network.
- Run the existing worker stub suite in both feature shapes so symbol/link regressions show up without a GGUF, then the 91-binary/10-crate default-feature link gate for duplicate or missing ggml symbols.
- Run the attribution gates because a native library outside the Cargo graph is invisible to `cargo-about`/`cargo-deny`; a passing NOTICE alone must not be read as proof that a system-linked binary is attributed (research B §5).
- Keep the lavapipe smoke strictly conditional on a real prebuilt (research B §6.4); today it is a documented non-run, not a blocked acceptance item.

## Non-goals

- Distro/vcpkg/Homebrew-as-is libraries, `dlopen` of full libllama, or a validation-free switch: these remain non-goals of the linked tickets.
- New CI jobs, workflow edits, full `bun run ci`, performance benchmark, KLD/t/s run, model or DSO download, and any change to the vendored patch stack, lockfile, license policy or `NOTICE` contents.

## Verification Notes (2026-12-06)

- Validator code: `vendor_patches/1200-llama-cpp-sys-4-link-source.patch:149-446`, registered at `vendor.manifest.toml:64`; default `vendor` path untouched (`:38,61-93`).
- `bun run check` passed in the 14:08 finalize (`.tmp/giwt/runs/20261205T140828-2385869-finalize/meta.json:20`, gate chain in `check.log:84`), including `notice:check` but not deny/spdx or the two worker feature shapes. `bun scripts/vendor-patches.ts sync --dry-run` on this checkout fails on gitignored vendor-scratch drift, not on a ticket-code defect.