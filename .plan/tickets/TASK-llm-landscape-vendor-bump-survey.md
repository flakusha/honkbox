# TASK: Vendor llama.cpp rev bump (≥ v1.1.1) with upstream-arch survey

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P0
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: the vendored llama.cpp moves from crates.io 0.12.0 (rev 1c2adc75f, 2026-11-15) to an upstream git rev ≥ 74e7f44 / v1.1.1 with the patch stack regenerated and each shortlist arch either loading or explicitly recorded as unsupported upstream; a dated survey note covers Ernie5_5, Molmo3, olmicro and Nemotron-Labs-Sigma presence in the new rev.
Verification: `vendor sync` converges; `cargo build --locked -p honkbox-server` links; existing LLM smoke green; survey note committed under `.tmp/research/`.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §0, §3, ticket 1; `.tmp/research/qwen4-support-2026-12-05.md` §3 (PR #33626 merged 74e7f44 2026-12-03; crates.io 0.12.0 is the latest publish, so git is the only path); `vendor.manifest.toml:41-47`; `TASK-vendor-llama-cpp-sys-bump-0.12.0.md` (prior bump procedure).
Resources: upstream git clone + patch-stack regeneration; no model downloads; crates.io 0.12.0 verified latest via API 2026-12-05.

## Change

- Ledger/checklist half, done: `docs/guide/vendor-patch-stack.md` records the 19-entry applied-patch ledger at the current pin and the bump regression gate order; execute its checklist when running this bump.
- Point the vendor manifest at upstream git ≥ 74e7f44 instead of the crates.io tarball; regenerate the 0000 C-ABI patch first, re-verify the 1000 mtmd vendor-hash and 2000-whisper patches.
- Grep the new rev's `src/llama-arch.h` for Ernie5_5, Molmo3, olmicro and Nemotron-Labs-Sigma; record support or absence with commit hashes.
- Record any new loader requirements (mmproj, draft sidecars) affecting the epic's smoke and capabilities tickets.

## Acceptance detail

- [ ] `vendor sync` converges and the tree links.
- [ ] Survey note lists per-arch verdicts with upstream commit references.
- [ ] Existing LLM smoke and `bun run check` stay green.

## Non-goals

No loader code authored in-repo; no model weight downloads; no Qwen4-specific work (owned by epic-qwen4-support) beyond noting the shared rev.

## Outcome (survey half, 2026-12-10)

Survey complete on branch feat/upscale-hires-r8r9-2026-12-10 (R9 docs lane, landed on master in 114637f8): .tmp/research/vendor-bump-survey-2026-12-10.md (gitignored scratch, identical copies in the worktree and the dev checkout) covers the manifest-verified pin table (19 patches), current-pin arch verdicts (Ernie5_5/Molmo3/olmicro/Nemotron-Labs-Sigma all absent at 1c2adc75f), the Qwen4 case-48-only blocker verified in-tree, patch-rebase risk by layer, the ordered bump checklist and gates adopted from docs/guide/vendor-patch-stack.md, rollback triggers, and the undecided cadence/ownership question. STOPPED BEFORE ANY BUMP as instructed: no manifest or patch edits, no sync against a new pin. New-rev arch verdicts and case-40 presence are UNVERIFIED-offline (no fetch in this lane). Status stays proposed because this ticket acceptance is the bump itself, which has not run; the bump lane completes the UNVERIFIED-offline items.
