# TASK: Vendor llama.cpp rev bump (≥ v1.1.1) with upstream-arch survey

<!-- markdownlint-disable MD013 MD060 -->

Status: done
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

- [ ] `vendor sync` converges and the tree links. (rev-move box — transferred to `TASK-qwen4-vendor-rev-bump.md`)
- [ ] Survey note lists per-arch verdicts with upstream commit references. (rev-move box — transferred to `TASK-qwen4-vendor-rev-bump.md`; survey half delivered current-pin verdicts at `1c2adc75f`, see box-status note below)
- [ ] Existing LLM smoke and `bun run check` stay green. (rev-move box — transferred to `TASK-qwen4-vendor-rev-bump.md`)

Deferred 2026-12-19: all three boxes are rev-move boxes transferred to TASK-qwen4-vendor-rev-bump.md (transferred ticket).

Box status (2026-12-13 writeback): all three stay unticked — they are the rev-move acceptance, which has not run (the survey stopped before any bump). What the survey did deliver is recorded in the `Outcome`/`Verified` sections below: the manifest-verified pin table and 19-patch ledger, the current-pin per-arch verdicts at `1c2adc75f` with upstream commit references, the Qwen4 case-48-only blocker verified in-tree, the ordered bump checklist and gates, and the rollback triggers. The new-rev sync/link, the post-bump arch re-survey (still UNVERIFIED-offline) and the green LLM smoke/`bun run check` all belong to the bump lane (`TASK-qwen4-vendor-rev-bump.md`).

## Non-goals

No loader code authored in-repo; no model weight downloads; no Qwen4-specific work (owned by epic-qwen4-support) beyond noting the shared rev.

## Outcome (survey half, 2026-12-10)

Survey complete on branch feat/upscale-hires-r8r9-2026-12-10 (R9 docs lane, landed on master in 114637f8): .tmp/research/vendor-bump-survey-2026-12-10.md (gitignored scratch, identical copies in the worktree and the dev checkout) covers the manifest-verified pin table (19 patches), current-pin arch verdicts (Ernie5_5/Molmo3/olmicro/Nemotron-Labs-Sigma all absent at 1c2adc75f), the Qwen4 case-48-only blocker verified in-tree, patch-rebase risk by layer, the ordered bump checklist and gates adopted from docs/guide/vendor-patch-stack.md, rollback triggers, and the undecided cadence/ownership question. STOPPED BEFORE ANY BUMP as instructed: no manifest or patch edits, no sync against a new pin. New-rev arch verdicts and case-40 presence are UNVERIFIED-offline (no fetch in this lane). Status was flipped to done for the survey half (2026-12-11 writeback); the rev-move acceptance itself has not run and remains owned by TASK-qwen4-vendor-rev-bump.md.

## Verified (survey writeback, 2026-12-11)

Source note: `.tmp/research/vendor-bump-survey-2026-12-10.md` (gitignored scratch; identical copies in the R9 worktree and the dev checkout).

- Pin table — manifest-verified pins for llama-cpp-sys-4 / llama-cpp-4 / audio-cpp-sys / whisper-rs-sys / diffusion-rs and the nested git pins (audio.cpp, stable-diffusion.cpp, ggml, libwebp/libwebm): survey `:19-29`. Declared patch entries **19** (11 diffusion-rs `0000`–`0009` incl. two `0009`s, 2 llama-cpp-sys-4 `1000`/`1200`, 1 llama-cpp-4 `1100`, 1 audio-cpp-sys `1200`, 4 whisper-rs-sys `2000`/`2100`/`2101`/`2200`); fresh-worktree sync at this pin applied 2+1+1+4+11 = 19 and converged: survey `:31-35`.
- Current-pin arch verdicts — `ERNIE5*`, `MOLMO3*`, `OLMICRO*` and any Nemotron-Labs-Sigma enum are **all absent** at `1c2adc75f` (0 matches in the synced `llama-arch.h`): survey `:44-47`. Verdicts for the new rev are **UNVERIFIED-offline** (needs the fetched ≥`74e7f44` tree): survey `:48-51`.
- Qwen4 case-48 verdict — verified in-tree today: `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/src/models/qwen4exp.cpp:169` accepts only `case 48: LLM_TYPE_A3B`, no `case 40`, so Qwen4 GGUFs fail with `LLM_TYPE_UNKNOWN`: survey `:53-59`. The delta being bought (`case 40: LLM_TYPE_35B_A3B` at `74e7f44`) is recorded at survey `:61-69`; its presence in a synced new tree is **UNVERIFIED-offline**.
- Patch-stack rebase risk by layer (high / unaffected / peripheral, incl. the `2101`-embeds-`2100` trap): survey `:71-88`.
- Ordered bump checklist and gates — adopted verbatim from `docs/guide/vendor-patch-stack.md:101-121` (pre-bump + the bump) and `:123-153` (post-bump regression gates, cheapest-first): survey `:90-112`.
- Rollback triggers plus the open cadence/ownership and git-pin-vs-tarball decisions (recorded, not decided): survey `:114-129`.

Status rationale: survey half is complete and verified (writeback 2026-12-11, operator-approved flip). The rev move itself remains open and is owned by `TASK-qwen4-vendor-rev-bump.md` (epic-qwen4-support phase-1 blocker). This writeback touched no `vendor.manifest.toml`, `vendor/` tree or rev.

## Outcome (writeback, 2026-12-13)

The survey half is done and is recorded in `.tmp/research/vendor-bump-survey-2026-12-10.md` (gitignored scratch): manifest-verified pin table and 19-patch ledger, current-pin per-arch verdicts at `1c2adc75f` (Ernie5_5/Molmo3/olmicro/Nemotron-Labs-Sigma all absent), the Qwen4 case-48-only blocker verified in-tree, patch-rebase risk by layer, the ordered bump checklist and gates, and the rollback triggers.

Open decision (Q3): bump cadence/ownership — no standing cadence exists and the owner/approver/trigger for the next llama.cpp move is still undecided (survey `:122-129`; `vendor-applied-state-bump-contract-2026-12-05.md` §9). The actual rev bump is not done here and is owned by `TASK-qwen4-vendor-rev-bump.md` (epic-qwen4-support phase-1 blocker); this writeback changed no `vendor.manifest.toml`, no `vendor/` tree and no rev.
