# BUG: llm spill diagnostic snapshot is always empty (RF-F3)

Status: done (2026-12-13)
- Verified: `cargo test --locked -p honkbox-llm-worker` (82 passed / 1 ignored); `cargo clippy --locked -p honkbox-llm-worker --all-targets -- -D warnings` 0; `cargo fmt --check -p honkbox-llm-worker` 0; `bun run plan:index:validate` PASS. Completed by takeover lane after rf-f3-f9 provider 429 exhaustion; takeover gate fix limited to `SpillOp::Decode` field docs + fmt in kv_spill.rs.
Priority: P2
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: after the fix, the diagnostic snapshot written for a `KvSpill::DropOldest` over-budget prompt holds the last spilled page KV state (non-empty file at `report.spill_path`), and the resident window decode still starts from a cleared cache. The KV cache is cleared between paging pages only, never after the last page before the snapshot.
Verification: `cargo test --locked -p honkbox-llm-worker` (82 passed / 1 ignored at filing); `kv_spill::spill_ops` schedule tests assert clear-between-pages and simulate a fake KV cache proving the snapshot is non-empty (empty under the old order).
Links: `crates/llm-worker/src/backend.rs` `drop_oldest_prefix` (master lines 1360-1394); `crates/llm-worker/src/kv_spill.rs` `spill_ops`/`SpillOp`; `.tmp/intercom/WORKORDER-rf-f3-f9-2026-12-12.md`; `.tmp/intercom/PATCH-BRIEF-next-codegen-2026-12-12.md` section 9 (RF-F3).
Resources: pure schedule extraction plus fake-KV simulation tests; no model, GPU, or multi-page spill harness exists or is needed.

## Evidence

The paging loop in `drop_oldest_prefix` decoded every spilled page and cleared the KV cache after each page, including the last, then wrote the diagnostic snapshot from the already-cleared cache. The spill file was therefore always zero bytes. The pre-fix code (merge-base `b864ec48`) captured the last page KV state; the unconditional clear arrived with the paging loop.

## Fix

Extract the page/clear/snapshot order as a pure schedule (`kv_spill::spill_ops`): decode pages, clear only between pages, snapshot while the last page is resident. The backend loop executes that schedule; the clear preceding the resident-window decode (after the snapshot) is unchanged.

## Non-goals

No multi-page spill test harness in the live backend (loss-contract tests drive `SpillFile` directly); the schedule-level tests are the durable guard. Snapshot contents remain diagnostic-only and are never read back.


git issue: 4ff7220
