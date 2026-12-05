# BUG: Qwen4 MTP sidecar draft classification may miss qwen4exp-arch sidecars

Status: proposed
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: registry draft detection provably classifies the ggml-org Qwen4 MTP sidecar GGUFs as draft models — either because they carry an mtp-marked arch (then this ticket records the no-op with header evidence) or via an extended `is_draft_arch`/`is_draft_file_name` rule (then code + fixture test).
Verification: `cargo test --locked -p honkbox-registry` (fixture test); one manual header inspection of a real ggml-org MTP sidecar GGUF recorded in this ticket
Links: `.tmp/research/qwen4-support-2026-12-05.md` §5 (gap: Qwen4 MTP sidecars **reuse the `qwen4exp` arch id**; whether ggml-org's sidecars carry an mtp-marked arch or need a filename rule is UNVERIFIED) + §6 item 5; `crates/registry/src/lib.rs:294-315`
Resources: one operator-supplied sidecar GGUF header read (digest/source recorded, no download in CI); classification change is registry-local

## Change

- First verify: read `general.architecture` + filename of a real
  ggml-org MTP sidecar (BF16/Q8_0/Q4_0 variants).
- If the arch is mtp-marked → no-op; record the header evidence and close.
- If not (research suggests `qwen4exp` reuse) → extend the draft match in
  `crates/registry/src/lib.rs:294-315` (arch substring and/or filename token)
  so sidecars classify as drafts without false-positives on main models.

## Acceptance criteria

- [ ] Sidecar header evidence (arch string, filename pattern) recorded in this ticket.
- [ ] Fixture test proves the classification outcome (no-op also gets its regression test).
- [ ] No main-model GGUF is misclassified as draft by the new rule (negative test).
