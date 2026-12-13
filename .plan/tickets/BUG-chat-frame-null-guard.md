# BUG: streamChat throws TypeError on non-object JSON frames (RF-F9)

Status: done (2026-12-13)
- Verified: `packages/web-ui/src/chat.test.ts` 2 passed, web typecheck 0, padding 0 (rf-f3-f9 lane gates at handoff; takeover lane made no F9 code change and verified the diff as-is). chat.ts effective lines 302 to 306, pre-existing over-ceiling under the non-strict padding gate — recorded, not split.
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: `streamChat` skips non-object SSE JSON frames (`null`, arrays, numbers, strings) instead of throwing `TypeError`; object frames with an `error` field still throw `Error(String(frame.error))`; token frames are delivered unchanged. The never-re-run-over-partial-output guard uses an explicit streamed flag, not a rendered-text comparison.
Verification: `packages/web-ui/src/chat.test.ts` (2 passed at filing: token frames interleaved with `null`/`[1]`/`42` frames are delivered, nothing throws; pre-fix this rejects with TypeError); web typecheck EXIT 0; padding gate EXIT 0 (chat.ts 302 to 306 effective lines, pre-existing over-ceiling, non-strict — recorded, not split).
Links: `packages/web-ui/src/chat.ts` `streamChat` (master lines 112-127) and the partial-output guard (master line 362); `packages/web-ui/src/chat.test.ts`; `.tmp/intercom/WORKORDER-rf-f3-f9-2026-12-12.md`; `.tmp/intercom/PATCH-BRIEF-next-codegen-2026-12-12.md` section 9 (RF-F9).
Resources: stubbed `globalThis.fetch` SSE body in bun test; no server, network, or model needed.

## Evidence

`JSON.parse` can yield `null`, an array, or a scalar. `frame.token` on `null` throws `TypeError`, and the `"error" in frame` check throws on scalars, so one malformed frame killed the whole chat stream instead of being skipped. Separately, the partial-output guard compared rendered text against the assistant label, coupling a correctness guard to DOM text.

## Fix

Type the parsed frame as `unknown` and skip anything that is not a non-null object before touching `.token` or `"error" in` (arrays fall through both checks and are skipped). Replace the text comparison with an explicit `streamed` flag set by the token append callback.

## Non-goals

No change to the SSE protocol, error-frame semantics, or the POST fallback. chat.ts size: the +4 effective lines land on a pre-existing over-ceiling file under a non-strict padding gate; splitting the file is out of scope.


git issue: a32188e
