# Stable prompt prefixes and layout diagnostics

How to author prompts so a served model reuses its cached prefix, and how
to observe whether reuse is actually happening (`[swap]
prefix_layout_diagnostics = true`).

## Authoring stable prefixes (no message rewriting)

A prefix is cacheable when the earliest rendered blocks are byte-stable
across requests. honkbox never rewrites your messages, so stability is the
caller's discipline:

1. **Lead with system turns.** Put policy, tool manifests, and other
   never-changing context in `role: "system"` messages at the very front.
   Diagnostics classify leading system blocks as *stable* and everything
   after as *volatile*.
2. **Append, never edit.** Multi-turn conversations grow by appending new
   turns; changing an earlier turn's text invalidates the cache from that
   block onward.
3. **Keep volatile data late.** Timestamps, retrieval results, and
   per-request instructions belong in the last user turn — anything earlier
   cuts the shared prefix at the first differing block.
4. **Deterministic rendering.** The same conversation must serialize
   identically: no random ordering, no locale-dependent formatting inside
   the stable region.

There is no transform and no rewriting in this path. The observed layout
is the layout you sent.

## What the diagnostics report

With `[swap] prefix_layout_diagnostics` enabled, each
`/v1/chat/completions` request records one bounded observation (metrics
label `honkbox_prefix_layout_total{outcome}` plus a bounded in-memory
ring):

- `rendered_tokens` / `rendered_hash`: the original rendered prompt's
  token count and SHA-256 (per-block, via the pipeline's own tokenizer
  seam — no inference touched).
- `stable_blocks` / `volatile_blocks`: leading system-role blocks vs the
  rest.
- `lcp_tokens`: longest cached prefix — tokens of the leading run of
  blocks whose canonical hashes match the previous request under the same
  verified identity.
- `prefill_tokens`: `rendered_tokens - lcp_tokens`.
- `ttft_ms`: backend-reported time to first token.
- `outcome`: `hit` (LCP > 0), `miss`, `identity_incomplete` (missing
  verified identity — a diagnostic miss, never a stable sentinel), or
  `excluded_attached` (backend without local token/prefix
  instrumentation).

Strictly observational: enabling diagnostics never alters admission,
generation, response bytes, or cache keys, and no prompt text or raw cache
key is ever logged, labeled, or stored.

## Preregistered thresholds

Before a transform or prefix experiment is promoted, register the
thresholds first; the workload evidence is then judged against them:

- **Minimum shared-prefix delta**: an experiment counts only if median
  `lcp_tokens` improves by at least **10% of `rendered_tokens`** (and the
  absolute gain is at least 256 tokens) versus the baseline population.
- **Sample size / confidence**: at least **200 observations** per arm;
  the prefill-time delta must hold at **95%** confidence (paired by
  `rendered_hash` where possible).
- **Quality tolerance**: answer-quality regression (rubric or eval set) no
  worse than **1 point in 100**; refusal/safety rate must not increase.
- **Latency guardrail**: TTFT median must improve or stay flat; a p95 TTFT
  regression above **5%** fails the experiment regardless of prefill
  savings.
- **Cost of change**: a changed early block must cut `lcp_tokens` at that
  block — if the observed LCP does not track the edit point, the layout is
  not the lever and the experiment is off.
