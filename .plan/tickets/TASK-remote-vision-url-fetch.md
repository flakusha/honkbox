# TASK: Opt-in remote image URLs for vision

Status: in-progress
Priority: P2
Epic: epic-llm-expansion
Owner: decision-lane
Acceptance: an opt-in `vision.remote_image_urls` config fetches allowlisted `http(s)` image URLs safely and advertises `vision.remote_urls` in `/v1/capabilities`; default stays data-URI-only.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run codegen:check`
Links: `.tmp/research/ReviewedExpansion-RemoteVisionURLs.md` §Recommended design
Resources: local HTTP fixture server on an assigned port; no real external network

## Change

- Default off. Allowlist exact hosts or CIDRs; deny loopback, private,
  link-local, CGNAT, and cloud-metadata ranges, including after redirects.
- Resolve and pin the address; re-check on every redirect to avoid DNS rebinding.
- Cap body at 10 MB, timeout at 10 s, allow only `image/png|jpeg|webp`, and
  reject `Content-Encoding` chains that bypass the size check.
- Reuse the existing data-URI decoder; hash fetched bytes into the job sidecar.
- Named errors: `image_url_host_not_allowed`, `image_url_too_large`,
  `image_url_timeout`.

## Acceptance detail

Tests cover private host, oversized body, bad MIME, redirect to a denied host,
and one successful allowlisted fetch. No generic HTTP client surface or `file://`.

- [x] Private host denied before connect, oversized body rejected (declared + streaming cap), bad MIME rejected, redirect to denied host denied, allowlisted loopback fetch rewraps bytes.
- [x] No generic HTTP client surface (chat-only fetch path) and no `file://` (non-`http(s)` stays `image_url_unsupported`).

## Outcome (decision-lane, 2026-12-05 - written, UNVERIFIED: no build/test by operator order)

`[vision] remote_image_urls` (file-only, default off) + `remote_image_allowlist`
(exact hosts / IP/CIDR) gates an `http(s)` fetch in the three chat routes:
per-hop allowlist authorization, resolve + pin, 10 s budget, 10 MiB cap
(declared-length pre-check + streaming enforcement for lying servers),
`image/png|jpeg|webp`-only MIME, `Content-Encoding` rejection, max 3
redirects with re-authorization, credential-bearing URLs refused, no proxy.
Fetched bytes are re-wrapped as `data:` URIs through the existing decoder;
the journal then hashes turns embedding those bytes (sidecar record with no
journal change). `vision.remote_urls` advertised in `/v1/capabilities`.
Named errors: `image_url_host_not_allowed` (400), `image_url_too_large`
(413), `image_url_timeout` (504, `#[ignore]` stall test — never CI), plus
`image_url_fetch_failed` (502: non-2xx/DNS/redirect overflow) and
`image_url_unsupported` (400: bad MIME/encoding/scheme). Judgments: statuses
beyond the ticket's names are standard 413/504/502; rebinding guard denies
DNS names resolving into denied ranges unless a covering IP/CIDR entry
explicitly allows them (so the loopback test server works via an explicit
`127.0.0.1` entry). Risks: uncompiled — `resolve`/`chunk`/`Stream` API
shapes, `json!`-style and `Duration` const use in tests, and the
`#[ignore]` timeout path need `cargo test --locked -p honkbox-server`;
`bun run test:server` + `codegen:check` still to run; TS bindings not
regenerated; `.tmp/research/ReviewedExpansion-RemoteVisionURLs.md` link in
the ticket is stale (file absent — design derived from the ticket text).
`POST /v1/tokenize` still rejects remote URLs (counting endpoint, out of
scope).
