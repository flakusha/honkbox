<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip) -->

# Decision: XDG processing-history ledger (2026-12-20)

Status: accepted (design record only; no code, no migration, no new dependency)
Ticket: `.plan/tickets/TASK-processing-history-ledger-design-record.md`
Grounding: `.tmp/research/procedural-modeling-history-ledger-xdg-2026-12-13.md`
(Topic A, §6 decisions). The ledger has no implementation yet; this record
fixes the design a later slice must follow.

## Core statement

**The processing-history ledger is state, lives beside the existing data dir
at `<data_dir>/history`, and reuses the existing artifact CAS, artifact read
semantics and signed-URL scheme without adding a second resolver, a second
signing scheme or a new dependency.** Every payload is content-addressed by
SHA-256; consumers hold named reference leases while they use an entry; GC
only removes entries not covered by a live lease, subject to the retention
and quota rule below.

## State-class root

The ledger root is `<data_dir>/history`. It is **state**, not data and not
cache, per the XDG Base Directory Specification ("state data that should
persist between (application) restarts", with "actions history" as its own
example). Cache is disposable and may be cleared by the OS or user at any
time; placing the ledger there would destroy operator processing history.
Data is for portable user-facing documents; the ledger is machine state.

The root is resolved by the **existing** data-dir resolver in
`crates/server/src/config/core.rs` (`located_data_dir`, `resolve_data_dir`,
`finalize_data_dir`; XDG-state default `$XDG_STATE_HOME/honkbox` else
`$HOME/.local/state/honkbox`, with `--data-dir` > `HONKBOX_DATA_DIR` >
`[core] data_dir` > default). The ledger adds:

- **no second resolver** and **no new environment variable**;
- one root only, so Windows/macOS need no separate ledger path logic — the
  data-dir resolver is the only place that knows OS conventions and the
  ledger is always `<resolved data dir>/history`;
- paths stored inside the ledger are **relative to the ledger root**, so a
  moved ledger stays self-consistent;
- a missing, moved or corrupt ledger index degrades to "no prior history",
  never a startup failure (same best-effort contract as the registry cache).

## CAS layout

The ledger reuses the existing CAS owner `crates/server/src/artifacts/store.rs`
(`ArtifactStore`; content-addressed path `blobs/<aa>/<sha256>`, completed
sidecar `blobs/<aa>/<sha256>.json`, per-call token `.part` staging, fsync and
rename publish). It does not introduce a second CAS implementation.

```
<data_dir>/history/               # ledger root (state class)
  index.sqlite3                   # run index, step lineage, refcounts/leases
  blobs/<aa>/<sha256>             # CAS blob (zstd-framed or raw, see policy)
  blobs/<aa>/<sha256>.json        # sidecar metadata (same convention as store.rs)
  runs/<run_id>.json              # per-run manifest (human-readable)
  dict/<run_id>.zdict             # optional per-run zstd dictionary
  tmp/                            # .part staging for index/aux files
```

The artifact id is the SHA-256 of the bytes (`store.rs` already keys blobs
this way). Every blob, sidecar and index update lands as `.part` +
`fsync(file)` + `rename` + `fsync(dir)`, matching the existing store/jobs
discipline. Publish order is **blob first, index entry second**; a crash
between them leaves an orphan blob reclaimed by GC, never a dangling index
entry. Concurrent writers of the same digest rely on the existing idempotent
rename behavior (identical target content; an existing target is success).

### Read / range semantics

The ledger read API reuses the existing artifact read semantics owner
`crates/server/src/artifacts.rs` and its helpers in
`crates/server/src/artifacts/routes.rs`:

- `Accept-Ranges: bytes` and strong `ETag: "<sha256>"`;
- single `Range: bytes=a-b` → `206` with `Content-Range`; bogus, multi-range
  or unsatisfiable ranges → `416` with `Content-Range: bytes */<size>`;
- `If-Match` stale → `412`; `If-Range` stale → full `200`;
- the same sidecar parsing and range math helpers rather than copies.

Byte ranges address the **stored** bytes. A range over a zstd-framed blob is
a compressed byte range, not a payload range; consumers that need random
access to raw payload ranges either fetch the whole blob or rely on the
per-entry, independently addressable layout below. No new framing semantics
are invented here.

## Signed URLs

The ledger reuses the existing signed-URL scheme owner
`crates/server/src/signed_urls.rs` (`SignedQuery{expires,sig,scope}`,
HMAC-SHA256, constant-time compare, `READ_SCOPE = "read"`) and the existing
mint route `crates/server/src/routes/content_urls.rs`
(`POST /v1/content-urls`). **No second signing scheme is introduced.**

The existing scheme must be reused verbatim for ad-hoc transport / "another
application asks for a blob now" URLs. Durable cross-app links do **not**
embed a signed URL (signed URLs are short-lived): a durable link carries the
immutable id (`sha256`), uncompressed byte size, media type/format, schema
version, retention class and producer lineage; the consumer resolves it
through the read API with its normal bearer scope. The exact widening of the
signed tuple (pseudo-job id vs. ledger step id) is an implementation detail
for the later slice; it keeps the same HMAC construction, expiry, scope and
query shape.

## Compression policy

Per-entry (per-step) compression is the default; the ledger never builds one
solid archive, because a step must be independently addressable and GC must
remove one file at a time. The producer declares the payload class; honkbox
does not sniff-and-guess. The stored entry records `compression`
(`"zstd"` or `"none"`), `bytes_uncompressed`, `bytes_stored` and a
`schema_version`.

| Payload class | Store as | Recompress? | Rationale |
| --- | --- | --- | --- |
| JSON / manifests / text logs | zstd | worth it | compressible structured/text data |
| ASCII mesh (OBJ, PLY-ascii), GLSL, source | zstd | worth it | compressible text |
| Raw binary vertex/index/voxel buffers | zstd (low level) | worth it | floats/indices compress measurably; level pending measurement |
| PNG / JPEG / EXR / WebP | none | wasted | already entropy-coded |
| Draco / meshopt-compressed GLB | none | wasted | already quantized/compressed by design |
| Already-zstd'ed intermediate | none (store as-is) | wasted | re-compressing compressed data |

Per-entry zstd frames are the proposed codec direction (BSD-3-Clause, already
transitively in `Cargo.lock` via `salvo-compression`). The optional per-run
trained dictionary with dictionary id recorded in entry metadata is a
candidate only: the `zdict_builder` feature is not present in `Cargo.lock`
today, so its availability and cost are unmeasured and tied to the open OD-27
`zstd` dependency question. Whether `zstd` becomes a direct workspace
dependency is **OD-27, open** (see decision table). Compression levels and
ratios are not fixed in this record; see `Measurements to run`.

## Reference-lease rule

The CAS is the single owner of payload bytes; a consumer owns only its
reference. A consumer that links to an entry registers a **named lease**
(`sha256` + consumer identity + retention class; release by the consumer or
expiry). While a lease is live:

- GC must **not** remove the referenced entry, regardless of TTL;
- quota accounting still counts the entry, and quota pressure reports which
  leases block eviction instead of silently orphaning the consumer;
- removing a leased entry requires the consumer's release, lease expiry, or
  the operator's explicit purge.

GC removes only entries with **no live lease/reference**, in eviction order
`ephemeral` → `intermediate` (oldest first) → `final` (oldest first). A
consumer resolving a link to a GC'd step must get a specific "step evicted"
error, not a generic cacheable 404. This lease model makes "honkbox GCs a
step another app still references" impossible by construction.

## GC, quota, lineage and dedupe layout

- **Retention classes**: `final` (keep until quota/operator purge),
  `intermediate` (shorter TTL), `ephemeral` (delete with the run). Numeric
  TTLs are open (OD-25).
- **Quota**: the ledger has its own byte budget, separate from the jobs GC
  cap (`DEFAULT_GC_TTL` / `DEFAULT_GC_MAX_BYTES` in `crates/server/src/jobs.rs`,
  overridable via `[jobs]` / `HONKBOX_GC_*`); the two pools must not silently
  share a number. Quota accounting sums `bytes_stored` of live blobs (not
  on-disk sizes, which differ under compression) and is enforced on
  admission as well as on GC. Numeric quota is open (OD-25).
- **Crash recovery**: sweep stale `*.part` from staging, reconcile
  blob-vs-index (drop index rows whose blob is missing; orphan blobs with
  zero references are GC-eligible).
- **Lineage**: steps form a DAG (`step_id`, `run_id`,
  `parent_step_ids[]`, `stage`, `sha256`, sizes, media type/format,
  `compression`, `schema_version`, `created_at`). Lineage vocabulary reuses
  the bundle manifest's `sha256` / `bytes` / `kind` / `format` and
  `derived_from{name,sha256}` from `crates/server/src/media_manifest.rs`.
  The index is SQLite (`rusqlite` is available in the workspace through the
  `honkbox-registry` crate dependency, not today a direct dependency of
  `crates/server`; adding one there would be a new dependency and is out of
  scope for this record), with a schema version and
  corrupt-db-is-recreated best-effort policy.
- **Dedupe**: identical payloads across runs share one CAS blob (CAS key =
  SHA-256 of the payload); each run still gets its own step id, so a retry
  is safe and does not double-store bytes. Refcounts/leases in the index
  drive GC reachability.
- **Cross-app writes**: authorisation reuses the existing bearer scopes
  (`write` for non-GET store requests, `read` for GET, `admin` for
  purge/GC); quota attribution reuses the consumer identity derived from
  the matched bearer-scope env name. No new scope vocabulary.

## Decision table

| Decision | Question | Status | Answer / source |
| --- | --- | --- | --- |
| OD-24 | State-class ledger root and portability mapping | answered | `<data_dir>/history` in the state class, resolved only by `crates/server/src/config/core.rs`; no new env var, no second resolver (research §6.1, A1). |
| OD-25 | Retention TTLs and ledger byte quota | open | Retention classes, eviction order and the separate-budget rule are fixed above; concrete TTLs and byte-quota values remain open (research §6.2). |
| OD-26 | External references as leases | answered | Lease-on-link: consumer registers a named reference lease; GC removes only unreferenced/expired entries and reports pinning (research §6.3, A5). |
| OD-10 | Compression policy per payload class | answered | Policy table above fixes compress vs. skip per payload class; compression levels/ratios freeze only after the measurements below (research §6.4, A4). |
| OD-27 | `zstd` as a direct workspace dependency | open | Not added by this record. `zstd` is already in `Cargo.lock` transitively via `salvo-compression`; promoting it to a direct dependency is left open (research §6.6). |

## Measurements to run

Every item below is **unmeasured** today; this record states no numbers.

- **Compression ratios per payload class** on real honkbox intermediates:
  JSON/manifests/text, ASCII mesh/GLSL, raw binary vertex/index/voxel
  buffers, pre-compressed images, Draco/meshopt GLB, already-zstd payloads.
- **Hashing throughput** for SHA-256 on the target hardware (with and
  without SHA-NI), and cold vs. page-cache-warm reads for multi-GB assets.
- **Re-compression cost** (encode + decode wall time and CPU) per payload
  class, and second-pass re-read cost for cold multi-GB outputs.
- **GC cost**: sweep/refcount pass time, crash-recovery reconciliation time
  and stale-`.part` sweep cost at a representative ledger size.
- **Dictionary and framing trade-off**: per-run trained dictionary gain and
  whether zstd seekable frames are worth the added complexity over
  per-entry independent files.

## Scope boundary

This record adds **no code, no migration, no new environment variable, no
second resolver, no new dependency, and no cross-store dedup ledger**.
B1–B5 asset checksumming (hash choice, streaming model hashing, checksum
homes, mismatch policy, relation to registry/provenance/downloads) is **out
of scope for this record**; it is noted here only so the boundary is
explicit. Any implementation, retention defaults, quota values, `zstd`
direct-dependency change (OD-27) or checksumming work needs its own ticket.