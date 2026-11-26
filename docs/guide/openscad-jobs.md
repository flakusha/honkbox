# OpenSCAD typed jobs

<!-- markdownlint-disable MD013 -->

`POST /v1/jobs/openscad` turns a closed, typed box or cylinder description into
one binary STL. It is an asynchronous `prop/v1` job: honkbox generates the SCAD
recipe, runs an operator-provisioned OpenSCAD executable under the process
supervisor, validates the STL, and publishes the mesh with a path-free manifest.

The request cannot contain SCAD source, command-line arguments, a filesystem
path, or an output-format choice. The only output format in this contract is
binary STL.

> Status: `POST /v1/jobs/openscad` is mounted. `GET /v1/capabilities`
> advertises `features.openscad` and `openscad_limits`; submission remains
> fail-closed when no engine or `parametric_mesh` capability is available.

This page describes the wire and publication contract. Availability is always
determined by the live capability responses below; installing an `openscad`
command is not sufficient.

## Provisioning and capability discovery

Configure the executable in `<data_dir>/honkbox.toml`:

```toml
[tools]
openscad_path = "/opt/openscad/bin/openscad"
timeout_secs = 5
```

`openscad_path` is file-only and defaults to unset, which resolves `openscad` on
`PATH`. There is no dedicated environment-variable override for this path.
`timeout_secs` is the shared external-tool probe timeout; its default is 5
seconds and accepted values are clamped to `1..=3600`. After changing the
configured path, restart honkbox. `POST /v1/external-tools/reload` re-probes the
configured tools without reinstalling or starting an engine.

Discovery runs only `openscad --version`, with a bounded timeout. A successful
probe records the exact reported version and the single capability
`parametric_mesh`. The probe does **not** execute a SCAD recipe or prove that a
mesh export succeeded.

Read any of these surfaces before submitting work:

| Surface | Meaning |
| --- | --- |
| `GET /v1/external-tools/openscad` | The probed tool record. |
| `GET /v1/external-tools/openscad?capability=parametric_mesh` | 200 only when that capability was proved; otherwise 501. |
| `GET /v1/capabilities` → `external_tools.tools` | The same OpenSCAD probe record among all discovered tools. |
| `GET /v1/capabilities` → `features.openscad` | `true` only when the OpenSCAD job route can obtain a probed engine. |
| `GET /v1/capabilities` → `openscad_limits` | The route's enforced request and runtime bounds. |
| `GET /v1/capabilities` → `queue.kinds` | The `3d` admission row, including the `openscad` job kind. |

The OpenSCAD tool record has these fields:

| Field | Meaning |
| --- | --- |
| `id` | Always `openscad`. |
| `version` | Exact version parsed from the successful `--version` probe; absent when no version was proved. |
| `capabilities` | `["parametric_mesh"]` after a successful probe; empty when unavailable. |
| `devices` | Empty for this CPU-oriented tool. |
| `available` | Whether the bounded probe succeeded. |
| `unavailable` | `not installed` or `probe failed: …`; absent when available. |

The route uses the shared `ResourceKind::ThreeD` admission bucket, whose
capability label is `3d`. No request field selects an admission kind.

### Limits

`openscad_limits` is authoritative for the server answering the request:

| Field | Enforced meaning |
| --- | --- |
| `min_dimension_mm` | Minimum box width/depth/height and cylinder diameter/height. |
| `max_dimension_mm` | Maximum box width/depth/height and cylinder diameter/height. |
| `min_segments` | Minimum cylinder segment count. |
| `max_segments` | Maximum cylinder segment count. |
| `max_output_bytes` | Maximum accepted STL byte count and largest request `output.max_bytes`. |
| `default_timeout_secs` | Wall-clock bound when `timeout_secs` is omitted. |
| `max_timeout_secs` | Largest accepted `timeout_secs`. The minimum is 1. |

Dimensions must be finite and greater than zero. Values are rejected, never
clamped. Independent STL validation also rejects an empty or malformed binary
STL, zero triangles, non-finite vertices, coordinates outside ±10,000 mm, and a
triangle count over the route's internal ceiling. Structural validation is not
mesh repair and does not assert watertightness or manifoldness.

## Submit a job

Send `Content-Type: application/json` to `POST /v1/jobs/openscad`. A box request
has this shape:

```json
{
  "manifest": 1,
  "prop": {
    "kind": "box",
    "width_mm": 40.0,
    "depth_mm": 20.0,
    "height_mm": 30.0
  },
  "engine": {
    "openscad_version": "2025.01"
  },
  "output": {
    "max_bytes": 1048576
  },
  "timeout_secs": 60
}
```

Use the exact `version` returned by capability discovery for
`engine.openscad_version`; the example version is illustrative. A cylinder uses
the other closed variant:

```json
{
  "kind": "cylinder",
  "diameter_mm": 20.0,
  "height_mm": 30.0,
  "segments": 32
}
```

| Request field | Contract |
| --- | --- |
| `manifest` | Required integer schema version; currently `1`. |
| `prop` | Required tagged object with `kind: "box"` or `kind: "cylinder"`. |
| `engine.openscad_version` | Required exact engine-version pin, checked before the process starts. |
| `output.max_bytes` | Required positive integer no larger than `openscad_limits.max_output_bytes`. |
| `timeout_secs` | Optional integer in `1..=max_timeout_secs`; defaults to `default_timeout_secs`. |

There is no `output.format`, `request_id`, `script`, `argv`, `path`, or
`prefix` field. All request-shaped objects deny unknown fields. Strings are not
coerced to numbers, and non-finite or out-of-range dimensions are invalid.

### Admission response

A valid admitted request returns HTTP 202, an `X-Job-Id` header, and:

```json
{
  "job_id": "job_01JQ8Z6M4N2P7R5T9V3W1Y0KHC",
  "status": "queued",
  "bundle": "01JQ8Z6M4N2P7R5T9V3W1Y0KHC"
}
```

`job_id` is the live registry id. `bundle` is the 26-character ULID used by the
bundle read routes; it is not the same id. `status: "queued"` describes
acceptance, not completion. A request rejected before admission creates no job
and has no `X-Job-Id` header.

### Pre-admission failures

Errors use the shared OpenAI-shaped `{ "error": { "message", "code" } }`
envelope.

| HTTP | `error.code` | Meaning |
| --- | --- | --- |
| 400 | `openscad_request_invalid` | Malformed JSON, unknown fields, or an attempt to supply SCAD/argv/path data. |
| 400 | `openscad_manifest_version` | Unsupported manifest schema version. |
| 400 | `openscad_parameter_invalid` | Invalid prop shape, dimension, segment count, or timeout. |
| 400 | `openscad_output_invalid` | Invalid output byte cap. |
| 400 | `openscad_idempotency_key_invalid` | Malformed key or a key outside the accepted 1..=128-character range. |
| 409 | `openscad_version_mismatch` | The requested OpenSCAD version does not exactly match the probed engine. |
| 409 | `openscad_idempotency_conflict` | The consumer reused a key with a different request. |
| 429 | `openscad_busy` | The `3d` admission queue is full or its wait bound expired; honor `Retry-After`. |
| 501 | `openscad_unavailable` | No probed OpenSCAD engine is available. |
| 501 | `openscad_unsupported_platform` | The host cannot provide the Unix process-group supervision this route requires. |
| 503 | `openscad_storage_unavailable` | No data dir is configured, so durable bundles and artifacts are unavailable. |

Bearer authentication and scope checks apply before route admission. A storage,
engine, or process failure after admission is a terminal job outcome, not a
retroactive change to the 202 response.

## Idempotency

`Idempotency-Key` is optional but recommended for retry-safe submission. When
present it must contain 1..=128 characters. The key is scoped by the
authenticated consumer: a configured scope's environment-variable name when
scopes match, otherwise a SHA-256 of the presented bearer key. Auth-off requests
share the anonymous consumer namespace. The credential itself is never used as
a manifest field.

For one consumer and key:

- The first submission reserves the key before engine/admission work.
- Concurrent identical submissions share one execution.
- An identical retry replays the original 202 body and the same `job_id` and
  `bundle`; it does not start a second OpenSCAD process.
- Reusing the key with any different canonical request field returns 409
  `openscad_idempotency_conflict`.
- A failed attempt is forgotten so a genuine retry can run. Once a 202 has been
  settled, that accepted response remains the replay result while retained.

The ledger is process-local, not a durable cross-restart exactly-once ledger.
It retains up to 256 settled entries and evicts the oldest settled entry first;
in-flight reservations are not evicted merely to meet the cap. Restarting
honkbox or evicting an entry can allow a new execution. Keep the key stable only
for the logical operation being retried; use a new key for intentionally
different work. Another consumer cannot replay the first consumer's response.

## Observe and cancel

The normal job surfaces apply unchanged:

- `GET /v1/jobs` lists the live entry with `kind: "openscad"` and
  `interruptible: true`. It is a liveness view, not history.
- `GET /v1/events` emits `job_registered`, then `job_result` only after a
  successful durable publication, and finally `job_finished`.
- `POST /v1/jobs/{job_id}/cancel` and `DELETE /v1/jobs/{job_id}` mark the live
  job's cancellation token and return 200 `{"cancelled":true}`.
- An unknown or already-ended registry id returns 404 from the cancel routes.

A cancel response means the token was marked, not that the process has already
stopped. The supervisor bridges the token into process-group termination, so an
accepted cancellation is interruptible rather than a stage-boundary request.
The terminal bundle status is authoritative. Completion may win a race with a
late cancel.

Use `bundle`, not `job_id`, for durable reads:

For a signed read, send `POST /v1/content-urls` with
`{"job_id":"<bundle ULID>","content_name":"manifest.json"}`. The request field
is still named `job_id`, but it carries the accepted `bundle` ULID, not the live
registry id. The returned relative URL names that same bundle and expires after
the configured signed-URL TTL.

| Route | Result |
| --- | --- |
| `GET /v1/jobs/{bundle}/content/status.json` | Terminal `done`, `failed`, or `cancelled` record. |
| `GET /v1/jobs/{bundle}/content/manifest.json` | Success manifest; absent on failure/cancel. |
| `GET /v1/jobs/{bundle}/content/output.stl` | The published STL on success. |
| `GET /v1/jobs/{bundle}/bundle.zip` | Deterministic ZIP of the allowlisted bundle files. |
| `GET /v1/artifacts/{artifact_id}/bytes` | The same STL bytes from the content-addressed artifact registry. |

`GET /v1/jobs/records` is the image-generation history surface and is not the
OpenSCAD completion API.

### Terminal outcomes

`status.json` has one of these shapes:

```json
{ "status": "done" }
```

```json
{ "status": "failed", "error": "the job exceeded its deadline" }
```

```json
{ "status": "cancelled" }
```

- **`done`** means the STL and manifest are durable, the terminal record was
  written last, and the success artifact was announced.
- **`failed`** covers engine nonzero exit, invalid/oversize STL, timeout,
  publication failure, and other execution errors. A timeout uses the message
  `the job exceeded its deadline`.
- **`cancelled`** means supervised execution ended from the cancellation token.

Every handled terminal outcome leaves a fetchable `status.json`. Failed and
cancelled bundles have no success manifest and emit no success `job_result`.
Partially staged files are not published as a success bundle. If the storage
device itself cannot accept the terminal write, no durable terminal record can
be guaranteed; honkbox reports that storage failure in its server log.

## STL, artifact, and manifest contract

A successful bundle contains exactly one model artifact, `output.stl`, plus
`manifest.json` and `status.json`. `output.stl` is binary STL, not ASCII STL. Its
byte length must equal `84 + 50 × triangles`, and it must pass byte, triangle,
length, finite-coordinate, and coordinate-bound validation before publication.

The artifact registry is content-addressed: `artifact_id` is the lowercase
SHA-256 hex digest of the exact STL bytes and is also the id accepted by
`GET /v1/artifacts/{id}/bytes`. `bytes` is the exact byte length. The manifest
artifact record's `kind` is `stl`; the `job_result` frame's `artifact_kind` is
`model`. There is no separate `role` field in `prop/v1`.

`manifest.json` has these fields:

| Field | Meaning |
| --- | --- |
| `manifest` | Schema version, currently `1`. |
| `openscad_version` | Exact probed engine version that ran the job. |
| `recipe_version` | `openscad-prop-v1`. |
| `recipe_sha256` | Lowercase SHA-256 of the generated SCAD recipe bytes. |
| `job.prop` | The canonical typed box/cylinder description, with no host paths. |
| `artifacts` | One `{name, kind, bytes, sha256, artifact_id}` record for `output.stl`. |
| `warnings` | Non-fatal notes; normally an empty array. |
| `stats.triangles` | Triangle count read from the validated binary STL. |
| `stats.min_mm` | Three-element minimum vertex bound in millimetres, ordered X/Y/Z. |
| `stats.max_mm` | Three-element maximum vertex bound in millimetres, ordered X/Y/Z. |

The manifest contains no executable path, staging path, credential, raw SCAD,
argv, or caller-controlled filename. `recipe_sha256` is a content digest of the
generated recipe, not a digest of a path or of the JSON request.

Publication is manifest-last and atomic:

1. Generate the recipe and run OpenSCAD in a private per-job work directory.
2. Read the produced bytes and validate the STL and requested output cap.
3. Hash the exact bytes and promote them into the artifact registry.
4. Stage `output.stl` and then `manifest.json`, fsync, and publish each file with
   a same-filesystem atomic rename.
5. Write `status.json: {"status":"done"}` last.
6. Emit `job_result` with `artifact_kind: "model"`, the artifact id, digest,
   size, name, and primary-artifact marker.

A consumer must treat the terminal `done` record and manifest as the completion
boundary. A `job_result` is an artifact notification, not a substitute for the
terminal record, and an interrupted read must never be interpreted as success.

## Security boundary

The trust boundary is the closed recipe, not OpenSCAD's general scripting
language:

- Numeric typed values are validated before admission and then formatted by
  honkbox into fixed box/cylinder SCAD. Caller text never becomes SCAD source.
- The executable and fixed argument vector are server-owned. The supervisor
  uses explicit arguments, no shell, null stdin, a private working directory,
  a wall-clock deadline, and a dedicated process group torn down on every exit
  path.
- No caller path, include, plug-in, Python callback, raw SCAD, printer command,
  or arbitrary argv crosses the API.
- Generated files are staged under honkbox's data dir. Bundle reads accept only
  the validated ULID and manifest allowlist, reject traversal and symlinks, and
  enforce byte caps.
- The process supervisor contains process lifetime; it is not an OS sandbox.
  Protect the honkbox service account, configured executable, and its parent
  directories. Replacing the binary between probe and execution is a
  time-of-check/time-of-use risk owned by host access control.

Capability discovery proves only that `--version` completed. It does not make an
untrusted executable safe and does not certify mesh output.

## loop-lore ownership

The named consumer is loop-lore
`TASK-openscad-parametric-render-via-cli-allowlist`. Ownership is deliberately
split:

| loop-lore owns | honkbox owns |
| --- | --- |
| Typed user intent and scene/prop identity | Tool discovery and exact version reporting |
| Authorization, approval, and policy | Closed `prop/v1` recipe profile and admission |
| Asset identity and downstream placement | `3d` resource admission and process supervision |
| Retry policy across its own workflow | Cancellation, STL validation, and artifact identity |
| Engine import, UV/material stages, and export bundles | Atomic bundle and manifest-last publication |

honkbox does not add a loop-lore job ledger or a generic DCC framework. It does
not perform mesh repair, engine import, native CAD round-trip, arbitrary
SCAD/Python execution, GUI/MCP control, automatic tool installation, or printer
actuation. Downstream engine-export and mesh-QA work consumes the published STL
and manifest; it is not part of this route.

Implementation tracking: `FEAT-openscad-parametric-prop-jobs` and the named
loop-lore consumer `TASK-openscad-parametric-render-via-cli-allowlist`.
Related operator contracts:
[job lifecycle and events](operations.md),
[configuration](configuration.md), and the served
`GET /v1/openapi.json` schema.

## Verification boundary

A live local OpenSCAD 2025.01 probe and box/cylinder CLI smoke passed during
implementation. That is not a CI guarantee: operators should verify their own
provisioned installation through the discovery endpoints and a small bounded
job, then compare the returned `artifact_id`, byte count, manifest hash, and STL
statistics before integrating the route into a workflow.

The deterministic contract checks are:

```sh
cargo test --locked -p honkbox-external-tools
cargo test --locked -p honkbox-server --test openscad_jobs
bun run codegen:check
```
