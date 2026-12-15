# Operations: jobs, events, topology

## Jobs & cancellation

Every admitted job is stamped with an `X-Job-Id` response header and
listed while live by `GET /v1/jobs`; a request refused before admission (bad
body, model without the required capability) never registers a job and carries
no header.

`POST /v1/jobs/{id}/cancel` and `DELETE /v1/jobs/{id}` have the same contract:
for every live id they mark the cooperative-stop token and return HTTP 200
`{"cancelled":true}`; an unknown or already-ended id returns 404. `cancelled`
means the token was marked, not that the work stopped.

`interruptible` is a separate field on `JobInfo` and `JobEvent`. Image jobs can
stop between images; sd.cpp also aborts a running single-image generation
mid-sampling, returning 409 `job_cancelled` with no partial render. Streaming
chat stops at the next token boundary. Sync chat/completions, embeddings, and
audio calls without a stop hook run to completion. Thus `job_finished` with
`cancelled:true` records a marked token, not necessarily early termination.

## Job events (`GET /v1/events`)

A read-only Server-Sent-Events feed for every registered job kind. Five job
events are each self-labeled in the JSON `event` field and the SSE `event:` line:

- `job_registered` — the route admitted the request; it may still be queued.
- `job_cancelled` — the cooperative-stop token was marked; not a completion event.
- `job_finished` — the request ended, with any outcome.
- `job_progress` — work advanced: `step`, `total_steps`, and optional `pct`.
- `job_result` — an artifact became available; a job may emit several, and this
  is not a completion signal.

Each `JobEvent` also rides in the SSE `id:` line as its monotonic per-process
`seq`. Keep-alive comments warm the connection.

A parseable `?since=<seq>` takes precedence over `Last-Event-ID`; otherwise the
header is used. With no parseable cursor the stream is live-only, never a 400.
A valid cursor replays only events with a greater `seq`, oldest first, from the
retained 256-event window, then continues live. `GET /v1/jobs` remains the
current-state snapshot.

A cursor older than that window, or a live subscriber that falls behind, emits
an `events_dropped` gap marker instead of the missed events. Its data is
`{"event":"events_dropped","skipped":N}`; it is not a `JobEvent`.

`JobEvent` fields (optional fields are omitted when not applicable):

| Field | Meaning |
| --- | --- |
| `seq` | Monotonic per-process sequence; also the SSE `id:`. |
| `event` | One of the five job event names above. |
| `id` | Live registry id (`job_<ulid>`), matching `X-Job-Id`. |
| `kind` | `chat`, `embeddings`, `images`, `transcribe`, `synthesize`, `translations`, `image_ops`, `blender`, or `ocr`. |
| `model` | Model slug when known. |
| `started_at_ms` | Registration time in Unix milliseconds. |
| `interruptible` | Whether the route can honor cancellation before completion. |
| `cancelled` | Whether a cancel had been requested at this event's point in time. |
| `step`, `total_steps`, `pct` | `job_progress`: completed units, total units (`0` when unknown), and percent `0..=100` (absent when total is `0`). |
| `artifact_id`, `sha256`, `size_bytes` | `job_result`: content-addressed id, artifact SHA-256, and byte length. |
| `artifact_name`, `artifact_kind` | `job_result`: producer name and artifact kind, distinct from job `kind`. |
| `artifact_index`, `artifact_primary` | `job_result`: zero-based emission position and preferred-artifact flag. |
| `annotations` | Optional NSFW annotations attached to the output. |

Sources: [`JobEvent` DTO](../../crates/api-types/src/lib.rs),
[`GET /v1/events` handler](../../crates/server/src/routes/jobs.rs); the served
schema is `GET /v1/openapi.json`.

## Release verification

For a release checkout, run the two master verification gates:

```sh
bun run codegen:check
bun run audit:gpu-slot
```

`codegen:check` proves generated TS bindings are fresh against `api-types`.
`audit:gpu-slot` fails when a server test takes the GPU slot without serializing
on its lock.

## Deployment topology

Three owners can want the same GPU, so keep them apart:

- honkbox's built-in LLM seam (`stub`, `llama.cpp`) — the in-process llama.cpp
  FFI wrapper is the legacy/fallback path (CPU-only hosts, offline tools, the
  `honkbox logits` dump); honkbox owns its swap ledger and residency lease.
- an externally managed `llama-swap` / `llama-server` — the operator owns that
  process and its VRAM; honkbox only calls it.
- the managed-app path (`FEAT-cli-app-manager`) — honkbox owns the process lifetime for declared `llama_server`/`comfyui` apps via config-only launch modes (`path`, `installation`, `script`), with no auto-start/restart.

The preferred LLM path is the managed or attached `llama-server`: a real
`llama-server` process owns the model and its VRAM and honkbox only speaks
HTTP to it. The in-process llama.cpp FFI wrapper stays available as the
legacy/fallback path.

Never point two of them at one bind address. Router mode stays an explicit
non-goal — a second GPU/VRAM scheduler next to honkbox's swap ledger and
residency lease is two schedulers for one device.

## ComfyUI management and reads

`POST /v1/apps/comfyui/start` explicitly starts the declared managed `comfyui`
app; `POST /comfyui/start` is its bearer-gated, admin-scoped convenience alias.
They share the same start branches and `ManagedApp` response and never
auto-start. Already running is 409; no manager, a disabled app, or an unsupported
platform is 501. These start routes are separate from the reads below.
[Source](../../crates/server/src/routes/apps.rs).

`GET /comfyui/status`, `GET /comfyui/queue`,
`GET /comfyui/history/{id}`, and `GET /comfyui/view` form a bearer-gated typed
read surface, not a raw ComfyUI wire proxy; no raw node-graph submission.
History returns typed artifact refs that `/view` can fetch; progress is
best-effort and absent when upstream history has none.

Managed ComfyUI runs an operator-owned checkout: `.venv/bin/python main.py` (`installation`) or a fixed launcher (`script`), or a `path` binary. honkbox does not run `uv sync`, install ComfyUI, bump revisions or auto-restart it. The recorded pair (2026-11-20) is fork `85037383c2f7f982a85b71f19601a43d28f53016` on upstream `995456d0188ffb51032c28f41527cfa82d87d8a9`; bump both together, deliberately. Point `[models].comfyui_dir` at the same model store instead of duplicating weights. Readiness probes `/queue`; detached mode reports `available: false` because a startup probe cannot prove a live upstream.

### Custom nodes: what HTTP can and cannot prove

Workflow templates are operator-authored immutable manifests under
`<data_dir>/comfy_workflows/templates.json`. Every manifest must declare
`runtime_policy: { "auto_install": false, "runtime_fetch": false }` (an
operator assertion, not remotely provable behavior; any other value is rejected
at template load), `required_class_types` equal to the graph's complete
`class_type` set, and operator-enumerated `forbidden_class_types` disjoint from
`required_class_types`. Workflow slot schemas accept only typed scalars and
existing honkbox artifact IDs — never URLs or file paths.

Before `/prompt`, honkbox makes one bounded `GET /object_info/{class}` per
required class (501 naming the missing class on `{}`, 502 on non-200 or
malformed JSON). The coarse external-tools `Workflow` capability is unchanged,
and bundle manifests record class visibility only — never pack provenance.

| Evidence | Honest meaning |
| --- | --- |
| `GET /system_stats` | ComfyUI version/devices, not pack identity |
| `GET /object_info/{class}` | Class exists now with that input schema |
| `GET /extensions` | JS asset directories, not pack provenance |
| Operator manifest/audit | Declared refs, patches, digests and policy, not HTTP proof |
| Live egress audit | Observed no fetch during that smoke run, not a permanent guarantee |

Operator-owned supply-chain and runtime policy (outside honkbox; honkbox never
runs `pip`, `git`, ComfyUI-Manager, registry installs, or generic URL
downloads):

- **Pinned packs**: track operator manifest fields `url`, `ref`, `extras`, and
  `patches` with immutable refs and recorded digests, and review source before
  updating.
- **Governance & audit**: set `WAS_BLOCK_AUTO_INSTALL` and enforce signed
  governance policy via `custom_nodes_deps.py audit`; audit failures block
  promotion.
- **Node whitelist**: maintain a default-deny node whitelist and explicitly
  review any class absent from policy (`/object_info` cannot supply this
  decision).
- **Pre-staged weights & no runtime fetch**: disable runtime auto-fetch for
  packs that otherwise pull control/video helpers (including
  ControlFoley/HunyuanVideoFoley paths), pre-stage weights and embeddings
  before ComfyUI launch, and point `extra_model_paths.yaml` at operator-owned
  weight directories.
- **Weight license/territory/revenue gate**: record license clearance before
  admitting weights (for example, LTX-2.x uses the Community License amended
  2026-11-11 with a $10M commercial threshold; MiniMax H3 excludes
  EU/UK/South Korea/USA and requires authorization above $20M annual revenue).
- **Blocked-egress smoke**: run live smoke tests with network egress blocked
  and retain a sanitized audit showing no Manager, install, download, or fetch
  endpoint was requested during the run.
- **Non-verifiable boundary**: HTTP probes cannot prove hidden network behavior
  or pack authenticity; never treat class visibility as pack provenance.

### Template weight pinning

A template's loader nodes name weights by their `ComfyUI` model-folder path
(`checkpoints/<file>.safetensors`). At template load honkbox resolves each
such name against the staged `[models].comfyui_dir(s)` roots — the folders the
model catalog scans — probes the container header and the SHA-256 once per
file version, and keeps a `(node, input) → slug + digest` map on the template.
The request takes no part in it: a slot that targets a loader's weight input
is refused when the template is parsed, so slots still cannot choose models.

The first load that pins a template writes
`<data_dir>/comfy_workflows/weights.lock.json`. A later load that finds other
bytes under the same graph digest fails closed with `weight digest mismatch`,
naming the node, the slug and both digests, before any upstream call or job;
the new bytes are never adopted. To accept a deliberately replaced weight,
delete that template's entry from the pin record and load again. Editing the
graph itself (another file name, another node) is a new pin set under a new
graph digest: a client that pinned the old digest already gets a 409.

Loader classes are enumerated: the core `nodes.py` loaders at the revision
cited in `crates/server/src/routes/apps/workflow_weights.rs`, plus
`ChordLoadModel`. Any other class whose name contains `Loader` or `LoadModel`
is refused by name at load — it would otherwise load weights honkbox cannot
see. A loader input that names no single staged file (a `diffusers` directory
tree, a TAESD pair, a name no root holds) fails the load with the slug named.

One exception keeps the curated manifest loadable: a loader input whose name
starts with `operator-set-` is a documented placeholder. Its template loads
without a probe or a pin record, and every other template in the manifest is
pinned as usual; a run of that template is refused with the node and input to
set. Set the input to a staged file and load again to pin it.

### Ash pipeline cache

With an `ash-*` backend enabled, every Vulkan pipeline creation is logged
with its kernel name and wall-clock time. The driver's pipeline cache is
kept under `<data_dir>/ash/pipeline-cache/<device-uuid>` and reloaded on the
next start of the same driver; delete that directory to start cold. A
driver without a device UUID, a damaged or foreign file, or a refused cache
only means pipelines compile at run time as before.

Limits, stated: the digest is checked per load, not at the moment `ComfyUI`
opens the file; a same-length replacement written within the filesystem's
timestamp granularity of the previous version is not noticed until the next
process start; and a weight swapped by someone who also edits `templates.json`
is a template edit, not a mismatch. `GET /object_info` still proves nothing
about weights: the pins are honkbox's own record of what was on disk when the
template loaded.
