# Decision: federation peer-capacity snapshot schema `honkbox.mesh.load.v1` (2026-12-08)

Status: accepted (decision record; no code change in this record).
Ticket: `.plan/tickets/TASK-federation-capacity-snapshot-schema-decision.md`.
Grounding: `.tmp/research/federation-load-capacity-signal-2026-12-05.md` and code
at master `a6c91e68`.

## Verdict

A versioned, read-only, observational snapshot schema `honkbox.mesh.load.v1`
is accepted. It reports what admission and the residency ledger already know;
it is **not** a reservation, lease, or capacity promise — "observation is not
reservation" holds (`crates/server/src/mesh_discovery.rs:1-7,96-105`). All
fields are derived from existing signals; no field requires new device
telemetry.

## Field table

Required unless marked optional. Unknown fields must be ignored by consumers
(additive versioning: `v1` never gains a required field; `v2` would).

| Field | Req/Opt | Type / semantics | Code-derived from |
| --- | --- | --- | --- |
| `schema` | req | constant `"honkbox.mesh.load.v1"` | literal |
| `observed_at_ms` | req | Unix ms when the snapshot was computed | same freshness clock as `now_ms()` (`crates/server/src/mesh_discovery.rs:379-384`) |
| `ttl_ms` | req | how long the snapshot may be trusted | mirrors `DiscoveryCache::ttl_ms` (`crates/server/src/mesh_discovery.rs:98-111`); recommended default 300000 |
| `fresh` | req | `observed_at_ms + ttl_ms >= now`; consumers MUST discard stale snapshots | same pattern as `Entry::reachable` (`crates/server/src/mesh_discovery.rs:85-94`) and `stale` (`:137-141`) |
| `admission.queue_wait_secs` | req | resolved queue wait bound; 0 = queueing disabled | `admission::queue_wait_secs()` (`crates/server/src/admission.rs:88`), as surfaced in capabilities (`crates/server/src/routes/capabilities.rs:534`) |
| `admission.retry_after_secs` | req | the hint carried by 429s | `RETRY_AFTER_HINT_SECS` (`crates/server/src/admission.rs:95`), surfaced at `crates/server/src/routes/capabilities.rs:535` |
| `admission.kinds[]` | req | per-kind `kind`, `queue_cap`, `ttl_secs`, `reserved`, derived `accepting` | ledger `admission_info()` + `admitting_route` (`crates/server/src/routes/capabilities.rs:112,379,540-546`; queue caps `crates/residency/src/lib.rs:298-328`) |
| `capacity.<resource>.capacity` / `.committed_estimate` | req | configured capacity and committed-demand sum, explicitly labeled estimates — never device measurement | read-only `/v1/queue` mapping of `resource_snapshot()` (`crates/server/src/routes/queue.rs:53-67,106-119`; `crates/residency/src/lib.rs:1484-1501`) |
| `models[]` | opt | `id`/`workload_class` already advertised by this instance | existing mesh discovery observation entries (`crates/server/src/mesh_discovery.rs:40-83`) |
| `instance_id` | **not available — no claim** | omitted in v1: no stable instance identity exists in code | — |
| `signals.health`, `signals.metrics_path` | opt | liveness verdict and fixed `/metrics` path | existing `/health` liveness route and metrics exporter |
| free VRAM, tokens/sec headroom, request-count promise, lease fields, per-user/prompt data | **no claim, forbidden** | no code measures real device free memory or per-request cost; explicitly out of schema | — |

Example (illustrative, matches the research sketch):

```json
{
  "schema": "honkbox.mesh.load.v1",
  "observed_at_ms": 1765150000000,
  "ttl_ms": 300000,
  "fresh": true,
  "admission": {
    "queue_wait_secs": 0,
    "retry_after_secs": 1,
    "kinds": [
      { "kind": "llm", "queue_cap": 1, "ttl_secs": 0, "reserved": false, "accepting": true }
    ]
  },
  "capacity": {
    "gpu_slots": { "capacity": 1, "committed_estimate": 0 },
    "vram_bytes": { "capacity": 0, "committed_estimate": 0, "managed": false }
  },
  "models": [{ "id": "llm:models--org--Model/snapshots/<sha>/model.gguf", "workload_class": "chat" }],
  "signals": { "health": "ok", "metrics_path": "/metrics" }
}
```

Freshness/TTL rules: `fresh` is recomputed by the consumer at use time;
anything stale is discarded, never "probably fine" — long GPU jobs can
outlive coarse TTLs, so staleness is the safe default.

## Backpressure mapping

| Condition | Existing signal | Peer-safe state / retry guidance |
| --- | --- | --- |
| queue disabled and busy | 429 `no_wait` (`crates/server/src/admission.rs:17-32`) | transiently saturated; retry after `retry_after_secs` |
| queue full | 429 `queue_full` | saturated; back off |
| wait bound exceeded | 429 `queue_timeout` | saturated over the wait window; back off |
| demand never fits | 503 `oversized` | hard mismatch; do not retry unchanged |
| discovery stale/errored | `stale`/unreachable observation (`crates/server/src/mesh_discovery.rs:137-170`) | snapshot untrusted; avoid routing to this peer |
| unhealthy / unreachable | `/health` not ok or transport failure | remove from candidates |

## Follow-up surface (one, smallest)

Additive read-only field on the existing mesh discovery surface: extend the
`/mesh/v1/models` response document with an optional `load` object carrying
the `honkbox.mesh.load.v1` snapshot. Peers already fetch this document with
the same bearer and bounds (`crates/server/src/mesh_discovery.rs`), so no new
endpoint, no new auth surface, and non-mesh consumers ignore the field.
Proposed ticket name (to be filed when picked up): mesh load snapshot on
`/mesh/v1/models` — schema module + additive serialization + a golden
fixture; no reroute policy change (load-aware selection stays a separate
decision).
