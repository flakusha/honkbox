# Realtime envelopes

One JSON envelope set shared by SSE (`GET /v1/events`,
`POST /v1/chat/stream`), WebSocket (`GET /v1/chat/websocket`), and
later WebTransport. Additive optional fields are feature-detected by
presence; no envelope is ever renamed or renumbered.

## Chat stream (`POST /v1/chat/stream`, WS text frames)

| Envelope | Shape | Terminal? |
| --- | --- | --- |
| token delta | `{"token": "<piece>"}` | no |
| completion | `[DONE]` (bare sentinel, not JSON) | yes (success) |
| error | `{"error": "<message>"}` | yes (failure) |
| cancelled | `{"error": "cancelled"}` | yes (client disconnect / cancel) |

SSE framing is `data: <payload>\n\n` per frame; `[DONE]` arrives as
`data: [DONE]`. The WebSocket adapter forwards these payloads
byte-for-byte as text frames, so WS and SSE outputs agree exactly
(contract-tested). A stream never emits an error frame AND `[DONE]`.

## Job events (`GET /v1/events`, snapshot `GET /v1/jobs`)

| Envelope | `event:` line | Notes |
| --- | --- | --- |
| `job_registered` | `job_registered` | route admitted the request |
| `job_cancelled` | `job_cancelled` | cancel REQUESTED, not completed |
| `job_finished` | `job_finished` | request left the registry (any outcome) |
| `job_progress` | `job_progress` | `step`, `total_steps`, `pct` |
| `job_result` | `job_result` | `artifact_id`, `sha256`, `size_bytes` |
| backpressure | `events_dropped` | `{"event":"events_dropped","skipped":N}` |

`data:` carries the `JobEvent` JSON; the frame's `event:` line carries
its label. `events_dropped` is NOT a transition: the cursor predates
the retained window (or a live subscriber lagged), and N names the
honest gap. "Not listed" is not "drained" — drain honesty holds. On
`job_progress`, `pct` is omitted when the total is 0.

## Capability flags

`GET /v1/capabilities` → `features.realtime`:

| Flag | Meaning |
| --- | --- |
| `sse` | SSE streams available |
| `websocket` | WS chat available |
| `webtransport` | a WT endpoint serves these envelopes (`false` in v1) |
| `binary_frames` | binary frame payloads (`false` in v1: text JSON only) |
| `datagrams` | datagram envelopes (`false` in v1) |

## Message/token deltas, generation progress

Progress rides `job_progress` (`step`/`total_steps`/`pct`); deltas ride
`{"token": …}` frames. Presence / seen-state is future work: no
presence DTO ships in v1, and consumers must not infer delivery from
stream position.

## Non-goals

New endpoints, queue-semantic changes, a binary/audio payload design,
and an OpenAI-Realtime-style voice event lifecycle are out of scope.
