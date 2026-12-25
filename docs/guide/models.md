# Models

## Delete a model (`DELETE /v1/models/{slug}`)

`DELETE /v1/models/{slug}` permanently removes a cataloged model's weight file
(or directory) from disk and drops its catalog entry. There is no trash and no
undo; recovery means downloading the model again. The `{slug}` may be an
operator alias or a registry slug (see `GET /v1/models`).

- **Unknown slug/alias:** `404` `invalid_request_error` (OpenAI-shaped envelope).
- **Resident, pinned, busy, or held by a live residency lease:** `409`. Unload
  the model first (`POST /v1/models/{slug}/unload`); an in-flight or leased
  model is refused until the lease/request releases.
- **Outside configured scan roots / unverifiable target:** `403`. Before any
  filesystem mutation the server resolves the catalog path (symlink-safe) and
  requires it to sit strictly inside one configured scan root. A path outside
  every scan root, a symlink that resolves outside a root, a scan root itself,
  or a target whose containment cannot be proven (for example unreadable
  metadata / an unresolvable target) is refused closed — no arbitrary path is
  deleted. The error body names the slug and refusal; host paths are logged
  server-side only.
- **Already gone (stale catalog snapshot):** idempotent no-op for the primary
  file; the catalog entry is still dropped. Recorded split-GGUF sibling parts
  are cleaned only when the model directory is provably inside a scan root.
- **Removal failure:** `500` (no host path in the client body).

For a complete split-GGUF group, the scan-recorded sibling parts are removed
with the primary (only recorded component paths; missing/escaped parts are
skipped with a server-side warning, not a request failure).
