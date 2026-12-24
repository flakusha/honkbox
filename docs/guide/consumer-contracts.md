# Consumer contracts: model metadata, embeddings, rerank, systemone

What a generic OpenAI-compatible consumer may rely on when pointed at a
honkbox server, and what it may not. Everything here is documentation of
existing wire behavior — no DTO, route, config, or generated-type change is
implied by this page. Error-body shapes are described in
[API error envelopes](api-error-envelopes.md); request-shape quirks in
[OpenAI-compatible requests](openai-compat.md).

## Consumer-visible model metadata: `role-selection-stable-v1`

`GET /v1/models` returns the discovered-model catalog as an OpenAI-style
list envelope. A consumer that wants to pick a chat model from that list
may rely on exactly the following five items — nothing more. This boundary
is named `role-selection-stable-v1`; treating any field outside it as a
selection signal is not supported and will break silently when the catalog
changes.

Stable subset (all anchors read on the current tree):

1. **`id` is the role pin.** The served `id` is the entry's explicit
   `advertise_as` default when one is declared, else its first declared
   alias, otherwise the registry slug (`[V]
   crates/server/src/routes/catalog.rs:321-323`; `advertise_as` selection
   in `crates/server/src/routes/bindings.rs:29-35`; the marker is
   implemented and validated against the entry's own names in
   `[[models.entry]] advertise_as`, `crates/server/src/config/entries.rs:140-165`).
   Pin a consumer role's `model` string to the advertised `id`.
2. **`kind` is a negative chat filter only.** `kind == "llm"` passes; other
   known kinds fail; an absent `kind` stays chat-capable
   (`[V] crates/server/src/routes/catalog.rs:326`). Do not use `kind` for
   anything but excluding non-chat entries.
3. **Flat `tool_calling` and `context_length` are advisory.**
   `tool_calling` mirrors the operator-overridable capability flag
   (`[V] catalog.rs:334`, overrides at `:297-311`); `context_length` comes
   from GGUF metadata or is `null` (`[V] catalog.rs:312-315,328`). Both are
   hints; neither is a guarantee.
4. **`slug` is diagnostic.** The canonical registry identity, useful for
   logs and server-side resolution; never a role-pinning key
   (`[V] catalog.rs:325`).
5. **`ModelInfo.raw` (everything else in the entry) is debug-only.** Any
   field a consumer does not map to a typed field above is carried verbatim
   for debugging; building selection logic on it is unsupported
   (mapping evidence: `.tmp/research/consumer-model-metadata-passthrough-2026-12-06.md:73-97`).

Non-signals — fields that carry no selection signal regardless of consumer
logic:

- `owned_by` is the constant `"local"` (`[V] catalog.rs:327`).
- `max_output` stays `null`: honkbox has no per-model output ceiling
  (`[V] catalog.rs:329-331`).
- `thinking` stays `false`: no honkbox model declares thinking support
  today (`[V] catalog.rs:332-333`).
- The nested `capabilities`, `metadata`, `components`, `path`, and `bytes`
  fields have no typed consumer field in the generic OpenAI-compatible
  mapping path (`.tmp/research/consumer-model-metadata-passthrough-2026-12-06.md:73-97`).
- Flat `modalities` emits `"vision"` where some consumers check `"image"`
  (`[V] catalog.rs:335-339`). Aligning that vocabulary is a consumer-side
  decision, not a wire change from honkbox.

Explicit non-claims. `role-selection-stable-v1` does **not** provide:

1. No capability- or modality-derived role eligibility (vision, audio,
   image, embeddings, decision roles) — nested `capabilities` and
   `modality` are discarded by the generic mapper path.
2. No provenance/variant/family selection — `metadata`, `components[]`,
   and alias sets are server-side identity concerns, not consumer
   selection keys.
3. No automatic role assignment from catalog metadata — a consumer pins
   roles explicitly to an advertised `id`.

Alias rule: pin roles to the advertised `id`, never the `slug`. Requests
carrying the `id`, the raw `slug`, or any declared alias all resolve
through one predicate, `ModelCatalogEntry::matches_name`
(`crates/api-types/src/api/models.rs:281-283`; chat resolution at
`crates/server/src/routes/openai_chat.rs:75-80`), but the slug can move
when the underlying file changes, while the operator's explicit
`advertise_as` default (or, absent one, the first declared alias) is the
stable pin. Name collisions are hard errors at startup/refresh, never
silent rewrites (`crates/server/src/routes/bindings.rs:121-133` rule
list, checks in `bind_target` at `bindings.rs:214-219`; `advertise_as`
binding at `bindings.rs:209-213`).

## Embeddings and rerank consumer pilot preconditions

### `POST /v1/embeddings`

- `model` is required and trimmed; an omitted or empty model is a 400
  (`[V] crates/server/src/routes/embeddings.rs:47`).
- An unknown alias/slug is a 404 `model_not_found`
  (`[V] embeddings.rs:49-55`).
- A known model without `capabilities.embeddings = true` is a 400
  `not_embeddings_capable` — a chat GGUF is refused by name, never loaded
  (`[V] embeddings.rs:56-68`).
- Extra top-level fields such as `input_type` or `provider` are ignored:
  `EmbeddingsRequest` has no `deny_unknown_fields`
  (`[D] .tmp/research/honkbox-loop-lore-media-parity-2026-12-06.md:101-103`;
  DTO at `crates/api-types/src/api/chat_embeddings.rs:7-21`).

### `embedding` (the model kind) vs `POST /v1/embeddings` (the route)

The word "embedding" names two unrelated things; operators and consumers
should keep them apart.

- Registry/API model kind `embedding` (`ModelKind::Embedding`, serialized
  lowercase in the `kind` field of `GET /v1/models` entries) is a
  Stable-Diffusion **textual-inversion** asset: comfy `embeddings`-category
  files the image pipeline uses as prompt-conditioning inputs. It is not a
  vector-embedding model; the SD runtime, not `/v1/embeddings`, is what
  consumes it (classification in
  `crates/registry/src/lib.rs:190-191,441-448`; DTO comment
  `crates/api-types/src/api/models.rs:18-19`).
- `POST /v1/embeddings` is the OpenAI-style vector endpoint. Its gate is
  the resolved catalog entry's `capabilities.embeddings = true` — a known
  entry without that flag is a 400 `not_embeddings_capable` and is never
  loaded (`crates/server/src/routes/embeddings.rs:56-68`). For vectors,
  point an `[[models.entry]]` at an embedding **GGUF** (the 400 message
  says the same); a textual-inversion file is a prompt-conditioning asset
  for SD workflows, not an input to this route. Obvious embedding GGUFs —
  a known embedding `general.architecture` in the header, or a
  conservative file-name token when no arch is declared (GGUF files only —
  the token fallback never applies to non-GGUF weights such as
  `.safetensors`) — are advertised
  `capabilities.embeddings = true` with `chat`/`completion` off
  automatically (kind stays `llm`; detection in
  `honkbox_registry::is_llm_embedding_candidate`). An explicit
  `capabilities.embeddings` override in `[[models.entry]]` is only needed
  to opt out or for models the detector does not recognize. Opting out
  with `capabilities.embeddings = false` only removes the embedding flag —
  `chat` stays off (a bert-family encoder cannot serve chat), so serving
  such an entry as a chat model additionally needs the companion
  `capabilities.chat = true` override.

Operator rule of thumb: `kind: "embedding"` in `/v1/models` → leave it to
the image side; an `llm` entry on an obvious embedding GGUF → already
embeddings-capable, chat off; anything else → declare a separate entry on
an embedding GGUF with `capabilities.embeddings = true`.

### `POST /v1/rerank`

- Both wire shapes are accepted: TEI `texts[]` and Jina `documents[]`
  (string or `text`/`content` object); `texts` wins when both are sent
  (`[V] crates/server/src/routes/rerank.rs:24-63,76-88`).
- `model` is optional in the request body
  (`[V] rerank.rs:57-59`). The consumer still needs a rerank model or
  role on its own side; the server does not pick one.
- `features.rerank` must be `true`, or the route answers a named 501
  ("rerank unavailable: no ranker model configured") instead of a score
  (`[V] rerank.rs:103-110`). `features.rerank` is a field of the
  `GET /v1/capabilities` response (`[V]
  crates/api-types/src/api/capabilities.rs:388-390`), set from the same
  predicate the route guards with
  (`crates/server/src/routes/capabilities.rs:515-517` →
  `runtime_config::rerank_supported()`, defined at
  `crates/server/src/runtime_config.rs:128-136`) — it is a capability
  report, not a config key; the underlying switch is the python sidecar
  (`[python] enabled` plus a non-empty `model_allowlist`). When the
  request omits `model`, the first allowlist entry is used
  (`[V] rerank.rs:152-155`). There is no claim that rerank works without
  a configured ranker seam.
- Point `RERANK_BASE_URL` at the honkbox `/v1` base (the client appends
  `/rerank`) and supply a rerank model/role
  (`[D] .tmp/research/honkbox-loop-lore-media-parity-2026-12-06.md:96-100`).
- The route is served at both `/v1/rerank` and `/v1/rerank/`
  (`[V] crates/server/src/routes/rerank.rs:198-216`; mounted in
  `crates/server/src/salvo_routes/generation.rs:25`).

### Audio boundary

Native `POST /v1/transcribe` and `POST /v1/synthesize` are the wired paths
for generic consumers today. The OpenAI-shaped audio routes
(`/v1/audio/transcriptions`, `/v1/audio/speech`) and `POST /v1/systemone`
need adapters or explicit wire decisions on the consumer side — pointing
config at them is not sufficient
(`[D] .tmp/research/honkbox-loop-lore-media-parity-2026-12-06.md:79-83`).

## `/v1/systemone` is not a drop-in decision endpoint

`POST /v1/systemone` shares its path with the loop-lore decision client's
route, but the wire contracts are not the same. Pointing a loop-lore-style
decision client at honkbox produces silent fallbacks, not visible errors,
because the client discards any response it cannot validate. The
code-level mismatches:

- `SystemOneResponse` has no `model` field — the top-level response keys
  are exactly `answers` and `usage`
  (`[V] crates/api-types/src/api/systemone.rs:118-125`). The request
  accepts an optional `model` (registry slug/alias or the startup model;
  absent keeps the configured model) but the response never echoes it
  (`[V] crates/api-types/src/api/systemone.rs:67-76`).
- The request uses `deny_unknown_fields`; extra fields such as
  `temperature` fail deserialization with a 400
  (`[V] systemone.rs:64-76`).
- Choice `criteria` is `String`-only (`option id → criterion text`);
  `null` criterion values fail deserialization
  (`[V] systemone.rs:45-48`).
- A `score` answer is a string `level` (`score: String`) plus a numeric
  `confidence` — not a finite numeric score
  (`[V] systemone.rs:93-99`).
- A `noul` answer is `abstain: bool` plus `confidence` — not a numeric
  in `0..=1` (`[V] systemone.rs:100-106`).
- Non-stub deployments return a named 501 prefixed `decision_unsupported`
  (`[V] crates/server/src/routes/systemone.rs:27,177-180`); only the stub
  static pipeline serves the route today
  (`[D] .tmp/research/honkbox-loop-lore-media-parity-2026-12-06.md:104-108`).

Whether honkbox adds `model` to the response or the consumer relaxes its
validator is a wire-contract decision, deliberately not made here.
