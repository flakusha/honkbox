// Reading the running server's OpenAPI document: the route rows, the
// request hints and the per-route notes the panel shows.
// DOM-free and transport-free, so `bun test` can exercise it directly.
// The shared pure values (the deadline, its one format) live in probe-core.ts.

import { formatDuration } from "./probe-core";

export type ProbeRoute = { method: string; path: string; };

// Only real HTTP verbs are offered; `parameters`, `summary` and `servers`
// are ignored. Paths keep their verbatim spelling (`/v1/rerank` and
// `/v1/rerank/` are two distinct routes on the server).
const HTTP_METHODS = ["get", "post", "put", "delete", "patch"] as const;

function asRecord(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null) return null;

  return value as Record<string, unknown>;
}

// `#/components/schemas/Name` → that schema object.
function resolveRef(doc: unknown, ref: string): Record<string, unknown> | null {
  const parts = ref.split("/").filter((part) => part !== "" && part !== "#");
  let current: unknown = doc;
  for (const part of parts) {
    current = asRecord(current)?.[part];
  }

  return asRecord(current);
}

// The operation object of one route in the document.
function operation(doc: unknown, route: ProbeRoute): Record<string, unknown> | null {
  const paths = asRecord(asRecord(doc)?.["paths"]);
  const item = asRecord(paths?.[route.path]);
  return asRecord(item?.[route.method.toLowerCase()]);
}

// The outcome of reading the served document: the parsed document, or the
// honest failure text the panel shows (the server's own body verbatim).
export type DocOutcome =
  | { kind: "ok"; doc: unknown; }
  | { kind: "error"; message: string; body: string; };

// The document body as a document, or as the panel's failure text.
export function readDocument(status: number, body: string): DocOutcome {
  if (status < 200 || status >= 300) {
    return {
      kind: "error",
      message: `openapi document unavailable: HTTP ${status}`,
      body,
    };
  }

  try {
    return { kind: "ok", doc: JSON.parse(body) };
  } catch (err) {
    return {
      kind: "error",
      message: "openapi document is not JSON",
      body: err instanceof Error ? err.message : String(err),
    };
  }
}

export function extractRoutes(doc: unknown): ProbeRoute[] {
  const paths = asRecord(asRecord(doc)?.["paths"]);
  if (paths === null) return [];

  const routes: ProbeRoute[] = [];
  for (const [path, item] of Object.entries(paths)) {
    const operations = asRecord(item);
    if (operations === null) continue;
    for (const method of HTTP_METHODS) {
      if (operations[method] === undefined) continue;
      routes.push({ method: method.toUpperCase(), path });
    }
  }

  return routes;
}

// The request body's candidate schemas, resolved through
// `components.schemas`: `requestBody.content[<type>].schema` (inline or
// `$ref`). `application/json` comes first, then any other documented content
// type (a multipart body counts too).
function bodySchemas(doc: unknown, route: ProbeRoute): Record<string, unknown>[] {
  const body = asRecord(operation(doc, route)?.["requestBody"]);
  const content = asRecord(body?.["content"]);
  if (content === null) return [];

  const entries = Object.entries(content);
  const ordered = [
    ...entries.filter(([type]) => type === "application/json"),
    ...entries.filter(([type]) => type !== "application/json"),
  ];

  const schemas: Record<string, unknown>[] = [];
  for (const [, entry] of ordered) {
    const schema = asRecord(asRecord(entry)?.["schema"]);
    if (schema === null) continue;

    const ref = schema["$ref"];
    const target = typeof ref === "string" ? resolveRef(doc, ref) : schema;
    if (target !== null) schemas.push(target);
  }

  return schemas;
}

// The request body's required property names, read from the document:
// `components.schemas[...].required`. A missing or ref-less schema yields an
// empty list, never a crash.
export function requiredFields(doc: unknown, route: ProbeRoute): string[] {
  for (const schema of bodySchemas(doc, route)) {
    const required = schema["required"];
    if (!Array.isArray(required)) continue;

    return required.filter((name): name is string => typeof name === "string");
  }

  return [];
}

// The documented request body prose. utoipa describes a multipart body as a
// `text/plain` string, so its field names live in this description instead of
// a schema — the panel shows it verbatim rather than claiming "no fields".
export function bodyDescription(doc: unknown, route: ProbeRoute): string {
  const body = asRecord(operation(doc, route)?.["requestBody"]);
  const description = body?.["description"];
  return typeof description === "string" ? description : "";
}

// A route that answers with an endless SSE stream cannot be probed with
// `fetch`. The served document marks that two ways: a `text/event-stream`
// response content type (/v1/events) and, for the token stream, prose only —
// utoipa records no content type for `POST /v1/chat/stream`, so its 2xx
// description names the SSE stream instead. A description that also offers
// JSON (the OpenAI surface streams only when asked) stays probeable.
export function probeability(doc: unknown, route: ProbeRoute): string {
  const responses = asRecord(operation(doc, route)?.["responses"]);
  const entries = Object.entries(responses ?? {});
  const contents = entries.map(([, entry]) => asRecord(asRecord(entry)?.["content"]));

  if (contents.some((content) => content !== null && "text/event-stream" in content)) {
    return "SSE stream — not probeable via fetch";
  }

  for (const [status, entry] of entries) {
    if (!status.startsWith("2")) continue;

    const description = asRecord(entry)?.["description"];
    if (typeof description !== "string") continue;

    if (/SSE/i.test(description) && !/json/i.test(description)) {
      return "SSE stream — not probeable via fetch";
    }
  }

  if (route.path.includes("websocket")) return "websocket upgrade — not probeable via fetch";
  return "";
}

// A request body that carries a `stream` flag can answer with SSE.
function hasStreamFlag(schema: Record<string, unknown>): boolean {
  const properties = asRecord(schema["properties"]);

  return properties !== null && "stream" in properties;
}

// A 2xx response whose description names SSE.
function namedSse([status, entry]: [string, unknown]): boolean {
  if (!status.startsWith("2")) return false;

  const description = asRecord(entry)?.["description"];

  return typeof description === "string" && /SSE/i.test(description);
}

// A route that answers JSON but can also answer SSE when the body asks for it
// stays probeable, but a streamed answer never ends: the probe reaches the
// deadline instead of a result. The document marks it twice - the request
// body carries a `stream` flag and the 2xx description names SSE.
function streamsOnRequest(doc: unknown, route: ProbeRoute): boolean {
  if (!bodySchemas(doc, route).some(hasStreamFlag)) return false;

  const responses = asRecord(operation(doc, route)?.["responses"]);

  return Object.entries(responses ?? {}).some(namedSse);
}

// The full sentence for the selected route: what `{"stream": true}` does.
// The deadline is the caller one (the operator can change it), so the hint
// never names a fixed number the panel does not use.
export function streamHint(doc: unknown, route: ProbeRoute, timeoutMs: number): string {
  if (!streamsOnRequest(doc, route)) return "";

  return "with `\"stream\": true` the answer is an SSE stream — it reaches the"
    + ` ${formatDuration(timeoutMs)} deadline instead of a result`;
}

// The short marker a route row carries when the answer can be a stream: such
// a row must not look like an ordinary probeable route in the list.
export function streamRowNote(doc: unknown, route: ProbeRoute): string {
  return streamsOnRequest(doc, route) ? "SSE with stream:true" : "";
}

// The documented field a `data:` URI belongs under, when the document names
// one (e.g. `image` for /v1/recognize, `data_uri` for /v1/ocr/ingest).
export function dataUriField(doc: unknown, route: ProbeRoute): string | null {
  for (const field of requiredFields(doc, route)) {
    const tokens = field.toLowerCase().split(/[_\-.]/);
    if (tokens.some((token) => token === "image" || token === "uri" || token === "url")) {
      return field;
    }
  }

  return null;
}

// The file picker's note: where the `data:` URI went and what the document
// says about the body. A multipart body is documented as prose, not as a
// schema, so the note quotes that prose instead of claiming the route has no
// image field.
export function dataUriNote(
  doc: unknown,
  route: ProbeRoute | undefined,
  uriLength: number,
): string {
  const inserted = `inserted a ${uriLength} char data: URI`;
  if (route === undefined) {
    return `${inserted} under "data_uri" (no route selected)`;
  }

  const field = dataUriField(doc, route);
  if (field !== null) return `${inserted} under "${field}"`;

  const described = bodyDescription(doc, route);
  if (described !== "") {
    return `${inserted} under "data_uri" - this route documents its body as prose`
      + ` ("${described}"); move it under the field that prose names`;
  }

  return `${inserted} under "data_uri" (this route documents no image field`
    + " - move it where the schema wants it)";
}
