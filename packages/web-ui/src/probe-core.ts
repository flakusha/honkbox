// The pure leaf behind the Probe panel: the shared values (the deadline and
// its one format), the failure texts and the response evidence.
// Deliberately DOM-free and dependency-free so `bun test` can exercise the
// parts directly. The document reading lives in probe-doc.ts and the
// transport (bounded fetches) in probe-http.ts; both depend on this module,
// so the dependency only points one way.

// The default deadline every probe request and the document fetch run
// under. A weak or busy local box may not deliver even a streamed answer
// quickly, so the default is generous and the operator can raise it further.
export const DEFAULT_PROBE_TIMEOUT_MS = 300_000;

// The operator deadline range, in seconds.
export const MIN_TIMEOUT_SECONDS = 5;
export const MAX_TIMEOUT_SECONDS = 3600;

// The operator range, applied to the requested seconds.
function clampSeconds(seconds: number): number {
  return Math.min(Math.max(seconds, MIN_TIMEOUT_SECONDS), MAX_TIMEOUT_SECONDS);
}

// The operator types SECONDS; the result is MILLISECONDS, like every other
// deadline in the panel. Values are clamped to 5 s ... 3600 s; junk or an
// empty input falls back to the default.
export function parseTimeoutMs(raw: string): number {
  const trimmed = raw.trim();
  if (trimmed === "") return DEFAULT_PROBE_TIMEOUT_MS;

  const seconds = Number(trimmed);
  if (!Number.isFinite(seconds)) return DEFAULT_PROBE_TIMEOUT_MS;

  return Math.round(clampSeconds(seconds) * 1000);
}

// One duration format for the whole panel: "300 s", "30 s", "0.04 s".
export function formatDuration(ms: number): string {
  const seconds = ms / 1000;
  const shown = Number.isInteger(seconds)
    ? `${seconds}`
    : `${Number(seconds.toFixed(seconds < 1 ? 3 : 2))}`;

  return `${shown} s`;
}

// Binary payloads are reported as a byte count, never decoded as text.
export function isBinaryContentType(contentType: string): boolean {
  const type = contentType.split(";")[0]?.trim().toLowerCase() ?? "";
  return type.startsWith("image/") || type.startsWith("audio/") || type.startsWith("video/")
    || type === "application/octet-stream" || type === "application/zip";
}

// The served document carries the websocket route, but `fetch` cannot
// perform the upgrade, so the panel names it as a transport it cannot drive
// (the route rows themselves always come from the fetched document).
export const NOT_VIA_FETCH_NOTE =
  "not probeable via fetch: the SSE stream (/v1/events) and the websocket "
  + "upgrade (/v1/chat/websocket) need the server's own clients.";

// The honest failure text for a timed-out probe. It states what the client
// did (stopped waiting) and what that does not prove (the server may still be
// working; a stream never ends) instead of guessing the cause.
export function timeoutMessage(
  method: string,
  path: string,
  timeoutMs: number = DEFAULT_PROBE_TIMEOUT_MS,
): string {
  return `${method} ${path} aborted after ${formatDuration(timeoutMs)}`
    + " — the client stopped waiting; the server may still be working,"
    + " and a stream never ends";
}

// The standing panel note: the deadline in force, the seconds the operator
// asked for when the clamp changed them, and the fact that the wait can be
// stopped. It never claims a fixed number.
export function deadlineNoteText(raw: string): string {
  const timeoutMs = parseTimeoutMs(raw);
  const trimmed = raw.trim();
  const requested = Number(trimmed);
  // The clamp is announced only when it changed the value; a value that was
  // merely rounded is not a clamp.
  const clamped = trimmed !== "" && Number.isFinite(requested)
    && clampSeconds(requested) !== requested;

  const asked = clamped ? ` (${requested} s requested — clamped)` : "";

  return `requests are aborted after ${formatDuration(timeoutMs)}${asked};`
    + " a slow route may still be running server-side — Cancel stops the wait";
}

// The honest text for a request the operator stopped: it says what was
// stopped and guesses no cause.
export function cancelledMessage(subject: string): string {
  return `${subject} cancelled by the operator`;
}

// The honest text for a document fetch that reached the deadline.
export function docTimeoutMessage(timeoutMs: number = DEFAULT_PROBE_TIMEOUT_MS): string {
  return `openapi document fetch aborted after ${formatDuration(timeoutMs)}`
    + " — the client stopped waiting; the server may still be sending it";
}

// Raised when a request outlived the deadline. It carries the deadline that
// was in force, so the panel can name it.
export class ProbeTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super(`aborted after ${formatDuration(timeoutMs)}`);
    this.name = "ProbeTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

// Raised when the operator stopped the request: the wait ended because it was
// cancelled, not because the deadline was reached.
export class ProbeCancelledError extends Error {
  constructor() {
    super("cancelled by the operator");
    this.name = "ProbeCancelledError";
  }
}

// One failure text for the panel: the deadline, the operator's stop, or the
// error as it came. It never guesses a cause.
export function failureText(
  err: unknown,
  subject: string,
  timeoutText: (ms: number) => string,
): string {
  if (err instanceof ProbeTimeoutError) return timeoutText(err.timeoutMs);
  if (err instanceof ProbeCancelledError) return cancelledMessage(subject);

  return `${subject} failed: ${err instanceof Error ? err.message : String(err)}`;
}

// JSON bodies are pretty-printed; anything else is shown raw.
export function prettyBody(body: string): string {
  try {
    const parsed: unknown = JSON.parse(body);
    return JSON.stringify(parsed, null, 2);
  } catch {
    return body;
  }
}

export function byteLength(text: string): number {
  return new TextEncoder().encode(text).length;
}

// The evidence block: what was sent, what came back. The server's own body
// is the only failure text — no client-side re-interpretation.
export function formatEvidence(input: {
  method: string;
  path: string;
  requestBody: string;
  status: number;
  contentType: string;
  body: string;
  bodyBytes: number;
}): string[] {
  const lines = [
    `${input.method} ${input.path}`,
    `request body bytes: ${byteLength(input.requestBody)}`,
    `status: ${input.status}`,
    `content-type: ${input.contentType === "" ? "(none)" : input.contentType}`,
  ];

  if (isBinaryContentType(input.contentType)) {
    lines.push(`binary response: ${input.bodyBytes} bytes`);
  } else if (input.status >= 400) {
    // Failures are shown exactly as the server sent them (salvo plain text or
    // an OpenAI-shaped envelope) — never reformatted.
    lines.push("response body:");
    lines.push(input.body);
  } else {
    lines.push("response body:");
    lines.push(prettyBody(input.body));
  }

  return lines;
}

// Insert text at a caret index (used to drop a data: URI into the body).
export function insertAt(text: string, index: number, insert: string): string {
  const at = Math.max(0, Math.min(index, text.length));
  return text.slice(0, at) + insert + text.slice(at);
}

// Drop a picked `data:` URI into the request body. With an empty body the
// panel writes a one-field object (a bare string would not parse); otherwise
// the URI lands at the caret as a JSON string.
export function insertDataUri(
  body: string,
  uri: string,
  field: string | null,
  caret: number,
): string {
  const trimmed = body.trim();
  if (trimmed === "" || trimmed === "{}") {
    return JSON.stringify({ [field ?? "data_uri"]: uri }, null, 2);
  }

  // A body the operator already filled is merged as JSON when it parses, so
  // the result stays valid; otherwise the URI lands at the caret.
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
      const merged = { ...(parsed as Record<string, unknown>), [field ?? "data_uri"]: uri };
      return JSON.stringify(merged, null, 2);
    }
  } catch {
    // not JSON - fall through to the caret insertion
  }

  return insertAt(body, caret, JSON.stringify(uri));
}

// A picked file → a `data:` URI (base64), the shape the image routes parse.
// `Blob.arrayBuffer` + `btoa` keeps this testable outside a browser.
export async function fileToDataUri(file: Blob & { type?: string; }): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  // Chunked conversion: per-byte string concat is quadratic and stalls the
  // main thread on multi-MB images.
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }

  const type = file.type === undefined || file.type === "" ? "application/octet-stream" : file.type;
  return `data:${type};base64,${btoa(binary)}`;
}
