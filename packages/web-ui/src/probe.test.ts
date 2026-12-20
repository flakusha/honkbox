import { expect, test } from "bun:test";
import openapi from "./gen/openapi.json";
import {
  byteLength,
  cancelledMessage,
  deadlineNoteText,
  DEFAULT_PROBE_TIMEOUT_MS,
  docTimeoutMessage,
  failureText,
  fileToDataUri,
  formatDuration,
  formatEvidence,
  insertDataUri,
  isBinaryContentType,
  parseTimeoutMs,
  prettyBody,
  ProbeCancelledError,
  ProbeTimeoutError,
  timeoutMessage,
} from "./probe-core";
import {
  bodyDescription,
  dataUriField,
  dataUriNote,
  extractRoutes,
  probeability,
  readDocument,
  requiredFields,
  streamHint,
  streamRowNote,
} from "./probe-doc";
import { fetchDocument, PROBE_BODY_CAP_BYTES, probeRequest } from "./probe-http";

// A trimmed OpenAPI 3.1 document with the shapes the panel reads:
// `paths.<path>.<method>` → `requestBody.content["application/json"].schema`
// → `components.schemas.<Name>.required`.
const doc = {
  openapi: "3.1.0",
  paths: {
    "/v1/capabilities": {
      get: { summary: "capability contract", responses: { 200: { description: "ok" } } },
    },
    "/v1/openapi.json": {
      get: { responses: { 200: { description: "OpenAPI document" } } },
    },
    "/v1/rerank": {
      post: {
        parameters: [{ name: "x", in: "query", required: false }],
        requestBody: {
          content: {
            "application/json": { schema: { $ref: "#/components/schemas/RerankBody" } },
          },
        },
      },
    },
    "/v1/rerank/": {
      post: {
        requestBody: {
          content: {
            "application/json": { schema: { $ref: "#/components/schemas/RerankBody" } },
          },
        },
      },
    },
    "/v1/recognize": {
      post: {
        requestBody: {
          content: {
            "application/json": { schema: { $ref: "#/components/schemas/RecognizeRequest" } },
          },
        },
      },
    },
    "/v1/ocr/ingest": {
      post: {
        requestBody: {
          content: {
            "application/json": { schema: { $ref: "#/components/schemas/OcrIngestRequest" } },
          },
        },
      },
    },
    "/v1/images/edits": {
      post: {
        requestBody: {
          description: "multipart/form-data: image (PNG, required), prompt (required)",
          content: { "text/plain": { schema: { type: "string" } } },
        },
      },
    },
    "/v1/jobs/{id}": {
      delete: { responses: { 200: { description: "ok" } } },
    },
    "/v1/events": {
      get: {
        responses: { 200: { content: { "text/event-stream": {} } } },
      },
    },
    "/v1/chat/stream": {
      post: {
        requestBody: {
          content: {
            "application/json": { schema: { $ref: "#/components/schemas/ChatRequest" } },
          },
        },
        responses: { 200: { description: "SSE token stream" } },
      },
    },
    "/v1/chat/completions": {
      post: {
        requestBody: {
          content: {
            "application/json": { schema: { $ref: "#/components/schemas/OpenAiChatRequest" } },
          },
        },
        responses: { 200: { description: "Chat completion (JSON or SSE)" } },
      },
    },
    "/v1/chat/websocket": {
      get: { responses: { default: { description: "Response" } } },
    },
  },
  components: {
    schemas: {
      RerankBody: { type: "object", required: ["query", "texts"] },
      RecognizeRequest: { type: "object", required: ["kind", "image"] },
      OcrIngestRequest: { type: "object", required: ["data_uri", "mode"] },
      ImageEditBody: { type: "object", required: ["image", "prompt"] },
      ChatRequest: { type: "object", required: ["model", "messages"] },
      OpenAiChatRequest: {
        type: "object",
        properties: {
          stream: {
            type: ["boolean", "null"],
            description: "Stream SSE chunks instead of one JSON body.",
          },
        },
      },
    },
  },
};

test("extractRoutes lists one row per method+path and keeps paths verbatim", () => {
  const routes = extractRoutes(doc);
  const rows = routes.map((route) => `${route.method} ${route.path}`);
  expect(rows).toContain("GET /v1/capabilities");
  expect(rows).toContain("POST /v1/rerank");
  expect(rows).toContain("POST /v1/rerank/");
  expect(rows).toContain("DELETE /v1/jobs/{id}");
  // The trailing-slash variant is a distinct route on the server.
  expect(rows.filter((row) => row.includes("/v1/rerank"))).toHaveLength(2);
  // The served document lists the document route itself and the panel shows it.
  expect(rows).toContain("GET /v1/openapi.json");
});

test("extractRoutes ignores non-verb keys and survives junk documents", () => {
  const routes = extractRoutes({
    paths: {
      "/x": { get: {}, parameters: [], summary: "s", servers: [] },
      "/y": { trace: {} },
    },
  });
  expect(routes).toEqual([{ method: "GET", path: "/x" }]);
  expect(extractRoutes(null)).toEqual([]);
  expect(extractRoutes({ paths: "nope" })).toEqual([]);
});

test("requiredFields reads the request schema's required names", () => {
  expect(requiredFields(doc, { method: "POST", path: "/v1/recognize" })).toEqual(["kind", "image"]);
  expect(requiredFields(doc, { method: "POST", path: "/v1/ocr/ingest" })).toEqual([
    "data_uri",
    "mode",
  ]);
  expect(requiredFields(doc, { method: "POST", path: "/v1/rerank" })).toEqual(["query", "texts"]);
});

test("requiredFields reads a multipart body schema too", () => {
  // The served document types a multipart body as text/plain, but a document
  // that does name a multipart schema must be read the same way.
  const multipart = {
    paths: {
      "/v1/images/edits": {
        post: {
          requestBody: {
            content: {
              "multipart/form-data": { schema: { $ref: "#/components/schemas/ImageEditBody" } },
            },
          },
        },
      },
    },
    components: { schemas: { ImageEditBody: { type: "object", required: ["image", "prompt"] } } },
  };
  expect(requiredFields(multipart, { method: "POST", path: "/v1/images/edits" })).toEqual([
    "image",
    "prompt",
  ]);
});

test("bodyDescription returns the documented request body prose", () => {
  expect(bodyDescription(doc, { method: "POST", path: "/v1/images/edits" })).toContain(
    "multipart/form-data",
  );
  expect(bodyDescription(doc, { method: "POST", path: "/v1/recognize" })).toBe("");
});

test("requiredFields yields an empty list when the document has no body schema", () => {
  expect(requiredFields(doc, { method: "GET", path: "/v1/capabilities" })).toEqual([]);
  expect(requiredFields(doc, { method: "GET", path: "/v1/missing" })).toEqual([]);
  expect(requiredFields(null, { method: "GET", path: "/v1/capabilities" })).toEqual([]);
});

test("probeability marks SSE and websocket routes as not fetch-probeable", () => {
  expect(probeability(doc, { method: "GET", path: "/v1/events" })).toContain(
    "not probeable via fetch",
  );
  expect(probeability(doc, { method: "GET", path: "/v1/chat/websocket" })).toContain(
    "not probeable via fetch",
  );
  expect(probeability(doc, { method: "GET", path: "/v1/capabilities" })).toBe("");
});

test("probeability marks a documented SSE token stream as not fetch-probeable", () => {
  expect(probeability(doc, { method: "POST", path: "/v1/chat/stream" })).toContain(
    "not probeable via fetch",
  );
  // A route that also answers JSON stays probeable.
  expect(probeability(doc, { method: "POST", path: "/v1/chat/completions" })).toBe("");
});

test("prettyBody pretty-prints JSON and keeps other bodies raw", () => {
  expect(prettyBody("{\"a\":1}")).toBe("{\n  \"a\": 1\n}");
  expect(prettyBody("code: 400\n\nname: Bad Request")).toBe("code: 400\n\nname: Bad Request");
});

test("isBinaryContentType recognizes binary payloads", () => {
  expect(isBinaryContentType("image/png")).toBe(true);
  expect(isBinaryContentType("audio/wav; charset=binary")).toBe(true);
  expect(isBinaryContentType("application/zip")).toBe(true);
  expect(isBinaryContentType("application/json")).toBe(false);
});

test("byteLength counts the bytes actually sent", () => {
  expect(byteLength("{}")).toBe(2);
  expect(byteLength("ä")).toBe(2);
});

test("formatEvidence reports the request line, body bytes, status and content type", () => {
  const lines = formatEvidence({
    method: "POST",
    path: "/v1/recognize",
    requestBody: "{\"kind\":\"barcode\"}",
    status: 200,
    contentType: "application/json",
    body: "{\"ok\":true}",
    bodyBytes: 11,
  });
  expect(lines[0]).toBe("POST /v1/recognize");
  expect(lines[1]).toBe("request body bytes: 18");
  expect(lines[2]).toBe("status: 200");
  expect(lines[3]).toBe("content-type: application/json");
  expect(lines.join("\n")).toContain("{\n  \"ok\": true\n}");
});

test("formatEvidence keeps a failure body verbatim", () => {
  const salvo = "code: 400\n\nname: Bad Request\n\nbrief: image is required";
  const lines = formatEvidence({
    method: "POST",
    path: "/v1/recognize",
    requestBody: "{}",
    status: 400,
    contentType: "text/plain",
    body: salvo,
    bodyBytes: 50,
  });
  expect(lines[2]).toBe("status: 400");
  expect(lines.join("\n")).toContain(salvo);
});

test("formatEvidence shows an OpenAI-shaped failure body verbatim", () => {
  const envelope = "{\"error\":{\"message\":\"engine missing\"}}";
  const lines = formatEvidence({
    method: "POST",
    path: "/v1/recognize",
    requestBody: "{}",
    status: 400,
    contentType: "application/json",
    body: envelope,
    bodyBytes: envelope.length,
  });
  expect(lines.join("\n")).toContain(envelope);
  // A multi-line failure body must survive verbatim, not be re-indented.
  const multi = "{\n    \"error\": {\n        \"message\": \"engine missing\"\n    }\n}";
  const multiLines = formatEvidence({
    method: "POST",
    path: "/v1/recognize",
    requestBody: "{}",
    status: 400,
    contentType: "application/json",
    body: multi,
    bodyBytes: multi.length,
  });
  expect(multiLines.join("\n")).toContain(multi);
  // The pretty-printed shape (2-space indent) must not appear instead.
  expect(multiLines.join("\n")).not.toContain("{\n  \"error\"");
});

test("dataUriField picks the documented image field of the selected route", () => {
  expect(dataUriField(doc, { method: "POST", path: "/v1/recognize" })).toBe("image");
  expect(dataUriField(doc, { method: "POST", path: "/v1/ocr/ingest" })).toBe("data_uri");
  expect(dataUriField(doc, { method: "POST", path: "/v1/rerank" })).toBeNull();
});

test("insertDataUri writes a one-field object for an empty body", () => {
  expect(insertDataUri("{}", "data:image/png;base64,AQID", "image", 0)).toBe(
    `{\n  "image": "data:image/png;base64,AQID"\n}`,
  );
  expect(insertDataUri("", "data:image/png;base64,AQID", null, 0)).toBe(
    `{\n  "data_uri": "data:image/png;base64,AQID"\n}`,
  );
});

test("insertDataUri merges the URI into a filled JSON body", () => {
  expect(insertDataUri(`{"kind":"barcode"}`, "data:x", "image", 1)).toBe(
    `{\n  "kind": "barcode",\n  "image": "data:x"\n}`,
  );
});

test("insertDataUri falls back to the caret for a body that is not JSON", () => {
  expect(insertDataUri("not json", "data:x", "image", 0)).toBe(`"data:x"not json`);
});

test("formatEvidence shows only content type and byte count for binary bodies", () => {
  const lines = formatEvidence({
    method: "GET",
    path: "/v1/artifact",
    requestBody: "",
    status: 200,
    contentType: "image/png",
    body: "",
    bodyBytes: 4096,
  });
  expect(lines.join("\n")).toContain("binary response: 4096 bytes");
  expect(lines.join("\n")).not.toContain("response body:");
});

test("fileToDataUri converts a picked file into a data URI", async () => {
  const uri = await fileToDataUri(new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" }));
  expect(uri).toBe("data:image/png;base64,AQID");
  const plain = await fileToDataUri(new Blob([new Uint8Array([1])]));
  expect(plain).toBe("data:application/octet-stream;base64,AQ==");
});

test("probeRequest gives up on a hanging response instead of waiting forever", async () => {
  const hanging = new Promise<Response>(() => {
    // never settles - the shape of an endless SSE body
  });
  const original = globalThis.fetch;
  globalThis.fetch = (() => hanging) as unknown as typeof fetch;
  try {
    const error = await probeRequest("/v1/chat/stream", { method: "POST" }, 20).catch(
      (err: unknown) => err,
    );
    expect(error).toBeInstanceOf(ProbeTimeoutError);
    expect((error as ProbeTimeoutError).timeoutMs).toBe(20);
  } finally {
    globalThis.fetch = original;
  }
});

test("probeRequest gives up when the headers arrive but the body never ends", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(
      new ReadableStream<Uint8Array>({
        pull: () =>
          new Promise<never>(() => {
            // never settles - the shape of an endless stream body
          }),
      }),
      { status: 200, headers: { "content-type": "text/event-stream" } },
    )) as unknown as typeof fetch;
  try {
    const error = await probeRequest("/v1/events", { method: "GET" }, 20).catch(
      (err: unknown) => err,
    );
    expect(error).toBeInstanceOf(ProbeTimeoutError);
    // The error carries the caller deadline, so the panel can name it.
    expect((error as ProbeTimeoutError).timeoutMs).toBe(20);
  } finally {
    globalThis.fetch = original;
  }
});

test("fetchDocument gives up when the document never arrives", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (() =>
    new Promise<Response>(() => {
      // never settles - a hung document fetch
    })) as unknown as typeof fetch;
  try {
    const error = await fetchDocument("/v1/openapi.json", 20).catch((err: unknown) => err);
    expect(error).toBeInstanceOf(ProbeTimeoutError);
    expect((error as ProbeTimeoutError).timeoutMs).toBe(20);
  } finally {
    globalThis.fetch = original;
  }
});

test("probeRequest returns the response evidence of a normal answer", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response("{\"ok\":true}", {
      status: 200,
      headers: { "content-type": "application/json" },
    })) as unknown as typeof fetch;
  try {
    const res = await probeRequest("/v1/capabilities", { method: "GET" }, 1000);
    expect(res.status).toBe(200);
    expect(res.contentType).toBe("application/json");
    expect(res.bodyBytes).toBe(11);
    expect(res.body).toBe("{\"ok\":true}");
  } finally {
    globalThis.fetch = original;
  }
});

test("probeRequest stops when the operator cancels the request", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (() =>
    new Promise<Response>(() => {
      // never settles - the panel waits until the operator stops it
    })) as unknown as typeof fetch;
  const controller = new AbortController();
  try {
    const pending = probeRequest(
      "/v1/capabilities",
      { method: "GET" },
      10_000,
      controller.signal,
    );
    controller.abort();
    const error = await pending.catch((err: unknown) => err);
    expect(error).toBeInstanceOf(ProbeCancelledError);
  } finally {
    globalThis.fetch = original;
  }
});

// A fetch double backed by a ReadableStream body, the shape the bounded
// reader consumes. `onCancel` records the stream cancellation.
function streamedResponse(
  chunks: Uint8Array[],
  contentType: string,
  onCancel?: () => void,
): Response {
  let next = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      const chunk = chunks[next];
      next += 1;
      if (chunk === undefined) {
        controller.close();
      } else {
        controller.enqueue(chunk);
      }
    },
    cancel() {
      onCancel?.();
    },
  });
  return new Response(stream, { status: 200, headers: { "content-type": contentType } });
}

function utf8(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function filled(count: number, byte = 0x61): Uint8Array {
  const chunk = new Uint8Array(count);
  chunk.fill(byte);
  return chunk;
}

test("probeRequest reads a small streamed body byte-identically", async () => {
  const original = globalThis.fetch;
  globalThis.fetch =
    (async () =>
      streamedResponse([utf8("he"), utf8("llo")], "application/json")) as unknown as typeof fetch;
  try {
    const res = await probeRequest("/v1/capabilities", { method: "GET" }, 1000);
    expect(res.status).toBe(200);
    expect(res.bodyBytes).toBe(5);
    expect(res.body).toBe("hello");
  } finally {
    globalThis.fetch = original;
  }
});

test("probeRequest accepts a body of exactly the cap bytes", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    streamedResponse(
      [filled(PROBE_BODY_CAP_BYTES)],
      "application/octet-stream",
    )) as unknown as typeof fetch;
  try {
    const res = await probeRequest("/v1/capabilities", { method: "GET" }, 1000);
    expect(res.bodyBytes).toBe(PROBE_BODY_CAP_BYTES);
  } finally {
    globalThis.fetch = original;
  }
});

test("probeRequest fails a body one byte over the cap with the cap message", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    streamedResponse(
      [filled(PROBE_BODY_CAP_BYTES), filled(1, 0x62)],
      "application/octet-stream",
    )) as unknown as typeof fetch;
  try {
    const error = await probeRequest("/v1/capabilities", { method: "GET" }, 1000).catch(
      (err: unknown) => err,
    );
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain("8 MiB probe body cap");
  } finally {
    globalThis.fetch = original;
  }
});

test("probeRequest cancels the stream when a multi-chunk body crosses the cap mid-stream", async () => {
  // The second chunk is produced only one tick later: the default queuing
  // strategy counts bytes, so an eager pull would drain and close the stream
  // before the over-cap cancel could reach it.
  let cancelled = false;
  let next = 0;
  const chunks = [filled(PROBE_BODY_CAP_BYTES - 3), filled(10, 0x62)];
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (next === 1) await new Promise((resolve) => setTimeout(resolve, 0));
      const chunk = chunks[next];
      next += 1;
      if (chunk === undefined) controller.close();
      else controller.enqueue(chunk);
    },
    cancel() {
      cancelled = true;
    },
  });
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(stream, {
      status: 200,
      headers: { "content-type": "application/octet-stream" },
    })) as unknown as typeof fetch;
  try {
    const error = await probeRequest("/v1/capabilities", { method: "GET" }, 1000).catch(
      (err: unknown) => err,
    );
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain("8 MiB probe body cap");
    // The over-cap stream was torn down, not left running underneath.
    expect(cancelled).toBe(true);
  } finally {
    globalThis.fetch = original;
  }
});

test("fetchDocument fails an over-cap document body with the cap message", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (async () =>
    streamedResponse(
      [filled(PROBE_BODY_CAP_BYTES), filled(1, 0x62)],
      "application/json",
    )) as unknown as typeof fetch;
  try {
    const error = await fetchDocument("/v1/openapi.json", 1000).catch((err: unknown) => err);
    expect(error).toBeInstanceOf(Error);
    expect((error as Error).message).toContain("8 MiB probe body cap");
  } finally {
    globalThis.fetch = original;
  }
});

// The transport double's own contract: a browser fetch rejects with an
// AbortError when the signal aborts.
function abortingFetch(_input: string | URL | Request, init?: RequestInit): Promise<Response> {
  return new Promise<Response>((_, reject) => {
    const signal = init?.signal ?? null;
    if (signal === null) return;

    signal.addEventListener(
      "abort",
      () => {
        reject(new DOMException("The operation was aborted.", "AbortError"));
      },
      { once: true },
    );
  });
}

test("probeRequest names the cancellation, not the abort error, when the fetch rejects on abort", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = abortingFetch as unknown as typeof fetch;
  const controller = new AbortController();
  try {
    const pending = probeRequest(
      "/v1/capabilities",
      { method: "GET" },
      10_000,
      controller.signal,
    );
    controller.abort();
    const error = await pending.catch((err: unknown) => err);
    expect(error).toBeInstanceOf(ProbeCancelledError);
  } finally {
    globalThis.fetch = original;
  }
});

test("the transport double rejects with an AbortError when the signal aborts", async () => {
  const controller = new AbortController();
  let settled: unknown = undefined;
  let didSettle = false;
  abortingFetch("/v1/capabilities", { signal: controller.signal }).then(
    () => {
      didSettle = true;
    },
    (err: unknown) => {
      didSettle = true;
      settled = err;
    },
  );

  controller.abort();
  await Promise.resolve();
  await Promise.resolve();

  // The double rejects on the signal; it never hangs on an aborted one.
  expect(didSettle).toBe(true);
  expect(settled).toBeInstanceOf(DOMException);
  expect((settled as DOMException).name).toBe("AbortError");
});

test("timeoutMessage names the route, the deadline and what it does not prove", () => {
  expect(timeoutMessage("POST", "/v1/chat/stream", 300_000)).toBe(
    "POST /v1/chat/stream aborted after 300 s — the client stopped waiting;"
      + " the server may still be working, and a stream never ends",
  );
  expect(timeoutMessage("GET", "/v1/events", 5_000)).toContain("aborted after 5 s");
  // The default is generous: a weak or busy box may need minutes.
  expect(DEFAULT_PROBE_TIMEOUT_MS).toBe(300_000);
});

test("formatDuration is the one duration format of the panel", () => {
  expect(formatDuration(30_000)).toBe("30 s");
  expect(formatDuration(5_000)).toBe("5 s");
  // A sub-second deadline keeps its fraction instead of rounding to "0 s".
  expect(formatDuration(40)).toBe("0.04 s");
  expect(formatDuration(1_500)).toBe("1.5 s");
});

test("docTimeoutMessage says the document fetch stopped waiting", () => {
  expect(docTimeoutMessage(300_000)).toContain("openapi document fetch aborted after 300 s");
  expect(docTimeoutMessage(300_000)).toContain("stopped waiting");
  // The text names the caller deadline, not a fixed number.
  expect(docTimeoutMessage(7_000)).toContain("aborted after 7 s");
});

test("streamHint warns about the streamed answer of a JSON-or-SSE route", () => {
  const hint = streamHint(doc, { method: "POST", path: "/v1/chat/completions" }, 300_000);
  expect(hint).toContain("SSE stream");
  expect(hint).toContain("300 s deadline");
  // The hint names the caller deadline, not a fixed number.
  expect(streamHint(doc, { method: "POST", path: "/v1/chat/completions" }, 45_000)).toContain(
    "45 s deadline",
  );
  // A route without a `stream` flag is not warned about.
  expect(streamHint(doc, { method: "POST", path: "/v1/chat" }, 300_000)).toBe("");
  expect(streamHint(doc, { method: "POST", path: "/v1/recognize" }, 300_000)).toBe("");
});

test("streamRowNote marks a streamable route in the route list", () => {
  expect(streamRowNote(doc, { method: "POST", path: "/v1/chat/completions" })).toBe(
    "SSE with stream:true",
  );
  // A route that cannot answer with a stream carries no marker.
  expect(streamRowNote(doc, { method: "POST", path: "/v1/chat" })).toBe("");
  expect(streamRowNote(doc, { method: "POST", path: "/v1/recognize" })).toBe("");
});

test("dataUriNote names the documented field of the selected route", () => {
  expect(dataUriNote(doc, { method: "POST", path: "/v1/recognize" }, 42)).toBe(
    `inserted a 42 char data: URI under "image"`,
  );
});

test("dataUriNote quotes the documented prose when the body is not a schema", () => {
  const note = dataUriNote(doc, { method: "POST", path: "/v1/images/edits" }, 42);
  expect(note).toContain("multipart/form-data");
  expect(note).not.toContain("no image field");
});

test("dataUriNote says so when the route documents no body at all", () => {
  const note = dataUriNote(doc, { method: "GET", path: "/v1/capabilities" }, 42);
  expect(note).toContain("no image field");
});

test("parseTimeoutMs reads the operator seconds and returns milliseconds", () => {
  expect(parseTimeoutMs("120")).toBe(120_000);
  expect(parseTimeoutMs(" 60 ")).toBe(60_000);
  // A fractional value is a value, not junk.
  expect(parseTimeoutMs("12.5")).toBe(12_500);
});

test("parseTimeoutMs clamps the operator value into the allowed range", () => {
  // Too small: raised to the 5 s floor.
  expect(parseTimeoutMs("1")).toBe(5_000);
  expect(parseTimeoutMs("0")).toBe(5_000);
  expect(parseTimeoutMs("-30")).toBe(5_000);
  // Too large: lowered to the 3600 s ceiling.
  expect(parseTimeoutMs("99999")).toBe(3_600_000);
  expect(parseTimeoutMs("3601")).toBe(3_600_000);
});

test("parseTimeoutMs falls back to the default for junk or empty input", () => {
  expect(parseTimeoutMs("")).toBe(DEFAULT_PROBE_TIMEOUT_MS);
  expect(parseTimeoutMs("   ")).toBe(DEFAULT_PROBE_TIMEOUT_MS);
  expect(parseTimeoutMs("abc")).toBe(DEFAULT_PROBE_TIMEOUT_MS);
  expect(parseTimeoutMs("12abc")).toBe(DEFAULT_PROBE_TIMEOUT_MS);
  expect(parseTimeoutMs("NaN")).toBe(DEFAULT_PROBE_TIMEOUT_MS);
});

test("deadlineNoteText names the deadline in force, never a fixed number", () => {
  expect(deadlineNoteText("300")).toBe(
    "requests are aborted after 300 s; a slow route may still be running server-side"
      + " — Cancel stops the wait",
  );
  expect(deadlineNoteText("45")).toContain("aborted after 45 s");
  expect(deadlineNoteText("45")).not.toContain("300 s");
});

test("deadlineNoteText states the clamp when the operator asked for more", () => {
  expect(deadlineNoteText("99999")).toBe(
    "requests are aborted after 3600 s (99999 s requested — clamped);"
      + " a slow route may still be running server-side — Cancel stops the wait",
  );
  // Inside the range there is nothing to disclose.
  expect(deadlineNoteText("3600")).not.toContain("clamped");
  expect(deadlineNoteText("5")).not.toContain("clamped");
});

test("deadlineNoteText announces a clamp only when the clamp changed the value", () => {
  // A fractional value is only rounded to whole milliseconds, not clamped.
  expect(deadlineNoteText("12.3456")).not.toContain("clamped");
  expect(deadlineNoteText("12.3456")).toContain("aborted after 12.35 s");
  // The range edges are not clamped either - the clamp did not change them.
  expect(deadlineNoteText("5")).not.toContain("clamped");
  expect(deadlineNoteText("3600")).not.toContain("clamped");
  // Out of range: the clamp changed the value, and the note says so.
  expect(deadlineNoteText("1")).toContain("(1 s requested — clamped)");
  expect(deadlineNoteText("99999")).toContain("(99999 s requested — clamped)");
});

test("failureText tells a deadline, a cancel and a plain error apart", () => {
  const subject = "GET /v1/capabilities";
  const deadline = (ms: number): string => timeoutMessage("GET", "/v1/capabilities", ms);

  expect(failureText(new ProbeTimeoutError(45_000), subject, deadline)).toContain(
    "aborted after 45 s",
  );
  expect(failureText(new ProbeCancelledError(), subject, deadline)).toBe(
    "GET /v1/capabilities cancelled by the operator",
  );
  expect(failureText(new Error("boom"), subject, deadline)).toBe(
    "GET /v1/capabilities failed: boom",
  );
});

test("cancelledMessage names what was stopped and guesses no cause", () => {
  expect(cancelledMessage("GET /v1/capabilities")).toBe(
    "GET /v1/capabilities cancelled by the operator",
  );
});

test("readDocument parses a served document and reports a failure body verbatim", () => {
  const ok = readDocument(200, JSON.stringify({ openapi: "3.1.0" }));
  expect(ok.kind).toBe("ok");
  const missing = readDocument(401, "code: 401\n\nname: Unauthorized");
  expect(missing.kind).toBe("error");
  expect(missing.kind === "error" ? missing.message : "").toContain("HTTP 401");
  expect(missing.kind === "error" ? missing.body : "").toContain("Unauthorized");
  const broken = readDocument(200, "not json");
  expect(broken.kind === "error" ? broken.message : "").toContain("not JSON");
});

test("probe assumptions match the generated OpenAPI document", () => {
  const served = openapi as unknown as Parameters<typeof extractRoutes>[0];
  const routes = extractRoutes(served).map((route) => `${route.method} ${route.path}`);
  for (
    const route of [
      "GET /v1/capabilities",
      "GET /v1/openapi.json",
      "GET /v1/chat/websocket",
    ]
  ) {
    expect(routes).toContain(route);
  }

  expect(probeability(served, { method: "GET", path: "/v1/events" })).toContain(
    "not probeable via fetch",
  );
  expect(probeability(served, { method: "GET", path: "/v1/chat/websocket" })).toContain(
    "not probeable via fetch",
  );
  expect(streamRowNote(served, { method: "POST", path: "/v1/chat/completions" })).toBe(
    "SSE with stream:true",
  );
});

test("fileToDataUri survives chunk boundaries on a >64 KiB blob", async () => {
  // 0x8000-byte chunks: this length leaves a misaligned final chunk, where
  // a chunked binary build would corrupt output.
  const bytes = new Uint8Array(0x8000 * 2 + 7);
  for (let i = 0; i < bytes.length; i++) bytes[i] = i % 251;
  const uri = await fileToDataUri(new Blob([bytes]));
  const [, base64] = uri.split(",");
  expect(uri.startsWith("data:application/octet-stream;base64,")).toBe(true);
  // Round-trip: decode the base64 back and compare byte-for-byte.
  const round = Uint8Array.from(atob(base64 ?? ""), (c) => c.charCodeAt(0));
  expect(round.length).toBe(bytes.length);
  expect(Array.from(round)).toEqual(Array.from(bytes));
});
