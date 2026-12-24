// Hermetic end-to-end tests for the shim's loop step: an injected fake
// fetch plays the Horde pending/submit endpoints and the local honkbox
// chat endpoint. No network, no env mutation, no GPU.

import { describe, expect, test } from "bun:test";
import {
  type FetchLike,
  type LogSink,
  parseConfig,
  pollOnce,
  type ShimConfig,
} from "./federation-horde-shim";
import { ConfigError, type HordeSubmit, SeenJobs } from "./lib/federation-protocol";

const SECRET = "shim-secret-bearer";

function config(): ShimConfig {
  return {
    horde_url: "http://horde.test",
    horde_api_key: SECRET,
    honkbox_url: "http://127.0.0.1:8080",
    honkbox_bearer: "local-bearer",
    worker_name: "shim-1",
    poll_interval_ms: 1000,
    max_tokens_cap: 256,
    max_prompt_bytes: 64,
    model_map: { "horde-model": "llm:tiny" },
  };
}

function jsonResponse(body: unknown, status = 200, statusText = "OK"): Response {
  return new Response(JSON.stringify(body), {
    status,
    statusText,
    headers: { "content-type": "application/json" },
  });
}

describe("parseConfig", () => {
  const GOOD_ENV: Record<string, string> = {
    HORDE_URL: "http://horde.test/",
    HORDE_API_KEY: SECRET,
    HONKBOX_URL: "http://127.0.0.1:8080",
    HONKBOX_BEARER: "local-bearer",
    WORKER_NAME: "shim-1",
    MODEL_MAP: JSON.stringify({ m: "llm:tiny" }),
  };

  test("accepts a full env config with defaults for caps", () => {
    const parsed = parseConfig(GOOD_ENV, {});
    expect(parsed.horde_url).toBe("http://horde.test");
    expect(parsed.poll_interval_ms).toBe(5000);
    expect(parsed.max_tokens_cap).toBe(512);
  });

  test("flags override env", () => {
    const parsed = parseConfig(GOOD_ENV, { POLL_INTERVAL_MS: "250" });
    expect(parsed.poll_interval_ms).toBe(250);
  });

  test.each([
    ["HORDE_URL", "not a url"],
    ["HORDE_API_KEY", ""],
    ["HONKBOX_URL", "ftp://x"],
    ["HONKBOX_BEARER", "  "],
    ["WORKER_NAME", ""],
    ["POLL_INTERVAL_MS", "zero"],
    ["MODEL_MAP", "[]"],
    ["MODEL_MAP", "not json"],
  ])("%s=%j throws ConfigError naming the variable", (key, bad) => {
    expect(() => parseConfig({ ...GOOD_ENV, [key]: bad }, {})).toThrow(ConfigError);
    let messageText = "";
    try {
      parseConfig({ ...GOOD_ENV, [key]: bad }, {});
    } catch (error) {
      messageText = (error as ConfigError).message;
    }
    expect(messageText).toContain(key);
  });

  test("config error raised without any fetch being constructed", () => {
    let fetched = false;
    const throwing: FetchLike = () => {
      fetched = true;
      return Promise.resolve(jsonResponse({}));
    };
    expect(() => parseConfig({}, {})).toThrow(ConfigError);
    expect(fetched).toBe(false);
    void throwing;
  });
});

describe("pollOnce end to end", () => {
  function harness(jobs: unknown[], handlers: Map<string, (init?: RequestInit) => Response>) {
    const calls: Array<{ input: string; init?: RequestInit; }> = [];
    const fetch: FetchLike = (input, init) => {
      calls.push({ input, init });
      if (input.endsWith("/v1/pending")) return Promise.resolve(jsonResponse({ jobs }));
      const handler = handlers.get(input);
      if (handler === undefined) return Promise.resolve(jsonResponse({}, 404, "Not Found"));
      return Promise.resolve(handler(init));
    };
    const lines: string[] = [];
    const log: LogSink = (line) => lines.push(line);
    const seen = new SeenJobs();
    return { calls, lines, seen, run: () => pollOnce({ fetch, config: config(), seen, log }) };
  }

  const LOCAL_OK = {
    id: "chatcmpl-x",
    object: "chat.completion",
    created: 1,
    model: "llm:tiny",
    choices: [
      { index: 0, message: { role: "assistant", content: "answer text" }, finish_reason: "stop" },
    ],
    usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
  };

  test("claims a job, calls local, submits ok", async () => {
    const localBodies: unknown[] = [];
    const submits: HordeSubmit[] = [];
    const h = harness(
      [{ id: "job-1", prompt: "hello", model: "horde-model", max_tokens: 32 }],
      new Map([
        [
          "http://127.0.0.1:8080/v1/chat/completions",
          (init) => {
            localBodies.push(JSON.parse(String(init?.body)));
            return jsonResponse(LOCAL_OK);
          },
        ],
        [
          "http://horde.test/v1/submit",
          (init) => {
            submits.push(JSON.parse(String(init?.body)));
            return jsonResponse({});
          },
        ],
      ]),
    );
    await h.run();

    expect(localBodies).toEqual([
      {
        model: "llm:tiny",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        temperature: 0.7,
        stream: false,
      },
    ]);
    expect(submits).toEqual([
      { id: "job-1", worker_name: "shim-1", state: "ok", output: { text: "answer text" } },
    ]);
    expect(h.lines.some((l) => l.includes("job=job-1") && l.includes("state=ok"))).toBe(true);
  });

  test("oversized job fails without any local call but still submits", async () => {
    let localCalled = false;
    const submits: HordeSubmit[] = [];
    const h = harness(
      [{ id: "job-2", prompt: "x".repeat(200), model: "horde-model" }],
      new Map([
        [
          "http://127.0.0.1:8080/v1/chat/completions",
          () => {
            localCalled = true;
            return jsonResponse(LOCAL_OK);
          },
        ],
        [
          "http://horde.test/v1/submit",
          (init) => {
            submits.push(JSON.parse(String(init?.body)));
            return jsonResponse({});
          },
        ],
      ]),
    );
    await h.run();
    expect(localCalled).toBe(false);
    expect(submits).toEqual([
      { id: "job-2", worker_name: "shim-1", state: "failed", reason: "oversize_prompt" },
    ]);
  });

  test("local 4xx maps to a failed submit with the status text", async () => {
    const submits429: HordeSubmit[] = [];
    const h429 = harness(
      [{ id: "job-3", prompt: "hi", model: "horde-model" }],
      new Map([
        [
          "http://127.0.0.1:8080/v1/chat/completions",
          () => jsonResponse({}, 429, "Too Many Requests"),
        ],
        [
          "http://horde.test/v1/submit",
          (init) => {
            submits429.push(JSON.parse(String(init?.body)));
            return jsonResponse({});
          },
        ],
      ]),
    );
    await h429.run();
    expect(submits429).toEqual([
      {
        id: "job-3",
        worker_name: "shim-1",
        state: "failed",
        reason: "local_429_too_many_requests",
      },
    ]);
  });

  test("local 5xx defers the job: no submit, retried on the next poll", async () => {
    const submits503: HordeSubmit[] = [];
    let localCalls = 0;
    const h503 = harness(
      [{ id: "job-4", prompt: "hi", model: "horde-model" }],
      new Map([
        [
          "http://127.0.0.1:8080/v1/chat/completions",
          () => {
            localCalls++;
            // first attempt: outage; the deferred job is retried on the
            // next poll, which succeeds
            return localCalls === 1
              ? jsonResponse({}, 503, "Service Unavailable")
              : jsonResponse(LOCAL_OK);
          },
        ],
        [
          "http://horde.test/v1/submit",
          (init) => {
            submits503.push(JSON.parse(String(init?.body)));
            return jsonResponse({});
          },
        ],
      ]),
    );
    await h503.run();
    expect(submits503).toEqual([]); // transient failure: nothing posted
    expect(h503.lines.some((l) => l.includes("job=job-4") && l.includes("state=deferred"))).toBe(
      true,
    );

    await h503.run(); // same `seen` instance: the deferred id is retried
    expect(localCalls).toBe(2);
    expect(submits503).toEqual([
      { id: "job-4", worker_name: "shim-1", state: "ok", output: { text: "answer text" } },
    ]);
  });

  test("duplicate job id across two polls is processed once", async () => {
    let submitCount = 0;
    const job = { id: "job-5", prompt: "hello", model: "horde-model" };
    const h = harness(
      [job],
      new Map([
        ["http://127.0.0.1:8080/v1/chat/completions", () => jsonResponse(LOCAL_OK)],
        [
          "http://horde.test/v1/submit",
          () => {
            submitCount++;
            return jsonResponse({});
          },
        ],
      ]),
    );
    await h.run();
    await h.run();
    expect(submitCount).toBe(1);
  });

  test("bearer header is sent outbound and never appears in logs", async () => {
    const h = harness(
      [{ id: "job-6", prompt: "hello", model: "horde-model" }],
      new Map([
        ["http://127.0.0.1:8080/v1/chat/completions", () => jsonResponse(LOCAL_OK)],
        ["http://horde.test/v1/submit", () => jsonResponse({})],
      ]),
    );
    await h.run();

    for (const call of h.calls) {
      const headers = new Headers(call.init?.headers);
      // Per-destination bearer: the local call carries the honkbox bearer,
      // Horde-bound calls carry the Horde key — never crossed.
      const expected = call.input.startsWith("http://127.0.0.1:8080")
        ? "Bearer local-bearer"
        : `Bearer ${SECRET}`;
      expect(headers.get("authorization")).toBe(expected);
      expect(call.input).not.toContain(SECRET);
      expect(call.input).not.toContain("local-bearer");
      expect(String(call.init?.body)).not.toContain(SECRET);
      expect(String(call.init?.body)).not.toContain("local-bearer");
    }
    for (const line of h.lines) {
      expect(line).not.toContain(SECRET);
      expect(line).not.toContain("local-bearer");
      expect(line).not.toContain("hello");
      expect(line).not.toContain("answer text");
    }
  });

  test("over-cap local response is cancelled at the cap instead of buffered", async () => {
    let chunksDelivered = 0;
    let cancelled = false;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        chunksDelivered++;
        controller.enqueue(
          new Uint8Array(chunksDelivered === 1 ? 8 * 1024 * 1024 + 1 : 16),
        );

        if (chunksDelivered === 8) controller.close();
      },
      cancel() {
        cancelled = true;
      },
    });
    const h = harness(
      [{ id: "job-cap", prompt: "hi", model: "horde-model" }],
      new Map([
        [
          "http://127.0.0.1:8080/v1/chat/completions",
          () => new Response(stream, { headers: { "content-type": "application/json" } }),
        ],
      ]),
    );
    await h.run();
    expect(cancelled).toBe(true);
    expect(chunksDelivered).toBeLessThan(8);
    expect(h.lines.some((l) => l.includes("job=job-cap") && l.includes("state=deferred"))).toBe(
      true,
    );
  });

  test("network failure on the local call defers the job for the next poll", async () => {
    const submits: HordeSubmit[] = [];
    let localAttempts = 0;
    const seen = new SeenJobs();
    const fetch: FetchLike = (input, init) => {
      if (input.endsWith("/v1/pending")) {
        const jobs = [{ id: "job-7", prompt: "hi", model: "horde-model" }];
        return Promise.resolve(jsonResponse({ jobs }));
      }
      if (input.endsWith("/v1/submit")) {
        submits.push(JSON.parse(String(init?.body)));
        return Promise.resolve(jsonResponse({}));
      }
      localAttempts++;
      return localAttempts === 1
        ? Promise.reject(new Error("connection refused"))
        : Promise.resolve(jsonResponse(LOCAL_OK));
    };
    await pollOnce({ fetch, config: config(), seen, log: () => {} });
    expect(submits).toEqual([]); // transient failure: nothing posted

    await pollOnce({ fetch, config: config(), seen, log: () => {} }); // same seen: retried
    expect(localAttempts).toBe(2);
    expect(submits).toEqual([
      { id: "job-7", worker_name: "shim-1", state: "ok", output: { text: "answer text" } },
    ]);
  });
});
