import { expect, test } from "bun:test";
import { streamChat } from "./chat";

// The chat SSE stream: token frames interleaved with frames that are not
// JSON objects (null, an array, a number). The malformed frames must be
// skipped, not thrown (RF-F9).
const SSE = [
  "data: {\"token\":\"a\"}",
  "",
  "data: null",
  "",
  "data: [1]",
  "",
  "data: 42",
  "",
  "data: {\"token\":\"b\"}",
  "",
  "data: [DONE]",
  "",
].join("\n");

function stubFetch(body: string): void {
  globalThis.fetch = (async () => new Response(body, { status: 200 })) as unknown as typeof fetch;
}

test("streamChat skips frames that are not JSON objects", async () => {
  const original = globalThis.fetch;
  stubFetch(SSE);

  try {
    const tokens: string[] = [];
    const out = await streamChat("m", [{ role: "user", content: "hi" }], (token) => {
      tokens.push(token);
    });

    expect(out).toBe("ab");
    expect(tokens).toEqual(["a", "b"]);
  } finally {
    globalThis.fetch = original;
  }
});

test("streamChat still reports the server error frame", async () => {
  const original = globalThis.fetch;
  stubFetch(["data: {\"error\":\"boom\"}", "", "data: [DONE]", ""].join("\n"));

  try {
    await expect(
      streamChat("m", [{ role: "user", content: "hi" }], () => {}),
    ).rejects.toThrow("boom");
  } finally {
    globalThis.fetch = original;
  }
});

test("streamChat reports the OpenAI error envelope, not a bare status", async () => {
  const original = globalThis.fetch;
  globalThis.fetch =
    (async () =>
      Response.json({ error: { message: "gpu_slot_busy", type: "server_error" } }, {
        status: 429,
      })) as unknown as typeof fetch;

  try {
    await expect(
      streamChat("m", [{ role: "user", content: "hi" }], () => {}),
    ).rejects.toThrow("gpu_slot_busy");
  } finally {
    globalThis.fetch = original;
  }
});
