// Hermetic unit tests for the pure Horde<->honkbox mapping layer. No
// network, no env, no filesystem: everything runs on plain values.

import { describe, expect, test } from "bun:test";
import {
  ConfigError,
  type HordeJob,
  mapCompletionToSubmit,
  mapJobToChatBody,
  mapLocalFailure,
  type ProtocolCaps,
  REASON_OVERSIZE_MAX_TOKENS,
  REASON_OVERSIZE_PROMPT,
  REASON_UNKNOWN_MODEL,
  SeenJobs,
} from "./federation-protocol";

const CAPS: ProtocolCaps = {
  worker_name: "shim-1",
  model_map: { "horde-model": "llm:tiny" },
  max_tokens_cap: 256,
  max_prompt_bytes: 64,
};

const JOB: HordeJob = {
  id: "job-1",
  prompt: "hello",
  model: "horde-model",
  max_tokens: 32,
  temperature: 0.2,
};

describe("mapJobToChatBody", () => {
  test("maps to the exact local chat body", () => {
    const result = mapJobToChatBody(JOB, CAPS);
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(result.body).toEqual({
        model: "llm:tiny",
        messages: [{ role: "user", content: "hello" }],
        max_tokens: 32,
        temperature: 0.2,
        stream: false,
      });
    }
  });

  test("never forwards unknown job fields", () => {
    const sneaky: HordeJob = { ...JOB, tools: [{ evil: true }], grammar: "drop", stop: ["x"] };
    const result = mapJobToChatBody(sneaky, CAPS);
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(Object.keys(result.body).sort()).toEqual([
        "max_tokens",
        "messages",
        "model",
        "stream",
        "temperature",
      ]);
      expect(JSON.stringify(result.body)).not.toContain("evil");
    }
  });

  test("refuses max_tokens above the cap without a local body", () => {
    const result = mapJobToChatBody({ ...JOB, max_tokens: 257 }, CAPS);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.submit.state).toBe("failed");
      expect(result.submit.reason).toBe(REASON_OVERSIZE_MAX_TOKENS);
    }
  });

  test("refuses prompts above the byte cap without a local body", () => {
    const result = mapJobToChatBody({ ...JOB, prompt: "x".repeat(65) }, CAPS);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.submit.reason).toBe(REASON_OVERSIZE_PROMPT);
  });

  test("refuses unknown and missing models", () => {
    const unknown = mapJobToChatBody({ ...JOB, model: "other" }, CAPS);
    expect(unknown.ok).toBe(false);
    if (!unknown.ok) expect(unknown.submit.reason).toBe(REASON_UNKNOWN_MODEL);
    const missing = mapJobToChatBody({ ...JOB, model: undefined }, CAPS);
    if (!missing.ok) expect(missing.submit.reason).toBe(REASON_UNKNOWN_MODEL);
    const proto = mapJobToChatBody({ ...JOB, model: "constructor" }, CAPS);
    expect(proto.ok).toBe(false);
    if (!proto.ok) expect(proto.submit.reason).toBe(REASON_UNKNOWN_MODEL);
  });

  test("refuses non-string prompts", () => {
    const result = mapJobToChatBody({ ...JOB, prompt: 42 }, CAPS);
    expect(result.ok).toBe(false);
  });

  test("submits carry the worker name", () => {
    const result = mapJobToChatBody({ ...JOB, max_tokens: 9999 }, CAPS);
    if (!result.ok) expect(result.submit.worker_name).toBe("shim-1");
  });
});

describe("mapCompletionToSubmit", () => {
  test("extracts choices[0].message.content into output.text", () => {
    const submit = mapCompletionToSubmit("job-1", "shim-1", {
      id: "chatcmpl-x",
      object: "chat.completion",
      choices: [
        { index: 0, message: { role: "assistant", content: "answer text" }, finish_reason: "stop" },
      ],
      usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
    });
    expect(submit).toEqual({
      id: "job-1",
      worker_name: "shim-1",
      state: "ok",
      output: { text: "answer text" },
    });
  });

  test("maps empty/shapeless completions to a failed submit", () => {
    expect(mapCompletionToSubmit("j", "w", { choices: [] }).state).toBe("failed");
    expect(mapCompletionToSubmit("j", "w", null).state).toBe("failed");
    expect(mapCompletionToSubmit("j", "w", {}).state).toBe("failed");
  });
});

describe("mapLocalFailure", () => {
  test("4xx becomes a failed submit with the upstream status text", () => {
    const submit = mapLocalFailure("job-1", "shim-1", 429, "Too Many Requests");
    expect(submit).toEqual({
      id: "job-1",
      worker_name: "shim-1",
      state: "failed",
      reason: "local_429_too_many_requests",
    });
  });

  test("5xx and network errors leave the job unsubmitted (null)", () => {
    expect(mapLocalFailure("j", "w", 500, "Internal Server Error")).toBeNull();
    expect(mapLocalFailure("j", "w", 503, "Service Unavailable")).toBeNull();
    expect(mapLocalFailure("j", "w", null, "")).toBeNull();
  });
});

describe("SeenJobs", () => {
  test("dedupes across two polls", () => {
    const seen = new SeenJobs(10);
    expect(seen.add("a")).toBe(true);
    expect(seen.add("b")).toBe(true);
    expect(seen.add("a")).toBe(false);
    expect(seen.add("b")).toBe(false);
    expect(seen.size).toBe(2);
  });

  test("FIFO bound evicts the oldest id", () => {
    const seen = new SeenJobs(2);
    seen.add("a");
    seen.add("b");
    seen.add("c");
    expect(seen.size).toBe(2);
    expect(seen.add("a")).toBe(true); // evicted: processed again by design
    expect(seen.add("c")).toBe(false); // still held
  });

  test("remove forgets a deferred id so it can be re-added", () => {
    const seen = new SeenJobs(10);
    seen.add("a");
    seen.add("b");
    expect(seen.size).toBe(2);

    seen.remove("a");
    expect(seen.size).toBe(1);
    expect(seen.add("a")).toBe(true); // re-added: processed again
    expect(seen.add("b")).toBe(false); // other ids still held
    expect(seen.add("c")).toBe(true);
    // FIFO order intact: with max=2, the oldest (b) is evicted, not a/c
    const bounded = new SeenJobs(2);
    bounded.add("b");
    bounded.add("a");
    bounded.remove("a");
    bounded.add("c");
    expect(bounded.size).toBe(2);
    expect(bounded.add("b")).toBe(false); // b still held (FIFO preserved)
    expect(bounded.add("a")).toBe(true); // a was removed before eviction
  });

  test("remove of an unknown id is a no-op", () => {
    const seen = new SeenJobs(10);
    seen.remove("ghost");
    expect(seen.size).toBe(0);
  });

  test("rejects non-positive bounds as a ConfigError", () => {
    expect(() => new SeenJobs(0)).toThrow(ConfigError);
  });
});
