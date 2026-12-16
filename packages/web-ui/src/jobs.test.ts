import { afterAll, beforeAll, beforeEach, describe, expect, jest, test } from "bun:test";
import type { JobInfo } from "./gen/api-types";
import { jobLine, mountJobs } from "./jobs";

// Minimal DOM/timer/fetch doubles: every poll and click is driven explicitly,
// with no real sockets and no 2s wall-clock waits.
class FakeEl {
  textContent = "";
  style: Record<string, string> = {};
  children: Array<FakeEl | FakeText> = [];
  parent: FakeEl | null = null;
  private html = "";
  private handlers = new Map<string, Array<() => void>>();

  constructor(readonly tag: string) {}

  get innerHTML(): string {
    return this.html;
  }

  set innerHTML(value: string) {
    this.html = value;
    if (value === "") this.children = [];
  }

  append(...nodes: Array<FakeEl | FakeText | string>): void {
    for (const node of nodes) {
      if (typeof node === "string") this.textContent += node;
      else {
        if (node instanceof FakeEl) node.parent = this;
        this.children.push(node);
      }
    }
  }

  addEventListener(type: string, fn: () => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  }

  click(): void {
    for (const fn of this.handlers.get("click") ?? []) fn();
  }

  remove(): void {
    if (this.parent === null) return;
    const index = this.parent.children.indexOf(this);
    if (index >= 0) this.parent.children.splice(index, 1);
    this.parent = null;
  }
}

class FakeText {
  constructor(public data: string) {}
  get textContent(): string {
    return this.data;
  }
}

function textOf(node: FakeEl | FakeText): string {
  return node instanceof FakeText
    ? node.data
    : node.textContent + node.children.map(textOf).join("");
}

function buttons(node: FakeEl): FakeEl[] {
  return [
    ...(node.tag === "button" ? [node] : []),
    ...node.children.filter((child): child is FakeEl => child instanceof FakeEl).flatMap(buttons),
  ];
}

const doc = {
  hidden: false,
  handlers: new Map<string, Array<() => void>>(),
  createElement(tag: string): FakeEl {
    return new FakeEl(tag);
  },
  createTextNode(text: string): FakeText {
    return new FakeText(text);
  },
  addEventListener(type: string, fn: () => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  },
  emit(type: string): void {
    for (const fn of this.handlers.get(type) ?? []) fn();
  },
};

const calls: Array<{ url: string; method: string; }> = [];
let jobs: unknown = { object: "list", data: [] };
let cancelStatus = 200;
let cancelMessage: string | null = null;
const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;

function job(id: string): Record<string, unknown> {
  return {
    id,
    kind: "images",
    model: null,
    // u64 DTO fields arrive as JSON numbers, never BigInts.
    started_at_ms: 1_700_000_000_000,
    interruptible: true,
    artifacts: null,
  };
}

function pollCount(): number {
  return calls.filter((call) => call.url === "/v1/jobs").length;
}

async function flush(ms = 0): Promise<void> {
  jest.advanceTimersByTime(ms);
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

beforeAll(() => {
  globalThis.document = doc as unknown as Document;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, method: init?.method ?? "GET" });
    if (url === "/v1/jobs") return Response.json(jobs);
    if (url.endsWith("/cancel")) {
      return cancelStatus === 200
        ? Response.json({ cancelled: true })
        : Response.json({ error: { message: cancelMessage } }, { status: cancelStatus });
    }
    throw new Error(`unexpected fetch: ${url}`);
  }) as typeof fetch;
  jest.useFakeTimers();
});

beforeEach(() => {
  calls.length = 0;
  jobs = { object: "list", data: [] };
  cancelStatus = 200;
  cancelMessage = null;
  doc.hidden = false;
  doc.handlers.clear();
  jest.clearAllTimers();
});

afterAll(() => {
  jest.useRealTimers();
  globalThis.document = originalDocument;
  globalThis.fetch = originalFetch;
});

test("polls /v1/jobs every 2s and renders one row per job", async () => {
  const host = new FakeEl("div");
  jobs = { object: "list", data: [job("job_a"), job("job_b")] };
  mountJobs(host as unknown as HTMLElement);
  await flush();

  expect(pollCount()).toBe(1);
  const box = host.children[2];
  const rowCount = box instanceof FakeEl
    ? box.children.filter((child) => child instanceof FakeEl && child.tag === "div").length
    : 0;
  expect(rowCount).toBe(2);
  expect(textOf(box!)).toContain("job_a");
  expect(textOf(box!)).toContain("job_b");
  expect(buttons(host).length).toBe(2);

  await flush(1999);
  expect(pollCount()).toBe(1);
  await flush(1);
  expect(pollCount()).toBe(2);
  doc.hidden = true;
  doc.emit("visibilitychange");
});

test("pauses polling while hidden and resumes on visibilitychange", async () => {
  const host = new FakeEl("div");
  mountJobs(host as unknown as HTMLElement);
  await flush();
  expect(pollCount()).toBe(1);

  doc.hidden = true;
  doc.emit("visibilitychange");
  await flush(10_000);
  expect(pollCount()).toBe(1);

  doc.hidden = false;
  doc.emit("visibilitychange");
  await flush();
  expect(pollCount()).toBe(2);
  await flush(2000);
  expect(pollCount()).toBe(3);
  doc.hidden = true;
  doc.emit("visibilitychange");
});

test("Cancel posts to the per-job cancel route", async () => {
  const host = new FakeEl("div");
  jobs = { object: "list", data: [job("job_1")] };
  mountJobs(host as unknown as HTMLElement);
  await flush();

  buttons(host)[0]?.click();
  await flush();

  expect(calls).toContainEqual({ url: "/v1/jobs/job_1/cancel", method: "POST" });
  expect(textOf(host)).toContain("cancel requested");
  doc.hidden = true;
  doc.emit("visibilitychange");
});

test("Cancel shows the server's error message", async () => {
  const host = new FakeEl("div");
  jobs = { object: "list", data: [job("job_1")] };
  cancelStatus = 404;
  cancelMessage = "no such job";
  mountJobs(host as unknown as HTMLElement);
  await flush();

  buttons(host)[0]?.click();
  await flush();

  expect(textOf(host)).toContain("cancel job_1: POST /v1/jobs/job_1/cancel → 404 · no such job");
  doc.hidden = true;
  doc.emit("visibilitychange");
});

test("Cancel clears a previous cancel error after success", async () => {
  const host = new FakeEl("div");
  jobs = { object: "list", data: [job("job_1")] };
  cancelStatus = 404;
  cancelMessage = "no such job";
  mountJobs(host as unknown as HTMLElement);
  await flush();

  buttons(host)[0]?.click();
  await flush();
  expect(textOf(host)).toContain("no such job");

  cancelStatus = 200;
  buttons(host)[0]?.click();
  await flush();

  expect(textOf(host)).not.toContain("no such job");
  expect(textOf(host)).toContain("cancel requested");
  doc.hidden = true;
  doc.emit("visibilitychange");
});

// DOM-free pin of the `jobLine` formatter contract. Timestamps are fixed
// Unix ms, so the ISO output is UTC-stable regardless of the host timezone.
describe("jobLine", () => {
  function fixture(overrides: Partial<Record<string, unknown>> = {}): JobInfo {
    return {
      id: "job_01HXYZ",
      kind: "images",
      model: "qwen4-32b",
      started_at_ms: 1_700_000_000_000,
      interruptible: true,
      artifacts: [{ url: "a.png" }, { url: "b.png" }],
      ...overrides,
    } as unknown as JobInfo;
  }

  test("renders the full line shape", () => {
    expect(jobLine(fixture())).toBe(
      "job_01HXYZ · images · model qwen4-32b · 2023-11-14T22:13:20.000Z · interruptible · 2 artifacts",
    );
  });

  test("renders bigint started_at_ms like the JSON-number form", () => {
    const line = jobLine(fixture({ started_at_ms: 1_700_000_000_000n }));
    expect(line).toContain("2023-11-14T22:13:20.000Z");
  });

  test("omits the model segment when model is null", () => {
    expect(jobLine(fixture({ model: null }))).toBe(
      "job_01HXYZ · images · 2023-11-14T22:13:20.000Z · interruptible · 2 artifacts",
    );
  });

  test("omits the artifact count when artifacts is null", () => {
    expect(jobLine(fixture({ artifacts: null }))).toBe(
      "job_01HXYZ · images · model qwen4-32b · 2023-11-14T22:13:20.000Z · interruptible",
    );
  });

  test("marks non-interruptible jobs", () => {
    expect(jobLine(fixture({ interruptible: false, model: null, artifacts: null }))).toBe(
      "job_01HXYZ · images · 2023-11-14T22:13:20.000Z · not interruptible",
    );
  });

  test("missing started_at_ms throws, not the 1970 epoch (current behavior: num() yields undefined, new Date(undefined) is Invalid Date, toISOString raises)", () => {
    const bad = fixture({ started_at_ms: undefined });
    expect(() => jobLine(bad)).toThrow(RangeError);
  });
});
