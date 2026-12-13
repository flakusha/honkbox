import { afterAll, beforeAll, beforeEach, expect, jest, test } from "bun:test";
import type { MemoryInfo, ResidentModel, UnloadResult } from "./gen/api-types";
import { mountResidency } from "./residency";

// Minimal DOM/timer/fetch doubles: each poll tick is driven explicitly, with
// no real sockets and no 2s wall-clock waits.
class FakeEl {
  textContent = "";
  hidden = false;
  style: Record<string, string> = {};
  children: Array<FakeEl | FakeText | string> = [];
  parent: FakeEl | null = null;
  private handlers = new Map<string, Array<() => void>>();

  constructor(readonly tag: string) {}

  append(...nodes: Array<FakeEl | FakeText | string>): void {
    for (const node of nodes) {
      if (node instanceof FakeEl) node.parent = this;
      this.children.push(node);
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
}

const doc = {
  hidden: false,
  createElement(tag: string): FakeEl {
    return new FakeEl(tag);
  },
  createTextNode(text: string): FakeText {
    return new FakeText(text);
  },
  addEventListener(): void {},
};

function collect(node: FakeEl, tag: string): FakeEl[] {
  return [
    ...(node.tag === tag ? [node] : []),
    ...node.children.filter((child): child is FakeEl => child instanceof FakeEl)
      .flatMap((child) => collect(child, tag)),
  ];
}

function textOf(node: FakeEl | FakeText | string): string {
  if (typeof node === "string") return node;
  if (node instanceof FakeText) return node.data;
  return node.textContent + node.children.map((child) => textOf(child)).join("");
}

function resident(overrides: Partial<ResidentModel> = {}): ResidentModel {
  return {
    slug: "llm:a",
    alias: null,
    kind: "llm",
    loaded_at: 1_700_000_000 as unknown as bigint,
    expires_at: null,
    pinned: false,
    in_use: false,
    ttl_secs: null,
    requested_keep_alive: null,
    bytes: null,
    weights_bytes: null,
    projector_bytes: null,
    kv_bytes: null,
    scratch_bytes: null,
    ram_bytes: null,
    total_bytes: null,
    measured: false,
    demand_source: null,
    eviction_reason: null,
    ...overrides,
  };
}

function memory(entries: ResidentModel[]): MemoryInfo {
  return {
    resident: entries,
    capacity: { llm_max_loaded: 2, llm_ttl_secs: 300 as unknown as bigint },
    gpu: { slot_busy: false },
    bytes_reserved: null,
    prefix_layouts: [],
    budget: null,
    voice_holds: [],
  } as unknown as MemoryInfo;
}

let memoryHandler: () => Promise<Response> = () => Promise.resolve(Response.json(memory([])));
let unloadHandler: () => Promise<Response> = () =>
  Promise.resolve(
    Response.json({ unloaded: true, slug: "llm:a", reason: "explicit" } as UnloadResult),
  );

function fetchDouble(input: RequestInfo | URL): Promise<Response> {
  const url = String(input);
  if (url === "/v1/memory") return memoryHandler();
  if (url.endsWith("/unload")) return unloadHandler();
  return Promise.reject(new Error(`unexpected fetch ${url}`));
}

async function flush(ms = 0): Promise<void> {
  if (ms > 0) jest.advanceTimersByTime(ms);
  for (let i = 0; i < 30; i += 1) await Promise.resolve();
}

function mount(): FakeEl {
  const host = new FakeEl("div");
  mountResidency(host as unknown as HTMLElement);
  return host;
}

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;

beforeAll(() => {
  globalThis.document = doc as unknown as Document;
  globalThis.fetch = fetchDouble as typeof fetch;
  jest.useFakeTimers();
});

beforeEach(() => {
  jest.clearAllTimers();
  memoryHandler = () => Promise.resolve(Response.json(memory([])));
  unloadHandler = () =>
    Promise.resolve(
      Response.json({ unloaded: true, slug: "llm:a", reason: "explicit" } as UnloadResult),
    );
});

afterAll(() => {
  jest.useRealTimers();
  globalThis.fetch = originalFetch;
  globalThis.document = originalDocument;
});

test("a poll tick keeps the Unload button node and updates its text in place", async () => {
  memoryHandler = () => Promise.resolve(Response.json(memory([resident({ alias: "one" })])));
  const host = mount();
  await flush();
  const unload = collect(host, "button")[0];
  expect(unload).toBeDefined();

  memoryHandler = () => Promise.resolve(Response.json(memory([resident({ alias: "two" })])));
  await flush(2000);

  expect(collect(host, "button")[0]).toBe(unload);
  expect(textOf(host)).toContain("two");
  expect(textOf(host)).not.toContain("one");
});

test("an Unload 409 surfaces the envelope detail", async () => {
  memoryHandler = () => Promise.resolve(Response.json(memory([resident()])));
  unloadHandler = () =>
    Promise.resolve(
      Response.json({ error: { message: "pinned resident" } }, { status: 409 }),
    );
  const host = mount();
  await flush();

  collect(host, "button")[0]?.click();
  await flush();

  const errorLine = collect(host, "p").find((p) => p.style.color === "#cf222e");
  expect(errorLine?.textContent).toContain("pinned resident");
});

test("the empty-state line toggles with the resident list", async () => {
  const host = mount();
  await flush();
  const empty = collect(host, "p").find((p) => p.textContent === "nothing resident");
  expect(empty?.hidden).toBe(false);

  memoryHandler = () => Promise.resolve(Response.json(memory([resident()])));
  await flush(2000);
  expect(empty?.hidden).toBe(true);

  memoryHandler = () => Promise.resolve(Response.json(memory([])));
  await flush(2000);
  expect(empty?.hidden).toBe(false);
});
