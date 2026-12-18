import { afterAll, beforeAll, beforeEach, expect, jest, test } from "bun:test";
import { mountDownloads } from "./downloads";

// Same DOM/fetch/timer doubles as jobs.test.ts: mountDownloads renders into a
// fake document and polls GET /v1/downloads once (no active rows keep the
// poll loop alive), so no real timers or sockets run.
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

  get hidden(): boolean {
    return false;
  }

  set hidden(_value: boolean) {}

  setAttribute(_name: string, _value: string): void {}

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

const doc = {
  createElement(tag: string): FakeEl {
    return new FakeEl(tag);
  },
  createTextNode(text: string): FakeText {
    return new FakeText(text);
  },
};

const calls: string[] = [];
let list: unknown = { downloads: [] };
const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;

async function flush(): Promise<void> {
  jest.advanceTimersByTime(1);
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

beforeAll(() => {
  globalThis.document = doc as unknown as Document;
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input);
    calls.push(url);
    if (url === "/v1/downloads") return Response.json(list);
    throw new Error(`unexpected fetch: ${url}`);
  }) as typeof fetch;
  jest.useFakeTimers();
});

beforeEach(() => {
  calls.length = 0;
  list = { downloads: [] };
});

afterAll(() => {
  globalThis.fetch = originalFetch;
  globalThis.document = originalDocument;
  jest.useRealTimers();
});

// u64 DTO fields arrive as JSON numbers, never BigInts.
function doneState(extra: Record<string, unknown>): Record<string, unknown> {
  return {
    id: "dl_1",
    state: "done",
    bytes_done: 10,
    bytes_total: 10,
    source: "https://provider.invalid/f.bin",
    target_path: "models/llm/f.bin",
    error: null,
    resumable: true,
    ...extra,
  };
}

function els(node: FakeEl): FakeEl[] {
  return [
    node,
    ...node.children.filter((child): child is FakeEl => child instanceof FakeEl).flatMap(els),
  ];
}

test("kind select offers every DownloadKind including upscaler and ocr", () => {
  const host = new FakeEl("section");
  mountDownloads(host as unknown as HTMLElement);
  const select = els(host).find((node) => node.tag === "select");
  expect(select).toBeDefined();
  const options = (select as FakeEl).children.map(textOf);
  expect(options).toEqual(["llm", "sd", "stt", "tts", "upscaler", "ocr"]);
});

test("finished row enrichment names the dropped credential reason", async () => {
  list = { downloads: [doneState({ auth_dropped: "cross_host_redirect" })] };
  const host = new FakeEl("section");
  mountDownloads(host as unknown as HTMLElement);
  await flush();
  expect(calls).toEqual(["/v1/downloads"]);
  expect(textOf(host)).toContain("cross_host_redirect");
});

test("row without enrichment extras renders no bracket", async () => {
  list = { downloads: [doneState({})] };
  const host = new FakeEl("section");
  mountDownloads(host as unknown as HTMLElement);
  await flush();
  expect(textOf(host)).not.toContain("[");
});
