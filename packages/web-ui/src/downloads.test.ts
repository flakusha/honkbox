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

const docListener: Array<() => void> = [];
const doc = {
  createElement(tag: string): FakeEl {
    return new FakeEl(tag);
  },
  createTextNode(text: string): FakeText {
    return new FakeText(text);
  },
  addEventListener(_type: string, fn: () => void): void {
    docListener.push(fn);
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
  }) as unknown as typeof fetch;
  jest.useFakeTimers();
});

beforeEach(() => {
  // Tests end with poll loops still pending on the shared fake timers (the
  // retry contract keeps them alive); drop those timers so a leaked loop
  // cannot poll through the next test's fetch double.
  jest.clearAllTimers();
  calls.length = 0;
  docListener.length = 0;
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

function buttons(host: FakeEl): FakeEl[] {
  return els(host).filter((node) => node.tag === "button");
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

test("cancel failure carries the envelope reason and survives the next poll", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "DELETE") {
      return Response.json({ error: { message: "already terminal" } }, { status: 409 });
    }

    if (url === "/v1/downloads") return Response.json(list);
    throw new Error(`unexpected fetch: ${url}`);
  }) as unknown as typeof fetch;

  try {
    list = { downloads: [doneState({ state: "running", bytes_done: 5 })] };
    const host = new FakeEl("section");
    mountDownloads(host as unknown as HTMLElement);
    await flush();
    const cancel = buttons(host).find((node) => textOf(node) === "Cancel");
    expect(cancel).toBeDefined();

    (cancel as FakeEl).click();
    await flush();
    expect(textOf(host)).toContain("cancel dl_1 → 409 · already terminal");

    // One more successful poll must not wipe the message.
    jest.advanceTimersByTime(2000);
    await flush();
    expect(textOf(host)).toContain("already terminal");
  } finally {
    globalThis.fetch = original;
  }
});

test("poll keeps retrying while active rows remain", async () => {
  const original = globalThis.fetch;
  let down = true;
  globalThis.fetch = (async () => {
    if (down) throw new Error("server down");
    return Response.json(list);
  }) as unknown as typeof fetch;

  try {
    list = { downloads: [doneState({ state: "running", bytes_done: 5 })] };
    const host = new FakeEl("section");
    mountDownloads(host as unknown as HTMLElement);
    await flush();
    down = false;
    jest.advanceTimersByTime(2000);
    await flush();
    // The loop recovers and paints the snapshot once the server answers.
    expect(textOf(host)).not.toContain("server down");
    expect(textOf(host)).toContain("dl_1");
  } finally {
    globalThis.fetch = original;
  }
});

test("an error before the first successful poll keeps retrying", async () => {
  const original = globalThis.fetch;
  let attempts = 0;
  globalThis.fetch = (async () => {
    attempts += 1;
    throw new Error("server down");
  }) as unknown as typeof fetch;

  try {
    const host = new FakeEl("section");
    mountDownloads(host as unknown as HTMLElement);
    await flush();
    expect(textOf(host)).toContain("server down");
    const early = attempts;

    // No snapshot yet: the panel may have mounted on an unreachable server,
    // so the loop must keep trying until one poll succeeds.
    jest.advanceTimersByTime(5000);
    await flush();
    expect(attempts).toBeGreaterThan(early);
  } finally {
    globalThis.fetch = original;
  }
});

test("a hidden tab parks the poll loop until visibility returns", async () => {
  const original = globalThis.fetch;
  let attempts = 0;
  globalThis.fetch = (async () => {
    attempts += 1;
    return Response.json(list);
  }) as unknown as typeof fetch;

  try {
    const host = new FakeEl("section");
    mountDownloads(host as unknown as HTMLElement);
    await flush();
    expect(attempts).toBe(1);

    // Hidden: the loop parks after its in-flight pass and no 1 Hz spin runs.
    const docRecord = doc as unknown as Record<string, unknown>;
    docRecord["hidden"] = true;
    try {
      jest.advanceTimersByTime(10_000);
      await flush();
      expect(attempts).toBe(1);

      // Visible again: the visibilitychange nudge restarts exactly one poll.
      docRecord["hidden"] = false;
      for (const handler of docListener) handler();
      await flush();
      expect(attempts).toBe(2);
    } finally {
      delete docRecord["hidden"];
    }
  } finally {
    globalThis.fetch = original;
  }
});

test("poll stays idle once a successful empty snapshot ended the loop", async () => {
  const original = globalThis.fetch;
  let down = false;
  let attempts = 0;
  globalThis.fetch = (async () => {
    attempts += 1;
    if (down) throw new Error("server down");
    return Response.json(list);
  }) as unknown as typeof fetch;

  try {
    const host = new FakeEl("section");
    mountDownloads(host as unknown as HTMLElement);
    await flush();
    expect(attempts).toBe(1);
    expect(textOf(host)).toContain("no active downloads");

    // The empty snapshot ended the loop: no 1 Hz spin on a later dead
    // server with nothing in flight. A new download or a cancel nudges
    // the loop back to life.
    down = true;
    jest.advanceTimersByTime(10_000);
    await flush();
    expect(attempts).toBe(1);
  } finally {
    globalThis.fetch = original;
  }
});
