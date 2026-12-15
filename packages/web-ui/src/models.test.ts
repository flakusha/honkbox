import { afterAll, beforeAll, beforeEach, expect, test } from "bun:test";
import type { DownloadsPanel } from "./downloads";
import type {
  CatalogEntry,
  CatalogList,
  ModelCatalog,
  ModelCatalogEntry,
  Pill,
} from "./gen/api-types";
import { mountModels } from "./models";

// Minimal DOM/fetch doubles: the panel is mounted and its buttons clicked,
// with no real sockets and no wall-clock waits.
class FakeEl {
  textContent = "";
  title = "";
  disabled = false;
  style: Record<string, string> = {};
  children: Array<FakeEl | string> = [];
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

  append(...nodes: Array<FakeEl | string>): void {
    this.children.push(...nodes);
  }

  addEventListener(type: string, fn: () => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  }

  click(): void {
    for (const fn of this.handlers.get("click") ?? []) fn();
  }
}

const doc = {
  createElement(tag: string): FakeEl {
    return new FakeEl(tag);
  },
};

function textOf(node: FakeEl | string): string {
  return typeof node === "string"
    ? node
    : node.textContent + node.children.map((child) => textOf(child)).join("");
}

function collect(node: FakeEl, tag: string): FakeEl[] {
  return [
    ...(node.tag === tag ? [node] : []),
    ...node.children.filter((child): child is FakeEl => child instanceof FakeEl)
      .flatMap((child) => collect(child, tag)),
  ];
}

function buttonByText(node: FakeEl, text: string): FakeEl {
  const found = collect(node, "button").find((button) => button.textContent === text);
  if (found === undefined) throw new Error(`no button ${text}`);
  return found;
}

type Deferred = { promise: Promise<Response>; resolve: (value: Response) => void; };

function deferred(): Deferred {
  const { promise, resolve } = Promise.withResolvers<Response>();
  return { promise, resolve };
}

function localEntry(id: string): ModelCatalogEntry {
  return {
    id,
    slug: `llm:${id}`,
    kind: "llm",
    path: `/models/${id}.gguf`,
    bytes: 1024 as unknown as bigint,
    category: "llm",
    metadata: null,
    context_length: null,
    capabilities: { chat: true, tool_calling: false, vision: false, embeddings: false },
  } as unknown as ModelCatalogEntry;
}

function catalogEntry(overrides: Partial<CatalogEntry> = {}): CatalogEntry {
  return {
    id: "curated-1",
    repo: "org/repo",
    file: "model.gguf",
    kind: "llm",
    quant: "Q4_K_M",
    license: "mit",
    verified_date: "2026-12",
    notes: "note",
    gated: false,
    local: null,
    ...overrides,
  };
}

const emptyModels = (): ModelCatalog => ({ object: "list", data: [] });
const emptyCatalog = (): CatalogList => ({ object: "list", data: [] });

let modelsHandler: () => Promise<Response> = () => Promise.resolve(Response.json(emptyModels()));
let catalogHandler: () => Promise<Response> = () => Promise.resolve(Response.json(emptyCatalog()));
let refreshHandler: () => Promise<Response> = () => Promise.resolve(Response.json(emptyModels()));
const downloadsPosts: unknown[] = [];
let nudgeCalls = 0;
let downloadHandler: (body: unknown) => Promise<Response> = (body) => {
  downloadsPosts.push(body);
  return Promise.resolve(Response.json({ id: "dl_1", state: "queued" }));
};

function fetchDouble(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = String(input);
  if (url === "/v1/models") return modelsHandler();
  if (url === "/v1/models/refresh") return refreshHandler();
  if (url === "/v1/catalog") return catalogHandler();
  if (url === "/v1/downloads") return downloadHandler(JSON.parse(String(init?.body ?? "null")));
  return Promise.reject(new Error(`unexpected fetch ${url}`));
}

async function flush(): Promise<void> {
  for (let i = 0; i < 30; i += 1) await Promise.resolve();
}

const downloads = {
  nudge: (): void => {
    nudgeCalls += 1;
  },
} as unknown as DownloadsPanel;

function mount(): FakeEl {
  const host = new FakeEl("div");
  mountModels(host as unknown as HTMLElement, downloads);
  return host;
}

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;

beforeAll(() => {
  globalThis.document = doc as unknown as Document;
  globalThis.fetch = fetchDouble as typeof fetch;
});

beforeEach(() => {
  modelsHandler = () => Promise.resolve(Response.json(emptyModels()));
  catalogHandler = () => Promise.resolve(Response.json(emptyCatalog()));
  refreshHandler = () => Promise.resolve(Response.json(emptyModels()));
  downloadsPosts.length = 0;
  nudgeCalls = 0;
  downloadHandler = (body) => {
    downloadsPosts.push(body);
    return Promise.resolve(Response.json({ id: "dl_1", state: "queued" }));
  };
});

afterAll(() => {
  globalThis.fetch = originalFetch;
  globalThis.document = originalDocument;
});

test("an upscaler entry is downloadable and POSTs its kind", async () => {
  catalogHandler = () =>
    Promise.resolve(
      Response.json({
        object: "list",
        data: [catalogEntry({ kind: "upscaler", repo: "org/up", file: "up.pth" })],
      }),
    );
  const host = mount();
  await flush();
  const pull = buttonByText(host, "Pull");
  expect(pull.disabled).toBe(false);

  pull.click();
  await flush();
  expect(downloadsPosts).toEqual([{ repo: "org/up", file: "up.pth", kind: "upscaler" }]);
  expect(nudgeCalls).toBe(1);
});

test("a non-downloadable kind keeps Pull disabled and sends nothing", async () => {
  catalogHandler = () =>
    Promise.resolve(Response.json({ object: "list", data: [catalogEntry({ kind: "lora" })] }));
  const host = mount();
  await flush();
  const pull = buttonByText(host, "Pull");
  expect(pull.disabled).toBe(true);

  pull.click();
  await flush();
  expect(downloadsPosts).toEqual([]);
});

test("an unknown fit pill renders its raw server value", async () => {
  catalogHandler = () =>
    Promise.resolve(
      Response.json({
        object: "list",
        data: [catalogEntry({
          local: {
            slug: "llm:x",
            bytes: 1024 as unknown as bigint,
            est_vram_bytes: null,
            pill: "weird" as unknown as Pill,
          },
        })],
      }),
    );
  const host = mount();
  await flush();
  expect(collect(host, "span").map((span) => span.textContent)).toContain("weird");
});

test("an out-of-order overlapping refresh renders only the latest results", async () => {
  const modelDefs: Deferred[] = [];
  const catalogDefs: Deferred[] = [];
  modelsHandler = () => {
    const pending = deferred();
    modelDefs.push(pending);
    return pending.promise;
  };
  catalogHandler = () => {
    const pending = deferred();
    catalogDefs.push(pending);
    return pending.promise;
  };
  const host = mount();
  await flush();

  buttonByText(host, "Rescan").click();
  await flush();
  expect(modelDefs.length).toBe(2);

  // The newer refresh finishes first, then the older one lands late.
  modelDefs[1]?.resolve(Response.json({ object: "list", data: [localEntry("new-model")] }));
  catalogDefs[1]?.resolve(Response.json(emptyCatalog()));
  await flush();
  modelDefs[0]?.resolve(Response.json({ object: "list", data: [localEntry("old-model")] }));
  catalogDefs[0]?.resolve(Response.json(emptyCatalog()));
  await flush();

  const text = textOf(host);
  expect(text).toContain("new-model");
  expect(text).not.toContain("old-model");
});
