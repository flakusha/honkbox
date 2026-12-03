import { afterAll, beforeAll, beforeEach, expect, jest, test } from "bun:test";
import { mountProbe } from "./probe";
import { formatEvidence } from "./probe-core";

// Minimal DOM/timer/storage/fetch doubles: the panel is mounted, the
// operator's deadline knob is read and the Cancel button is clicked - with
// no real sockets and no wall-clock waits.
class FakeEl {
  textContent = "";
  value = "";
  rows = 0;
  type = "";
  min = "";
  max = "";
  step = "";
  disabled = false;
  selectionStart: number | null = null;
  files: File[] | undefined = undefined;
  style: Record<string, string> = {};
  children: FakeEl[] = [];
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

  append(...nodes: FakeEl[]): void {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes: FakeEl[]): void {
    this.children = [...nodes];
  }

  addEventListener(type: string, fn: () => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  }

  click(): void {
    for (const fn of this.handlers.get("click") ?? []) fn();
  }

  emit(type: string): void {
    for (const fn of this.handlers.get(type) ?? []) fn();
  }
}

// The panel's own elements are found by tag and text, so a test does not
// depend on the order of the elements.
function collect(node: FakeEl, tag: string): FakeEl[] {
  return [
    ...(node.tag === tag ? [node] : []),
    ...node.children.flatMap((child) => collect(child, tag)),
  ];
}

function paragraphWith(node: FakeEl, needle: string): FakeEl {
  const found = collect(node, "p").find((paragraph) => paragraph.textContent.includes(needle));
  if (found === undefined) throw new Error(`no paragraph with ${needle}`);

  return found;
}

function buttonByText(node: FakeEl, text: string): FakeEl {
  const found = collect(node, "button").find((button) => button.textContent === text);
  if (found === undefined) throw new Error(`no button ${text}`);

  return found;
}

// The evidence block: the panel's only <pre>.
function evidenceBlock(node: FakeEl): FakeEl {
  const found = collect(node, "pre")[0];
  if (found === undefined) throw new Error("no evidence block");

  return found;
}

// The deadline knob: the only number input of the panel.
function numberInput(node: FakeEl): FakeEl {
  const found = collect(node, "input").find((input) => input.type === "number");
  if (found === undefined) throw new Error("no timeout input");

  return found;
}

// A trimmed OpenAPI document with one probeable route.
const doc = {
  openapi: "3.1.0",
  paths: {
    "/v1/ping": { get: { responses: { 200: { description: "ok" } } } },
  },
};

const TIMEOUT_KEY = "honkbox.probe.timeoutSeconds";

const store = new Map<string, string>();
const signals: Array<AbortSignal | undefined> = [];
let hangs = false;

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;
const originalStorage = globalThis.localStorage;

async function flush(ms = 0): Promise<void> {
  // bun's advanceTimersByTime(0) still moves the clock by a millisecond, so a
  // zero flush only drains the microtasks.
  if (ms > 0) jest.advanceTimersByTime(ms);
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

// The double's own contract: a browser fetch rejects with an AbortError when
// the signal aborts. The panel never sees that rejection (the transport
// settles on the signal itself), so the double is pinned on its own.
function abortingFetch(signal?: AbortSignal): Promise<Response> {
  return new Promise<Response>((_, reject) => {
    const abort = (): void => {
      reject(new DOMException("The operation was aborted.", "AbortError"));
    };

    if (signal === undefined) return;
    if (signal.aborted) {
      abort();
      return;
    }

    signal.addEventListener("abort", abort, { once: true });
  });
}

beforeAll(() => {
  globalThis.document = {
    createElement: (tag: string): HTMLElement => new FakeEl(tag) as unknown as HTMLElement,
  } as unknown as Document;
  globalThis.localStorage = {
    getItem: (key: string): string | null => store.get(key) ?? null,
    setItem: (key: string, value: string): void => {
      store.set(key, value);
    },
  } as unknown as Storage;
  globalThis.fetch = ((input: string | URL | Request, init?: RequestInit) => {
    const signal = init?.signal ?? undefined;
    signals.push(signal);
    const url = String(input);
    if (!hangs && url === "/v1/openapi.json") {
      return Promise.resolve(Response.json(doc));
    }

    // A probe route answers with the server's own words, so the evidence
    // block is exercised end to end.
    if (!hangs && url === "/v1/ping") {
      return Promise.resolve(
        new Response("{\"ok\":true}", {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
      );
    }

    // A slow route never settles on its own; the signal decides.
    return abortingFetch(signal);
  }) as typeof fetch;
  jest.useFakeTimers();
});

beforeEach(() => {
  signals.length = 0;
  hangs = false;
  store.clear();
  jest.clearAllTimers();
});

afterAll(() => {
  jest.useRealTimers();
  globalThis.fetch = originalFetch;
  globalThis.document = originalDocument;
  globalThis.localStorage = originalStorage;
});

test("the operator deadline bounds the document fetch", async () => {
  store.set(TIMEOUT_KEY, "45");
  hangs = true;
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const signal = signals[0];
  expect(signal?.aborted).toBe(false);
  await flush(44_999);
  expect(signal?.aborted).toBe(false);
  await flush(1);
  // The request was aborted at the operator's deadline, not at the default.
  expect(signal?.aborted).toBe(true);
  expect(paragraphWith(host, "openapi document fetch aborted after").textContent).toContain(
    "45 s",
  );
});

test("the operator deadline bounds the probe request", async () => {
  store.set(TIMEOUT_KEY, "45");
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  expect(paragraphWith(host, "routes from").textContent).toContain(
    "routes from /v1/openapi.json",
  );

  hangs = true;
  buttonByText(host, "Send").click();
  await flush();

  const signal = signals[1];
  expect(signal?.aborted).toBe(false);
  await flush(44_999);
  expect(signal?.aborted).toBe(false);
  await flush(1);
  expect(signal?.aborted).toBe(true);
  expect(paragraphWith(host, "GET /v1/ping aborted after").textContent).toContain("45 s");
});

test("Cancel stops the running request and names it", async () => {
  store.set(TIMEOUT_KEY, "45");
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const send = buttonByText(host, "Send");
  const cancel = buttonByText(host, "Cancel");
  // Nothing is running yet, so there is nothing to cancel. The contract is
  // "Cancel is enabled exactly while a request is in flight": this is the
  // "nothing runs" half, and it fails if run() stops disabling the button.
  expect(cancel.disabled).toBe(true);

  const refresh = buttonByText(host, "Refresh routes");
  hangs = true;
  send.click();
  await flush();
  expect(send.disabled).toBe(true);
  // Only one request runs at a time.
  expect(refresh.disabled).toBe(true);
  // The "in flight" half: Cancel is enabled while the request runs. This
  // fails if run() stops enabling it.
  expect(cancel.disabled).toBe(false);

  cancel.click();
  await flush();
  const cancelled = paragraphWith(host, "cancelled by the operator").textContent;
  expect(cancelled).toContain("GET /v1/ping");
  // The cancellation is named as such - not as a raw abort failure.
  expect(cancelled).not.toContain("failed");
  // The request underneath is gone, and the panel is ready for the next one.
  expect(signals[1]?.aborted).toBe(true);
  expect(send.disabled).toBe(false);
  expect(refresh.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);

  // The deadline never fires for a request the operator stopped.
  await flush(45_000);
  expect(paragraphWith(host, "cancelled by the operator").textContent).not.toContain(
    "aborted after",
  );
});

test("Cancel stops the document fetch while it starts up", async () => {
  store.set(TIMEOUT_KEY, "45");
  hangs = true;
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const cancel = buttonByText(host, "Cancel");
  // The startup document fetch is a request in flight, so Cancel is enabled.
  expect(cancel.disabled).toBe(false);
  cancel.click();
  await flush();

  const stopped = paragraphWith(host, "cancelled by the operator").textContent;
  expect(stopped).toContain("openapi document fetch");
  // The document request underneath was aborted, not left hanging.
  expect(signals[0]?.aborted).toBe(true);
});

test("the committed timeout is kept as typed and stored", async () => {
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const input = numberInput(host);
  input.value = "99999";
  input.emit("input");
  input.emit("change");

  // The operator's value is kept as typed, not rewritten to the clamped one.
  expect(input.value).toBe("99999");
  expect(store.get(TIMEOUT_KEY)).toBe("99999");
  // The note names the deadline in force and says that the clamp bit.
  const note = paragraphWith(host, "requests are aborted after").textContent;
  expect(note).toContain("3600 s");
  expect(note).toContain("clamped");
});

test("the deadline comes from the input, not from the stored value", async () => {
  store.set(TIMEOUT_KEY, "45");
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const input = numberInput(host);
  input.value = "10";
  input.emit("input");

  // The note follows the input live.
  const note = paragraphWith(host, "requests are aborted after").textContent;
  expect(note).toContain("10 s");
  expect(note).not.toContain("45 s");

  hangs = true;
  buttonByText(host, "Send").click();
  await flush();

  // The request runs under the input's deadline, not the stored one.
  const signal = signals[1];
  await flush(9_999);
  expect(signal?.aborted).toBe(false);
  await flush(1);
  expect(signal?.aborted).toBe(true);
});

test("Cancel is inert when no request runs", async () => {
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const cancel = buttonByText(host, "Cancel");
  expect(cancel.disabled).toBe(true);
  cancel.click();
  await flush();

  expect(paragraphWith(host, "routes from").textContent).toContain(
    "routes from /v1/openapi.json",
  );
});

test("the DOM double rejects with an AbortError when its signal aborts", async () => {
  const controller = new AbortController();
  let settled: unknown = undefined;
  let didSettle = false;
  abortingFetch(controller.signal).then(
    () => {
      didSettle = true;
    },
    (err: unknown) => {
      didSettle = true;
      settled = err;
    },
  );

  controller.abort();
  await flush();

  // The double rejects on the signal; it never hangs on an aborted one.
  expect(didSettle).toBe(true);
  expect(settled).toBeInstanceOf(DOMException);
  expect((settled as DOMException).name).toBe("AbortError");
});

test("the evidence block shows the server's own words and nothing else", async () => {
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  buttonByText(host, "Send").click();
  await flush();

  // The server's answer, verbatim: no client-side sentence in front of it.
  expect(evidenceBlock(host).textContent).toBe(
    formatEvidence({
      method: "GET",
      path: "/v1/ping",
      requestBody: "",
      status: 200,
      contentType: "application/json",
      body: "{\"ok\":true}",
      bodyBytes: 11,
    }).join("\n"),
  );
});

test("a committed timeout without an input event updates the note and is stored", async () => {
  const host = new FakeEl("div");
  mountProbe(host as unknown as HTMLElement);
  await flush();

  const input = numberInput(host);
  input.value = "12";
  // A programmatic value change fires "change" only.
  input.emit("change");

  const note = paragraphWith(host, "requests are aborted after").textContent;
  expect(note).toContain("12 s");
  expect(store.get(TIMEOUT_KEY)).toBe("12");
});
