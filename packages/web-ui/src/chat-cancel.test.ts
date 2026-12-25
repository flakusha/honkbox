import { afterAll, afterEach, beforeEach, expect, jest, test } from "bun:test";
import { mountChatCore } from "./chat";

// The chat surface mounted against DOM/fetch doubles: a stalled stream is
// cancelled through the panel's Cancel button — Send is released, the
// partial text is kept, the reader is cancelled and the fetch signal is
// aborted — while normal completion and the error path stay unchanged.
class FakeEl {
  // DOM textContent semantics: the node's own text plus all descendants.
  own = "";
  value = "";
  type = "";
  placeholder = "";
  accept = "";
  multiple = false;
  hidden = false;
  disabled = false;
  style: Record<string, string> = {};
  children: FakeEl[] = [];
  private html = "";
  private handlers = new Map<string, Array<(ev: unknown) => void>>();

  constructor(readonly tag: string) {}

  get textContent(): string {
    return this.own + this.children.map((child) => child.textContent).join("");
  }

  set textContent(value: string) {
    this.own = value;
  }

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

  addEventListener(type: string, fn: (ev: unknown) => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  }

  click(): void {
    for (const fn of this.handlers.get("click") ?? []) fn(undefined);
  }

  emit(type: string, ev: unknown = undefined): void {
    for (const fn of this.handlers.get(type) ?? []) fn(ev);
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

function buttonByText(node: FakeEl, text: string): FakeEl {
  const found = collect(node, "button").find((button) => button.textContent === text);
  if (found === undefined) throw new Error(`no button ${text}`);

  return found;
}

function paragraphWith(node: FakeEl, needle: string): FakeEl {
  const found = collect(node, "p").find((paragraph) => paragraph.textContent.includes(needle));
  if (found === undefined) throw new Error(`no paragraph with ${needle}`);

  return found;
}

const signals: Array<AbortSignal | undefined> = [];
let cancelled = 0;

async function flush(): Promise<void> {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

// Drain microtasks until the panel releases Send (bounded so a regression
// fails instead of hanging the run).
async function untilSendEnabled(send: FakeEl): Promise<void> {
  for (let i = 0; i < 100 && send.disabled; i += 1) await flush();
}

// Stream whose first chunk carries one token, then hangs forever; the
// reader rejects on abort and `cancel()` is observable.
function stubStalledFetch(): void {
  const enc = new TextEncoder();
  globalThis.fetch = (async (_url: string | URL, init?: RequestInit) => {
    const signal = init?.signal;
    signals.push(signal ?? undefined);
    const abortErr = (): DOMException =>
      new DOMException("The operation was aborted.", "AbortError");
    let { promise, reject } = Promise.withResolvers<{ done: boolean; value?: Uint8Array; }>();
    signal?.addEventListener("abort", () => reject(abortErr()), { once: true });
    let reads = 0;
    const body = {
      getReader: () => ({
        read: (): Promise<{ done: boolean; value?: Uint8Array; }> => {
          if (reads === 0) {
            reads += 1;

            return Promise.resolve({
              done: false,
              value: enc.encode("data: {\"token\":\"par\"}\n\n"),
            });
          }

          ({ promise, reject } = Promise.withResolvers<{ done: boolean; value?: Uint8Array; }>());
          return promise;
        },
        cancel: async (): Promise<void> => {
          cancelled += 1;
          reject(abortErr());
        },
      }),
    };
    return { ok: true, body, status: 200 } as unknown as Response;
  }) as unknown as typeof fetch;
}

// Stream that hangs before emitting any token; the reader rejects on
// abort. Any later call completes normally over an SSE body, and every
// request body is recorded so a test can inspect the history sent.
function stubStalledEmptyFetch(bodies: string[]): void {
  let calls = 0;
  globalThis.fetch = (async (_url: string | URL, init?: RequestInit) => {
    bodies.push(String(init?.body ?? ""));
    calls += 1;
    if (calls > 1) {
      return new Response("data: {\"token\":\"ok\"}\n\ndata: [DONE]\n\n", { status: 200 });
    }
    const signal = init?.signal;
    signals.push(signal ?? undefined);
    const abortErr = (): DOMException =>
      new DOMException("The operation was aborted.", "AbortError");
    let { promise, reject } = Promise.withResolvers<{ done: boolean; value?: Uint8Array; }>();
    signal?.addEventListener("abort", () => reject(abortErr()), { once: true });
    const body = {
      getReader: () => ({
        read: (): Promise<{ done: boolean; value?: Uint8Array; }> => promise,
        cancel: async (): Promise<void> => {
          cancelled += 1;
          reject(abortErr());
        },
      }),
    };
    return { ok: true, body, status: 200 } as unknown as Response;
  }) as unknown as typeof fetch;
}

function stubSseFetch(body: string): void {
  globalThis.fetch = (async (_url: string | URL, init?: RequestInit) => {
    signals.push(init?.signal ?? undefined);

    return new Response(body, { status: 200 });
  }) as unknown as typeof fetch;
}

// Same SSE body as stubSseFetch but over a fake body whose reader records
// `cancel()` in the shared `cancelled` counter, so a test can assert the
// connection handle is released even when the turn ends by the server. Any
// later call (the non-streaming fallback) answers with `fallback`.
function stubSseReaderFetch(body: string, fallback?: Response): void {
  const enc = new TextEncoder();
  let calls = 0;
  globalThis.fetch = (async (_url: string | URL, init?: RequestInit) => {
    signals.push(init?.signal ?? undefined);
    calls += 1;
    if (calls > 1 && fallback) return fallback;
    let served = false;
    const frame = enc.encode(body);
    const bodyObj = {
      getReader: () => ({
        read: (): Promise<{ done: boolean; value?: Uint8Array; }> => {
          if (served) return Promise.resolve({ done: true });
          served = true;

          return Promise.resolve({ done: false, value: frame });
        },
        cancel: async (): Promise<void> => {
          cancelled += 1;
        },
      }),
    };

    return { ok: true, body: bodyObj, status: 200 } as unknown as Response;
  }) as unknown as typeof fetch;
}

function stubErrorFetch(): void {
  globalThis.fetch =
    (async () =>
      Response.json({ error: { message: "gpu_slot_busy", type: "server_error" } }, {
        status: 429,
      })) as unknown as typeof fetch;
}

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;

jest.useFakeTimers();

beforeEach(() => {
  signals.length = 0;
  cancelled = 0;
  globalThis.document = {
    createElement: (tag: string): HTMLElement => new FakeEl(tag) as unknown as HTMLElement,
  } as unknown as Document;
});

afterEach(() => {
  globalThis.document = originalDocument;
});

afterAll(() => {
  globalThis.fetch = originalFetch;
});

function mount(): { host: FakeEl; input: FakeEl; send: FakeEl; cancel: FakeEl; } {
  const host = new FakeEl("div");
  mountChatCore(host as unknown as HTMLElement, { getModel: () => "m" });
  const input = collect(host, "input").find((node) => node.placeholder === "message");
  if (input === undefined) throw new Error("no message input");
  const send = buttonByText(host, "Send");
  const cancel = buttonByText(host, "Cancel");

  return { host, input, send, cancel };
}

test("Cancel is disabled while no turn is in flight", () => {
  const { cancel, send } = mount();
  expect(cancel.disabled).toBe(true);
  expect(send.disabled).toBe(false);
});

test("stalled stream + Cancel: Send released, partial kept, reader cancelled, signal aborted", async () => {
  stubStalledFetch();
  const { host, input, send, cancel } = mount();
  expect(cancel.disabled).toBe(true);

  const form = collect(host, "form")[0];
  input.value = "hi";
  form?.emit("submit", { preventDefault(): void {} });
  await flush();

  const reply = paragraphWith(host, "assistant:");
  expect(reply.textContent).toBe("assistant: par");
  expect(send.disabled).toBe(true);
  expect(cancel.disabled).toBe(false);

  cancel.click();
  await untilSendEnabled(send);

  expect(send.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);
  expect(reply.textContent).toBe("assistant: par cancelled");
  expect(reply.children.some((child) => child.style.fontStyle === "italic")).toBe(true);
  expect(cancelled).toBe(1);
  expect(signals[0]?.aborted).toBe(true);
});

test("normal completion is unaffected: final text, Send released, Cancel idle", async () => {
  stubSseFetch(
    ["data: {\"token\":\"a\"}", "", "data: {\"token\":\"b\"}", "", "data: [DONE]", ""].join("\n"),
  );
  const { host, input, send, cancel } = mount();
  const form = collect(host, "form")[0];
  input.value = "hi";
  form?.emit("submit", { preventDefault(): void {} });
  await untilSendEnabled(send);

  const reply = paragraphWith(host, "assistant:");
  expect(reply.textContent).toBe("assistant: ab");
  expect(send.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);
  expect(cancelled).toBe(0);
  expect(signals[0]?.aborted).toBe(false);
});

test("cancel before any token: italic note, no assistant text, no assistant history entry", async () => {
  const bodies: string[] = [];
  stubStalledEmptyFetch(bodies);
  const { host, input, send, cancel } = mount();

  const form = collect(host, "form")[0];
  input.value = "hi";
  form?.emit("submit", { preventDefault(): void {} });
  await flush();

  const reply = paragraphWith(host, "assistant:");
  expect(reply.textContent).toBe("assistant: generating…");
  cancel.click();
  await untilSendEnabled(send);

  expect(reply.textContent).toBe("cancelled before any output");
  expect(reply.style.fontStyle).toBe("italic");
  expect(reply.children.some((child) => child.style.fontStyle === "italic")).toBe(false);
  expect(send.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);
  expect(cancelled).toBe(1);
  expect(signals[0]?.aborted).toBe(true);

  // The next turn's request carries only user messages: the cancelled
  // turn left no assistant entry behind.
  input.value = "again";
  form?.emit("submit", { preventDefault(): void {} });
  await untilSendEnabled(send);

  const request = JSON.parse(bodies[1] ?? "{}") as { messages?: Array<{ role: string; }>; };
  expect(request.messages?.every((message) => message.role === "user")).toBe(true);
});

test("error path still renders the error and re-enables Send", async () => {
  stubErrorFetch();
  const { host, input, send, cancel } = mount();
  const form = collect(host, "form")[0];
  input.value = "hi";
  form?.emit("submit", { preventDefault(): void {} });
  await untilSendEnabled(send);

  expect(paragraphWith(host, "error:").textContent).toBe("error: gpu_slot_busy");
  expect(send.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);
});

test("DONE frame releases the reader: text kept, reader cancelled, Send released", async () => {
  stubSseReaderFetch(
    ["data: {\"token\":\"a\"}", "", "data: {\"token\":\"b\"}", "", "data: [DONE]", ""].join(
      "\n",
    ),
  );
  const { host, input, send, cancel } = mount();
  const form = collect(host, "form")[0];
  input.value = "hi";
  form?.emit("submit", { preventDefault(): void {} });
  await untilSendEnabled(send);

  expect(paragraphWith(host, "assistant:").textContent).toBe("assistant: ab");
  expect(send.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);
  expect(signals[0]?.aborted).toBe(false);
  // The turn ended by the server, not the operator: the reader is still
  // released instead of holding the connection until the peer closes it.
  expect(cancelled).toBe(1);
});

test("error frame aborts cleanly: error shown, reader cancelled, Send released", async () => {
  stubSseReaderFetch(
    ["event: error", "data: boom", ""].join("\n"),
    // The fallback POST answers with the same OpenAI envelope: the surfaced
    // error names the frame's reason either way.
    Response.json({ error: { message: "boom", type: "server_error" } }, { status: 500 }),
  );
  const { host, input, send, cancel } = mount();
  const form = collect(host, "form")[0];
  input.value = "hi";
  form?.emit("submit", { preventDefault(): void {} });
  await untilSendEnabled(send);

  expect(paragraphWith(host, "error:").textContent).toBe("error: boom");
  expect(send.disabled).toBe(false);
  expect(cancel.disabled).toBe(true);
  expect(signals[0]?.aborted).toBe(false);
  expect(cancelled).toBe(1);
});
