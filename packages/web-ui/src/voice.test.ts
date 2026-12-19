import { afterAll, beforeAll, beforeEach, expect, test } from "bun:test";
import { mountVoice } from "./voice";

// Minimal DOM/media/fetch doubles: the panel is mounted and its button is
// clicked, with no microphone, no audio device and no real sockets.
class FakeEl {
  textContent = "";
  value = "";
  placeholder = "";
  controls = false;
  src = "";
  style: Record<string, string> = {};
  children: Array<FakeEl | FakeOption | string> = [];
  private attrs = new Map<string, string>();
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

  append(...nodes: Array<FakeEl | FakeOption | string>): void {
    this.children.push(...nodes);
  }

  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
  }

  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }

  addEventListener(type: string, fn: () => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  }

  click(): void {
    for (const fn of this.handlers.get("click") ?? []) fn();
  }

  play(): Promise<void> {
    return Promise.resolve();
  }
}

class FakeOption {
  constructor(readonly text: string, readonly value: string) {}
}

class FakeAudioContext {
  readonly sampleRate = 16000;
  readonly destination = {};
  createMediaStreamSource(): { connect: () => void; disconnect: () => void; } {
    return { connect: () => {}, disconnect: () => {} };
  }

  createScriptProcessor(): {
    onaudioprocess: ((ev: unknown) => void) | null;
    connect: () => void;
    disconnect: () => void;
  } {
    return { onaudioprocess: null, connect: () => {}, disconnect: () => {} };
  }

  // The capture path routes the script processor through a muted gain into
  // the destination (the processor only pumps when it reaches one).
  createGain(): { gain: { value: number; }; connect: () => void; } {
    return { gain: { value: 1 }, connect: () => {} };
  }

  close(): Promise<void> {
    return Promise.resolve();
  }
}

const doc = {
  createElement(tag: string): FakeEl {
    return new FakeEl(tag);
  },
};

const store = new Map<string, string>();
const storage = {
  getItem: (key: string): string | null => store.get(key) ?? null,
  setItem: (key: string, value: string): void => {
    store.set(key, value);
  },
};

const blobSeq = { value: 0 };
const revoked: string[] = [];
const fetchCalls: string[] = [];

type Handler = (init?: RequestInit) => Promise<Response>;
let transcribe: Handler = () => Promise.reject(new Error("no transcribe double"));
let chat: Handler = () => Promise.reject(new Error("no chat double"));
let synthesize: Handler = () => Promise.reject(new Error("no synthesize double"));
let chatCalls = 0;
let synthCalls = 0;
let voices: Array<{ id: string; language: string; gender: string; }> = [];

function fetchDouble(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const url = String(input);
  fetchCalls.push(url);
  if (url === "/v1/audio/voices") return Promise.resolve(Response.json({ data: voices }));
  if (url.startsWith("/v1/transcribe")) return transcribe(init);
  if (url === "/v1/chat") return chat(init);
  if (url === "/v1/synthesize") return synthesize(init);
  return Promise.reject(new Error(`unexpected fetch ${url}`));
}

// The browser's fetch contract: an aborted request rejects with an AbortError.
function abortable(init?: RequestInit): Promise<Response> {
  return new Promise<Response>((_, reject) => {
    const signal = init?.signal;
    const abort = (): void => reject(new DOMException("The operation was aborted.", "AbortError"));
    if (signal == null || signal.aborted) {
      abort();
      return;
    }

    signal.addEventListener("abort", abort, { once: true });
  });
}

async function flush(): Promise<void> {
  for (let i = 0; i < 30; i += 1) await Promise.resolve();
}

const getUserMedia = (): Promise<{ getTracks: () => Array<{ stop: () => void; }>; }> =>
  Promise.resolve({ getTracks: () => [{ stop: () => {} }] });

function mount(): FakeEl {
  const host = new FakeEl("div");
  mountVoice(host as unknown as HTMLElement);
  return host;
}

function findAll(node: FakeEl, tag: string): FakeEl[] {
  return [
    ...(node.tag === tag ? [node] : []),
    ...node.children.filter((child): child is FakeEl => child instanceof FakeEl)
      .flatMap((child) => findAll(child, tag)),
  ];
}

function first(node: FakeEl, tag: string): FakeEl {
  const found = findAll(node, tag)[0];
  if (found === undefined) throw new Error(`no ${tag}`);
  return found;
}

const originalFetch = globalThis.fetch;
const originalDocument = globalThis.document;
const originalStorage = globalThis.localStorage;
const originalOption = (globalThis as unknown as Record<string, unknown>).Option;
const originalAudioContext = (globalThis as unknown as Record<string, unknown>).AudioContext;
const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
const originalCreate = URL.createObjectURL;
const originalRevoke = URL.revokeObjectURL;

beforeAll(() => {
  globalThis.document = doc as unknown as Document;
  globalThis.localStorage = storage as unknown as Storage;
  const globals = globalThis as unknown as Record<string, unknown>;
  globals.Option = FakeOption;
  globals.AudioContext = FakeAudioContext;
  Object.defineProperty(globalThis, "navigator", {
    value: { mediaDevices: { getUserMedia } },
    configurable: true,
    writable: true,
  });
  URL.createObjectURL = (): string => `blob:${blobSeq.value += 1}`;
  URL.revokeObjectURL = (url: string): void => {
    revoked.push(url);
  };
  globalThis.fetch = fetchDouble as typeof fetch;
});

beforeEach(() => {
  store.clear();
  revoked.length = 0;
  fetchCalls.length = 0;
  blobSeq.value = 0;
  chatCalls = 0;
  synthCalls = 0;
  voices = [];
  transcribe = () => Promise.reject(new Error("no transcribe double"));
  chat = () => {
    chatCalls += 1;
    return Promise.resolve(Response.json({ text: "reply" }));
  };
  synthesize = () => {
    synthCalls += 1;
    return Promise.resolve(new Response(new Uint8Array([1, 2])));
  };
});

afterAll(() => {
  globalThis.fetch = originalFetch;
  globalThis.document = originalDocument;
  globalThis.localStorage = originalStorage;
  const globals = globalThis as unknown as Record<string, unknown>;
  globals.Option = originalOption;
  globals.AudioContext = originalAudioContext;
  if (originalNavigator !== undefined) {
    Object.defineProperty(globalThis, "navigator", originalNavigator);
  }

  URL.createObjectURL = originalCreate;
  URL.revokeObjectURL = originalRevoke;
});

test("Stop ends recording, then Cancel aborts the chain and later fetches never fire", async () => {
  transcribe = (init) => abortable(init);
  const host = mount();
  await flush();
  const btn = first(host, "button");

  btn.click();
  await flush();
  expect(btn.textContent).toBe("Stop");

  btn.click();
  await flush();
  expect(btn.textContent).toBe("Cancel");
  expect(fetchCalls.some((url) => url.startsWith("/v1/transcribe"))).toBe(true);

  btn.click();
  await flush();
  expect(first(host, "p").textContent).toBe("cancelled");
  expect(btn.textContent).toBe("Record");
  expect(chatCalls).toBe(0);
  expect(synthCalls).toBe(0);
});

test("the previous turn's blob URL is revoked when the next one starts", async () => {
  transcribe = () => Promise.resolve(Response.json({ text: "hello" }));
  const host = mount();
  await flush();
  const btn = first(host, "button");
  const player = first(host, "audio");

  for (let turn = 1; turn <= 2; turn += 1) {
    btn.click();
    await flush();
    btn.click();
    await flush();
    expect(first(host, "p").textContent).toBe("done");
  }

  expect(player.src).toBe("blob:2");
  expect(revoked).toEqual(["blob:1"]);
});

test("a non-ok response surfaces the OpenAI envelope message", async () => {
  for (const status of [429, 400]) {
    transcribe = () =>
      Promise.resolve(Response.json({ error: { message: "rate limited" } }, { status }));
    const host = mount();
    await flush();
    const btn = first(host, "button");
    btn.click();
    await flush();
    btn.click();
    await flush();
    expect(first(host, "p").textContent).toBe(`error: transcribe ${status}: rate limited`);
    expect(btn.textContent).toBe("Record");
  }
});

test("the voice picker is populated from /v1/audio/voices", async () => {
  voices = [{ id: "af_bella", language: "en", gender: "female" }];
  const host = mount();
  await flush();
  const select = first(host, "select");
  const options = select.children.filter(
    (child): child is FakeOption => child instanceof FakeOption,
  );
  expect(options.map((option) => option.text)).toEqual(["voice (default)", "af_bella (en/female)"]);
  expect(options[1]?.value).toBe("af_bella");
  expect(select.getAttribute("aria-label")).toBe("voice");
});

test("recording routes the mic through a muted gain, never straight to the output", async () => {
  const gainNodes: Array<{ gain: { value: number; }; }> = [];
  const boom = FakeAudioContext.prototype.createGain;
  FakeAudioContext.prototype.createGain = function() {
    const node = boom.call(this);
    gainNodes.push(node);
    return node;
  };

  transcribe = () => Promise.resolve(Response.json({ text: "hello" }));
  const host = mount();
  try {
    await flush();
    const btn = first(host, "button");
    btn.click();
    await flush();
    btn.click();
    await flush();
    expect(first(host, "p").textContent).toBe("done");
    // Exactly one gain node between the capture and the destination, muted.
    expect(gainNodes.length).toBe(1);
    expect(gainNodes[0]?.gain.value).toBe(0);
  } finally {
    FakeAudioContext.prototype.createGain = boom;
  }
});

test("a throwing AudioContext constructor still stops the mic tracks", async () => {
  const stops: string[] = [];
  const savedNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    value: {
      mediaDevices: {
        getUserMedia: (): Promise<{ getTracks: () => Array<{ stop: () => void; }>; }> =>
          Promise.resolve({ getTracks: () => [{ stop: () => stops.push("track") }] }),
      },
    },
    configurable: true,
    writable: true,
  });

  // Construction itself fails (unsupported sample rate, exhausted device):
  // the guard must still release the mic before the error propagates.
  const globals = globalThis as unknown as Record<string, unknown>;
  const boomAudio = globals.AudioContext;
  globals.AudioContext = function boomAudioContext(): never {
    throw new Error("no such sample rate");
  };
  const host = mount();
  try {
    await flush();
    first(host, "button").click();
    await flush();
    expect(stops).toEqual(["track"]);
    expect(first(host, "p").textContent).toContain("error:");
    expect(first(host, "button").textContent).toBe("Record");
  } finally {
    globals.AudioContext = boomAudio;
    if (savedNavigator !== undefined) {
      Object.defineProperty(globalThis, "navigator", savedNavigator);
    }
  }
});

test("a failed recording setup still stops the mic tracks", async () => {
  const stops: string[] = [];
  const savedNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    value: {
      mediaDevices: {
        getUserMedia: (): Promise<{ getTracks: () => Array<{ stop: () => void; }>; }> =>
          Promise.resolve({ getTracks: () => [{ stop: () => stops.push("track") }] }),
      },
    },
    configurable: true,
    writable: true,
  });

  const boom = FakeAudioContext.prototype.createScriptProcessor;
  FakeAudioContext.prototype.createScriptProcessor = function(): {
    onaudioprocess: ((ev: unknown) => void) | null;
    connect: () => void;
    disconnect: () => void;
  } {
    throw new Error("no script processor");
  } as typeof boom;

  const host = mount();
  try {
    await flush();
    first(host, "button").click();
    await flush();
    // The failure must not leave the microphone running, and the panel
    // reports the error instead of hanging on "recording…".
    expect(stops).toEqual(["track"]);
    expect(first(host, "p").textContent).toContain("error:");
    expect(first(host, "button").textContent).toBe("Record");
  } finally {
    FakeAudioContext.prototype.createScriptProcessor = boom;
    if (savedNavigator !== undefined) {
      Object.defineProperty(globalThis, "navigator", savedNavigator);
    }
  }
});
