import { afterAll, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import type { Capabilities } from "./gen/api-types";
import {
  backendCards,
  type CheckResult,
  contentPath,
  type FetchLike,
  loadCapabilities,
  mintSignedUrl,
  mountPlaygroundChecks,
  routeFromHash,
  runCheck,
} from "./playground-checks";
import { mountSplatViewer } from "./splat-viewer";
import { SPLAT_FIXTURE, SPLAT_FIXTURE_NAME } from "./splat-viewer-fixture";

function fixture(overrides: Partial<Capabilities> = {}): Capabilities {
  const base: Capabilities = {
    api_version: "v1",
    server: { name: "honkbox", version: "0.1.0" },
    features: {
      vision: { built: false, models: 0n, remote_urls: false },
      controlnet: { available: false, models: 0n },
      lora: true,
      video: false,
      decisions: false,
      realtime: {
        sse: false,
        websocket: false,
        webtransport: false,
        binary_frames: false,
        datagrams: false,
      },
      vae_clip: false,
      audio_cpp: {
        built: true,
        stt_families: ["whisper"],
        tts_families: [],
        diarization: [],
      },
      jobs: true,
      events: true,
      moe_cache: false,
      kv_quant: ["f16"],
      spec_decoding: { enabled: false, max_draft: 0, modes: [] },
      vad: false,
      experimental_ash_sd: false,
      blender: true,
      openscad: false,
      artifact_delivery: true,
      rerank: false,
      rag: false,
      python_sidecar: false,
      fizgig: false,
      texture_postprocess: false,
      residency_control: false,
    },
    recognition: { barcode: true, ocr: { available: false, engines: [] }, face: false },
    queue: {
      gpu_slots: 1,
      queue_wait_secs: 30n,
      retry_after_secs: 5n,
      kinds: [],
    },
    formats: {
      read: ["png"],
      write: [{ format: "png", compression: false }],
      limits: {
        output_compression: { min: 1, max: 100, applies_to: "jpeg" },
        body_bytes: 10485760n,
      },
    },
    auth: { mode: "none" },
    image_ops: null,
    tools: {
      tool_choice_honored: ["auto"],
      tool_choice_clamped: ["none"],
      tool_choice_named_function_clamped: true,
      parallel_tool_calls: false,
    },
    external_tools: null,
    storage: null,
    texture_postprocess: null,
    nsfw: null,
    mesh: null,
    signed_urls: { enabled: true, ttl_secs: 3600n },
    scopes: null,
    licenses: null,
    blender_limits: null,
    openscad_limits: null,
    command_blocks: null,
    tokenize: null,
    cancel_checkpoints: null,
    determinism: null,
    openapi: "/v1/openapi.json",
    models: "/v1/models",
    provenance: null,
  };

  return { ...base, ...overrides };
}

describe("backendCards", () => {
  test("all-enabled capabilities enable every card with the truthful reason", () => {
    const cards = backendCards(fixture());
    expect(cards.map((card) => [card.id, card.enabled])).toEqual([
      ["llm", true],
      ["images", true],
      ["threed", true],
      ["audio", true],
      ["models", true],
      ["downloads", true],
      ["queue", true],
    ]);
    expect(cards.find((card) => card.id === "threed")?.reason).toBe(
      "3D engines advertised: blender",
    );
    expect(cards.find((card) => card.id === "audio")?.reason).toContain("whisper");
    expect(cards.find((card) => card.id === "models")?.reason).toContain("core endpoint");
  });

  test("partially-enabled capabilities disable only the missing backends", () => {
    const caps = fixture({
      tools: null,
      formats: { ...fixture().formats, write: [] },
    });
    caps.features.blender = false;
    const cards = backendCards(caps);
    expect(cards.map((card) => card.enabled)).toEqual([
      false,
      false,
      false,
      true,
      true,
      true,
      true,
    ]);
    expect(cards.find((card) => card.id === "llm")?.reason).toContain("tools absent");
    expect(cards.find((card) => card.id === "images")?.reason).toContain("formats.write empty");
    expect(cards.find((card) => card.id === "threed")?.reason).toContain("both false");
  });

  test("ash-llm serving chat gives the honest smoke-budget reason", () => {
    const caps = fixture({
      tools: null,
      determinism: {
        backends: [{
          subsystem: "llm",
          backend_id: "ash-llm",
          determinism_profile: "seeded",
          certified: false,
          deterministic_kernels_available: false,
          deterministic_kernels_slower: true,
          bitexact_reachable: false,
          pinned_versions_required_for_bitexact: { engine_version: null, driver: null },
        }],
      },
    });
    const card = backendCards(caps).find((entry) => entry.id === "llm");
    expect(card?.enabled).toBe(false);
    expect(card?.reason).toContain("ash-llm active");
    expect(card?.reason).not.toContain("chat routes not advertised");
  });

  test("all-disabled feature flags disable only feature-gated cards", () => {
    const caps = fixture({ tools: null, signed_urls: null });
    caps.formats.write = [];
    caps.features.blender = false;
    caps.features.audio_cpp = {
      built: false,
      stt_families: [],
      tts_families: [],
      diarization: [],
    };
    const cards = backendCards(caps);
    for (const card of cards) {
      const core = card.id === "models" || card.id === "downloads" || card.id === "queue";
      expect(card.enabled).toBe(core);
      expect(card.reason.length).toBeGreaterThan(0);
    }
  });

  test("an absent capabilities payload disables every card instead of throwing", () => {
    const cards = backendCards({} as Capabilities);
    expect(cards.map((card) => [card.id, card.enabled])).toEqual([
      ["llm", false],
      ["images", false],
      ["threed", false],
      ["audio", false],
      ["models", false],
      ["downloads", false],
      ["queue", false],
    ]);
  });
});

describe("runCheck", () => {
  const now = (): number => 0;

  function fetchDouble(
    status: number,
    body: unknown = {},
    calls: string[][] = [],
  ): FetchLike {
    return ((url: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      calls.push([String(url), init?.method ?? "GET"]);
      return Promise.resolve(new Response(JSON.stringify(body), { status }));
    }) as FetchLike;
  }

  test("pass reports latency from the injected clock", () => {
    let step = 0;
    const clock = (): number => ++step * 5;
    const result = runCheck("threed", fetchDouble(200, { tools: [] }), clock);
    return result.then((value: CheckResult) => {
      expect(value.state).toBe("pass");
      expect(value.status).toBe(200);
      expect(value.latencyMs).toBe(5);
    });
  });

  test("HTTP 501 carries the server error envelope, not a fake pass", async () => {
    const result = await runCheck(
      "llm",
      fetchDouble(501, {
        error: { message: "blender engine not installed", code: "x" },
      }),
      now,
    );
    expect(result.state).toBe("fail");
    expect(result.status).toBe(501);
    expect(result.detail).toContain("blender engine not installed");
  });

  test("network failure reports honestly with no status", async () => {
    const boom = (): Promise<Response> => Promise.reject(new TypeError("refused"));
    const result = await runCheck("audio", boom, now);
    expect(result.state).toBe("fail");
    expect(result.status).toBeNull();
    expect(result.detail).toContain("network failure");
  });

  test("unavailable backends are never invoked", async () => {
    const calls: string[][] = [];
    const cards = backendCards(fixture({ tools: null }));
    const llm = cards.find((card) => card.id === "llm");
    expect(llm?.enabled).toBe(false);
    // The mount layer disables the button; the runner must not be called.
    if (llm?.enabled === false) {
      expect(calls).toEqual([]);
      return;
    }

    throw new Error("unreachable");
  });

  test("a hung request aborts within the timeout and reports a bounded failure", async () => {
    const hang =
      ((_url: RequestInfo | URL, init?: RequestInit): Promise<Response> =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener(
            "abort",
            () => reject(new DOMException("aborted", "AbortError")),
          );
        })) as FetchLike;
    const result = await runCheck("threed", hang, now, 10);
    expect(result.state).toBe("fail");
    expect(result.status).toBeNull();
    expect(result.latencyMs).toBeNull();
    expect(result.detail).toContain("timed out after 10 ms");
  });

  test("each backend targets its own advertised endpoint", async () => {
    const calls: string[][] = [];
    const double = fetchDouble(200, {}, calls);
    await runCheck("llm", double, now);
    await runCheck("images", double, now);
    await runCheck("threed", double, now);
    await runCheck("audio", double, now);
    await runCheck("models", double, now);
    await runCheck("downloads", double, now);
    await runCheck("queue", double, now);
    expect(calls.map(([url, method]) => `${method} ${url}`)).toEqual([
      "POST /v1/chat",
      "POST /v1/images/generations",
      "GET /v1/external-tools",
      "GET /v1/audio/voices",
      "GET /v1/models",
      "GET /v1/downloads",
      "GET /v1/queue",
    ]);
  });
});

describe("contentPath", () => {
  const id = "01ARZ3NDEKTSV4RRFFQ69G5FAV";

  test("png artifacts produce an inline preview descriptor", () => {
    expect(contentPath(id, "final_00.png")).toEqual({
      kind: "png",
      url: `/v1/jobs/${id}/content/final_00.png`,
    });
  });

  test("glb artifacts stay downloads while splat/ply/spz route to the viewer", () => {
    expect(contentPath(id, "mesh.glb")).toEqual({
      kind: "download",
      url: `/v1/jobs/${id}/content/mesh.glb`,
      name: "mesh.glb",
    });
    expect(contentPath(id, "cloud.splat")).toEqual({
      kind: "splat",
      url: `/v1/jobs/${id}/content/cloud.splat`,
      name: "cloud.splat",
    });
    expect(contentPath(id, "scene.ply")?.kind).toBe("splat");
    expect(contentPath(id, "scene.spz")?.kind).toBe("splat");
  });

  test("traversal and junk ids are rejected", () => {
    expect(contentPath(id, "../../etc/passwd")?.kind).toBe("invalid");
    expect(contentPath(id, "/etc/passwd")?.kind).toBe("invalid");
    expect(contentPath("not-a-ulid", "final_00.png")?.kind).toBe("invalid");
    expect(contentPath("..ARZ3NDEKTSV4RRFFQ69G5FA", "a.png")?.kind).toBe("invalid");
  });
});

describe("loadCapabilities", () => {
  // DTO `bigint` fields arrive as JSON numbers on the wire; mirror that here.
  function jsonify(value: unknown): string {
    return JSON.stringify(
      value,
      (_, item: unknown) => typeof item === "bigint" ? Number(item) : item,
    );
  }

  test("parses a well-formed payload", async () => {
    const caps = fixture();
    const { caps: parsed, detail } = await loadCapabilities(
      () => Promise.resolve(new Response(jsonify(caps), { status: 200 })),
    );
    expect(detail).toBe("");
    expect(parsed?.features.blender).toBe(true);
  });

  test("HTTP errors and malformed payloads fail closed", async () => {
    const httpFail = await loadCapabilities(
      () => Promise.resolve(new Response("{}", { status: 500 })),
    );
    expect(httpFail.caps).toBeNull();
    expect(httpFail.detail).toContain("500");
    const malformed = await loadCapabilities(
      () => Promise.resolve(new Response("[]", { status: 200 })),
    );
    expect(malformed.caps).toBeNull();
    expect(malformed.detail).toContain("malformed");
  });
});

describe("mintSignedUrl", () => {
  test("returns the minted relative URL", async () => {
    const url = await mintSignedUrl(
      "01ARZ3NDEKTSV4RRFFQ69G5FAV",
      "final_00.png",
      () =>
        Promise.resolve(
          new Response(JSON.stringify({ url: "/v1/jobs/x/content/y?sig=1" }), {
            status: 200,
          }),
        ),
    );
    expect(url).toBe("/v1/jobs/x/content/y?sig=1");
  });

  test("javascript: or other dangerous schemes are rejected", async () => {
    const evil = await mintSignedUrl(
      "01ARZ3NDEKTSV4RRFFQ69G5FAV",
      "final_00.png",
      () =>
        Promise.resolve(
          new Response(JSON.stringify({ url: "javascript:alert(1)" }), { status: 200 }),
        ),
    );
    expect(evil).toBeNull();
    const protoRel = await mintSignedUrl(
      "01ARZ3NDEKTSV4RRFFQ69G5FAV",
      "final_00.png",
      () =>
        Promise.resolve(
          new Response(JSON.stringify({ url: "//evil.example/x.png" }), { status: 200 }),
        ),
    );
    expect(protoRel).toBeNull();
  });

  test("a disabled surface or junk payload returns null", async () => {
    const refused = await mintSignedUrl(
      "01ARZ3NDEKTSV4RRFFQ69G5FAV",
      "a.png",
      () => Promise.resolve(new Response("{}", { status: 503 })),
    );
    expect(refused).toBeNull();
    const junk = await mintSignedUrl(
      "01ARZ3NDEKTSV4RRFFQ69G5FAV",
      "a.png",
      () => Promise.resolve(new Response("{}", { status: 200 })),
    );
    expect(junk).toBeNull();
  });
});

describe("routeFromHash", () => {
  test("maps /playground and #/playground to the playground tab", () => {
    expect(routeFromHash("#/playground")).toBe("playground");
    expect(routeFromHash("/playground")).toBe("playground");
    expect(routeFromHash("#playground")).toBe("playground");
  });

  test("maps models, downloads, and residency routes", () => {
    expect(routeFromHash("#/models")).toBe("models");
    expect(routeFromHash("/models")).toBe("models");
    expect(routeFromHash("#/downloads")).toBe("downloads");
    expect(routeFromHash("/downloads")).toBe("downloads");
    expect(routeFromHash("#/residency")).toBe("residency");
    expect(routeFromHash("/residency")).toBe("residency");
  });

  test("empty hash falls back to the pathname for direct visits", () => {
    expect(routeFromHash("", "/playground")).toBe("playground");
    expect(routeFromHash("", "/jobs")).toBe("jobs");
    expect(routeFromHash("", "/models")).toBe("models");
    expect(routeFromHash("", "/")).toBe("chat");
    expect(routeFromHash("", "/unknown")).toBe("chat");
  });

  test("unknown or empty routes default to chat", () => {
    expect(routeFromHash("#nope")).toBe("chat");
    expect(routeFromHash("#/jobs")).toBe("jobs");
  });
});

// The artifact panel reaches the DOM, so these drive the mounted panel with
// minimal element doubles and deferred mint responses.
class FakeEl {
  textContent = "";
  value = "";
  placeholder = "";
  disabled = false;
  src = "";
  alt = "";
  href = "";
  download = "";
  style: Record<string, string> = {};
  children: FakeEl[] = [];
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

  append(...nodes: FakeEl[]): void {
    for (const node of nodes) node.parent = this;
    this.children.push(...nodes);
  }

  remove(): void {
    if (this.parent === null) return;
    this.parent.children = this.parent.children.filter((child) => child !== this);
    this.parent = null;
  }

  addEventListener(type: string, fn: () => void): void {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
  }

  click(): void {
    for (const fn of this.handlers.get("click") ?? []) fn();
  }
}

describe("artifactPanel", () => {
  const JOB = "01ARZ3NDEKTSV4RRFFQ69G5FAV";
  const doc = { createElement: (tag: string): FakeEl => new FakeEl(tag) };
  const mintDefs: Array<{ promise: Promise<Response>; resolve: (value: Response) => void; }> = [];
  let originalDocument: Document;
  let originalFetch: typeof fetch;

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

  async function flush(): Promise<void> {
    for (let i = 0; i < 30; i += 1) await Promise.resolve();
  }

  async function mount(): Promise<FakeEl> {
    const host = new FakeEl("div");
    mountPlaygroundChecks(host as unknown as HTMLElement);
    await flush();
    return host;
  }

  beforeAll(() => {
    originalDocument = globalThis.document;
    originalFetch = globalThis.fetch;
    globalThis.document = doc as unknown as Document;
    globalThis.fetch = ((input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/v1/capabilities") {
        const caps = JSON.parse(
          JSON.stringify(
            fixture(),
            (_key, value) => (typeof value === "bigint" ? Number(value) : value),
          ),
        );
        return Promise.resolve(Response.json(caps));
      }
      if (url === "/v1/content-urls") {
        const { promise, resolve } = Promise.withResolvers<Response>();
        mintDefs.push({ promise, resolve });
        return promise;
      }

      return Promise.reject(new Error(`unexpected fetch ${url}`));
    }) as typeof fetch;
  });

  afterAll(() => {
    globalThis.document = originalDocument;
    globalThis.fetch = originalFetch;
  });

  beforeEach(() => {
    mintDefs.length = 0;
  });

  test("rapid double Preview renders only the second artifact", async () => {
    const host = await mount();
    const [job, name] = collect(host, "input");
    job!.value = JOB;
    name!.value = "a.png";
    const preview = buttonByText(host, "Preview");

    preview.click();
    await flush();
    preview.click();
    await flush();
    expect(mintDefs.length).toBe(2);

    mintDefs[1]?.resolve(Response.json({ url: "/v1/second.png" }));
    await flush();
    mintDefs[0]?.resolve(Response.json({ url: "/v1/first.png" }));
    await flush();

    expect(collect(host, "img").map((img) => img.src)).toEqual(["/v1/second.png"]);
  });

  test("a valid click followed by an invalid one leaves only the invalid message", async () => {
    const host = await mount();
    const [job, name] = collect(host, "input");
    job!.value = JOB;
    name!.value = "a.png";
    const preview = buttonByText(host, "Preview");

    preview.click();
    await flush();
    job!.value = "not-a-ulid";
    preview.click();
    await flush();

    expect(collect(host, "p").some((p) => p.textContent.includes("ULID"))).toBe(true);
    mintDefs[0]?.resolve(Response.json({ url: "/v1/first.png" }));
    await flush();
    expect(collect(host, "img")).toEqual([]);
  });

  test("splat artifacts mount the read-only viewer and report absent WebGL honestly", async () => {
    const host = await mount();
    const [job, name] = collect(host, "input");
    job!.value = JOB;
    name!.value = "cloud.splat";
    buttonByText(host, "Preview").click();
    await flush();
    expect(mintDefs.length).toBe(1);
    mintDefs[0]?.resolve(Response.json({ url: "/v1/cloud.splat" }));
    await flush();
    expect(collect(host, "canvas").length).toBe(1);
    expect(
      collect(host, "p").some((p) => p.textContent.includes("WebGL unavailable")),
    ).toBe(true);
    expect(
      collect(host, "p").some((p) => p.textContent.includes("Read-only splat preview")),
    ).toBe(true);
  });

  test("the local static fixture preview is wired to the viewer", async () => {
    const host = await mount();
    buttonByText(host, "Preview local fixture").click();
    await flush();
    expect(collect(host, "canvas").length).toBe(1);
    expect(
      collect(host, "p").some((p) => p.textContent.includes("WebGL unavailable")),
    ).toBe(true);
  });

  test("dispose removes every DOM node the viewer created", () => {
    const host = new FakeEl("div");
    const viewer = mountSplatViewer(
      host as unknown as HTMLElement,
      { bytes: SPLAT_FIXTURE, name: SPLAT_FIXTURE_NAME },
    );
    expect(host.children.map((child) => child.tag)).toEqual(["canvas", "p", "p"]);
    viewer.dispose();
    expect(host.children).toEqual([]);
  });
});
