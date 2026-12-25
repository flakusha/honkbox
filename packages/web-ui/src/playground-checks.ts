// Playground capability checks (FEAT-playground-frontend-demo-check):
// capability-driven cards + bounded smoke checks + artifact preview paths.
// Pure, DOM-free core exported for tests; mount helpers at the bottom.
import { el } from "./chat";
import type { Capabilities } from "./gen/api-types";
import { mountSplatViewer } from "./splat-viewer";
import { SPLAT_FIXTURE, SPLAT_FIXTURE_NAME } from "./splat-viewer-fixture";
import { errMessage, HttpError, jsonInit } from "./util";

export type BackendId = "llm" | "images" | "threed" | "audio" | "models" | "downloads" | "queue";
// Duck-typed fetch: tests inject doubles without the DOM lib preconnect
// baggage, callers pass the real fetch.
export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
export type Clock = () => number;
export type CheckState = "pass" | "fail" | "unavailable";

export type BackendCard = {
  id: BackendId;
  title: string;
  enabled: boolean;
  /** Truthful capability reason when disabled; surface facts when enabled. */
  reason: string;
  endpoints: string;
};

export type CheckResult = {
  id: BackendId;
  state: CheckState;
  status: number | null;
  latencyMs: number | null;
  detail: string;
};

export type ArtifactPreview =
  | { kind: "png"; url: string; }
  | { kind: "splat"; url: string; name: string; }
  | { kind: "download"; url: string; name: string; }
  | { kind: "invalid"; reason: string; };

const ULID = /^[0-9A-HJ-NP-TV-Z]{26}$/;
const SAFE_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

// Fail-closed derivation: a backend runs only when the capabilities
// document advertises the surface; otherwise the card names the missing
// flag and the runner refuses to fire a stubbed request.
/** Active LLM serving backend id from capabilities, when advertised. */
export function activeLlmBackend(caps: Capabilities | null): string | null {
  return caps?.determinism?.backends.find((entry) => entry.subsystem === "llm")?.backend_id
    ?? null;
}

export function backendCards(caps: Capabilities): BackendCard[] {
  // Ash serves /v1/chat but omits capabilities.tools (no tool calling) and
  // takes ~40-160 s/token: a 15 s smoke check would always time out and hold
  // the single GPU slot. Keep the check disabled with the truthful reason.
  const llm = activeLlmBackend(caps) === "ash-llm"
    ? {
      enabled: false,
      reason:
        "ash-llm active — no tool-calling, and the 15 s smoke check is shorter than Ash first-token latency; use the chat composer",
    }
    : caps.tools == null
    ? { enabled: false, reason: "capabilities.tools absent — chat routes not advertised" }
    : {
      enabled: true,
      reason: `chat routes advertised (tool_choice honored: ${
        caps.tools.tool_choice_honored.join(", ")
      })`,
    };

  const writes = caps.formats?.write?.length ?? 0;
  const images = writes > 0
    ? { enabled: true, reason: `image outputs advertised (${writes})` }
    : { enabled: false, reason: "capabilities.formats.write empty — no image output advertised" };

  const engines = [
    caps.features?.blender === true ? "blender" : null,
    caps.features?.openscad === true ? "openscad" : null,
  ].filter((name): name is string => name !== null);

  const threed = engines.length > 0
    ? { enabled: true, reason: `3D engines advertised: ${engines.join(", ")}` }
    : { enabled: false, reason: "features.blender and features.openscad both false" };

  const audio = caps.features?.audio_cpp;
  const audioCard = audio?.built !== true
    ? { enabled: false, reason: "features.audio_cpp.built false — audio.cpp not compiled in" }
    : {
      enabled: true,
      reason: `audio.cpp families: ${
        [...(audio.stt_families ?? []), ...(audio.tts_families ?? [])].join(", ")
        || "none listed"
      }`,
    };

  const server = caps.server != null
    ? { enabled: true, reason: "capabilities.server advertised (core endpoint)" }
    : { enabled: false, reason: "capabilities.server missing — server not advertised" };

  return [
    { id: "llm", title: "LLM chat", endpoints: "POST /v1/chat", ...llm },
    {
      id: "images",
      title: "Image generation",
      endpoints: "POST /v1/images/generations",
      ...images,
    },
    {
      id: "threed",
      title: "3D (Blender / OpenSCAD)",
      endpoints: "GET /v1/external-tools",
      ...threed,
    },
    { id: "audio", title: "Audio", endpoints: "GET /v1/audio/voices", ...audioCard },
    { id: "models", title: "Models catalog", endpoints: "GET /v1/models", ...server },
    { id: "downloads", title: "Downloads", endpoints: "GET /v1/downloads", ...server },
    { id: "queue", title: "Queue", endpoints: "GET /v1/queue", ...server },
  ];
}

/** Live bounded request per backend; measures elapsed wall time via `now`. */
export async function runCheck(
  id: BackendId,
  doFetch: FetchLike,
  now: Clock = () => performance.now(),
  timeoutMs = 15_000,
): Promise<CheckResult> {
  const base: CheckResult = { id, state: "fail", status: null, latencyMs: null, detail: "" };
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const [url, init] = requestFor(id);
    const start = now();
    const res = await doFetch(url, { ...init, signal: controller.signal });
    const latencyMs = now() - start;
    const body: unknown = await res.json().catch(() => null);
    return {
      ...base,
      state: res.ok ? "pass" : "fail",
      status: res.status,
      latencyMs,
      detail: res.ok ? `${url} answered ${res.status}` : describeFailure(res.status, body),
    };
  } catch (err: unknown) {
    return {
      ...base,
      detail: controller.signal.aborted
        ? `timed out after ${timeoutMs} ms`
        : err instanceof HttpError
        ? err.message
        : `network failure: ${errMessage(err)}`,
    };
  } finally {
    clearTimeout(timer);
  }
}

function requestFor(id: BackendId): [string, RequestInit] {
  switch (id) {
    case "llm":
      return [
        "/v1/chat",
        jsonInit("POST", {
          model: "playground-smoke",
          messages: [{ role: "user", content: "ping" }],
          max_tokens: 1,
        }),
      ];
    case "images":
      return [
        "/v1/images/generations",
        jsonInit("POST", {
          model: "playground-smoke",
          prompt: "smoke",
          size: "512x512",
          n: 1,
          response_format: "b64_json",
        }),
      ];
    case "threed":
      return ["/v1/external-tools", {}];
    case "audio":
      return ["/v1/audio/voices", {}];
    case "models":
      return ["/v1/models", {}];
    case "downloads":
      return ["/v1/downloads", {}];
    case "queue":
      return ["/v1/queue", {}];
  }
}

function errorMessage(body: unknown): string | null {
  if (typeof body !== "object" || body === null || !("error" in body)) return null;
  const error: unknown = body.error;
  if (typeof error !== "object" || error === null || !("message" in error)) return null;
  const message: unknown = error.message;
  return typeof message === "string" ? message : null;
}

function describeFailure(status: number, body: unknown): string {
  const message = errorMessage(body);
  return message === null ? `HTTP ${status}` : `HTTP ${status}: ${message}`;
}

/** Safe `/v1/jobs/{id}/content/{name}` path; rejects traversal and junk ids. */
export function contentPath(jobId: string, name: string): ArtifactPreview {
  if (!ULID.test(jobId)) return { kind: "invalid", reason: "job id is not a 26-char ULID" };
  if (!SAFE_NAME.test(name) || name.includes("..") || name.endsWith(".")) {
    return { kind: "invalid", reason: "unsafe artifact name" };
  }

  const url = `/v1/jobs/${jobId}/content/${name}`;
  const lower = name.toLowerCase();
  if (lower.endsWith(".png")) return { kind: "png", url };
  if (lower.endsWith(".splat") || lower.endsWith(".ply") || lower.endsWith(".spz")) {
    return { kind: "splat", url, name };
  }

  return { kind: "download", url, name };
}

/** Only same-origin-relative or http(s) URLs may reach the DOM (no javascript:/data:). */
export function safeUrl(url: string): string | null {
  if (url.startsWith("/") && !url.startsWith("//")) return url;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? url : null;
  } catch {
    return null;
  }
}

/** Mint a short-lived signed URL when the server advertises signed_urls. */
export async function mintSignedUrl(
  jobId: string,
  name: string,
  doFetch: FetchLike,
): Promise<string | null> {
  try {
    const res = await doFetch(
      "/v1/content-urls",
      jsonInit("POST", { job_id: jobId, content_name: name }),
    );

    if (!res.ok) return null;
    const body: unknown = await res.json();
    if (typeof body !== "object" || body === null || !("url" in body)) return null;
    const url: unknown = body.url;
    return typeof url === "string" ? safeUrl(url) : null;
  } catch {
    return null;
  }
}

export async function loadCapabilities(
  doFetch: FetchLike,
): Promise<{ caps: Capabilities | null; detail: string; }> {
  try {
    const res = await doFetch("/v1/capabilities", {});
    if (!res.ok) return { caps: null, detail: `HTTP ${res.status} from /v1/capabilities` };
    const body: unknown = await res.json();
    if (typeof body !== "object" || body === null || !("features" in body)) {
      return { caps: null, detail: "/v1/capabilities payload malformed" };
    }

    return { caps: body as Capabilities, detail: "" };
  } catch (err: unknown) {
    return { caps: null, detail: errMessage(err) };
  }
}

/**
 * `#/playground` / `/playground` → tab name. Falls back to the pathname
 * when no hash is set (direct `/playground` visit); unknown → chat.
 */
export function routeFromHash(hash: string, pathname = ""): string {
  const path = (hash || pathname).replace(/^#/, "").replace(/^\//, "");
  const known = [
    "chat",
    "voice",
    "playground",
    "review",
    "capabilities",
    "models",
    "downloads",
    "residency",
    "jobs",
    "probe",
  ];

  return known.includes(path) ? path : "chat";
}

export function mountPlaygroundChecks(host: HTMLElement): void {
  host.innerHTML = "";
  const note = el(
    "p",
    "honkbox is an inference provider — model licensing is the operator's responsibility.",
  );

  note.style.fontStyle = "italic";
  const status = el("p", "loading capabilities…");
  const cards = el("div");
  host.append(el("h2", "Backend checks"), note, status, cards);
  loadCapabilities(fetch).then(({ caps, detail }) => {
    if (caps === null) {
      status.textContent = `capabilities unavailable — ${detail}`;
      return;
    }

    status.textContent = "";
    for (const card of backendCards(caps)) cards.append(cardRow(card));
    host.append(el("h3", "Artifact preview"), artifactPanel(caps));
  });
}

function cardRow(card: BackendCard): HTMLElement {
  const row = el("div");
  const run = el("button", card.enabled ? "Run check" : "Unavailable");
  run.disabled = !card.enabled;
  const line = el("span", ` ${card.title} — ${card.endpoints} · ${card.reason}`);
  row.append(run, line);
  if (!card.enabled) line.style.color = "#cf222e";
  run.addEventListener("click", () => {
    run.disabled = true;
    run.textContent = "running…";
    void runCheck(card.id, fetch).then((result) => {
      run.textContent = `${result.state} ${result.status ?? "—"} · ${
        result.latencyMs === null ? "—" : Math.round(result.latencyMs)
      } ms — ${result.detail}`;

      run.disabled = !card.enabled;
      line.style.color = result.state === "pass" ? "#1a7f37" : "#cf222e";
    });
  });

  return row;
}

function artifactPanel(caps: Capabilities): HTMLElement {
  const signedEnabled = caps.signed_urls?.enabled === true;
  const job = el("input");
  job.placeholder = "job id (ULID)";
  const name = el("input");
  name.placeholder = "artifact name (final_00.png, mesh.glb, cloud.splat)";
  const out = el("div");
  const show = el("button", "Preview");
  const fixture = el("button", "Preview local fixture");
  let previewSeq = 0;
  fixture.addEventListener("click", () => {
    previewSeq += 1;
    out.innerHTML = "";
    void mountSplatViewer(
      out,
      { bytes: SPLAT_FIXTURE, name: SPLAT_FIXTURE_NAME },
      fetch,
    ).load();
  });

  show.addEventListener("click", () => {
    const seq = ++previewSeq;
    const preview = contentPath(job.value.trim(), name.value.trim());
    out.innerHTML = "";
    if (preview.kind === "invalid") {
      const bad = el("p", preview.reason);
      bad.style.color = "#cf222e";
      out.append(bad);
      return;
    }

    const { jobId, artifact } = { jobId: job.value.trim(), artifact: name.value.trim() };
    void (async () => {
      const minted = signedEnabled ? await mintSignedUrl(jobId, artifact, fetch) : null;
      // A newer click superseded this one while the mint was in flight.
      if (seq !== previewSeq) return;
      const url = minted ?? preview.url;
      if (preview.kind === "splat") {
        void mountSplatViewer(out, { url, name: preview.name }, fetch).load();
      } else if (preview.kind === "png") {
        const img = el("img");
        img.src = url;
        img.alt = artifact;
        out.append(img);
      } else {
        const link = el("a", `download ${preview.name}`);
        link.href = url;
        link.download = preview.name;
        out.append(el("p", `${preview.name}: safe download link (never executed inline)`), link);
      }
    })();
  });

  const ttl = caps.signed_urls?.ttl_secs;
  const hint = el(
    "p",
    signedEnabled
      ? `signed URLs enabled (ttl ${ttl} s)`
      : "signed URLs disabled — plain content URLs",
  );

  const wrap = el("div");
  wrap.append(job, name, show, fixture, hint, out);
  return wrap;
}
