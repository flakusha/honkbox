import { mountCapabilities } from "./capabilities";
import { mountChat } from "./chat";
import { mountDownloads } from "./downloads";
import type { DownloadsPanel } from "./downloads";
import type { Version } from "./gen/api-types";
import { mountJobs } from "./jobs";
import { mountModels } from "./models";
import { mountPlayground } from "./playground";
import { routeFromHash } from "./playground-checks";
import { mountProbe } from "./probe";
import { mountResidency } from "./residency";
import { mountReview } from "./review";
import { mountVoice } from "./voice";

function isVersion(value: unknown): value is Version {
  if (typeof value !== "object" || value === null) {
    return false;
  }

  const record = value as Record<string, unknown>;
  return typeof record["name"] === "string" && typeof record["version"] === "string";
}

async function loadVersion(): Promise<Version | null> {
  try {
    const response = await fetch("/api/version");
    if (!response.ok) {
      return null;
    }

    const body: unknown = await response.json();
    return isVersion(body) ? body : null;
  } catch {
    return null;
  }
}

function render(version: Version | null): void {
  const app = document.querySelector("#app");
  if (app === null) {
    return;
  }

  const status = version === null ? "unreachable" : `${version.name} ${version.version}`;
  app.innerHTML = "";
  const heading = document.createElement("h1");
  heading.textContent = "honkbox";
  const para = document.createElement("p");
  para.textContent = `server: ${status}`;
  const nav = document.createElement("nav");
  const health = document.createElement("a");
  health.href = "/health";
  health.textContent = "health";
  const openapi = document.createElement("a");
  openapi.href = "/v1/openapi.json";
  openapi.textContent = "openapi";
  nav.append(health, " · ", openapi);
  const tabs = document.createElement("div");
  const panel = document.createElement("div");
  const surfaces = new Map<string, HTMLElement>();
  // Mount each surface once: tab switches reuse its host so poll loops and
  // document listeners are not duplicated on every click.
  function show(name: string, mount: (host: HTMLElement) => void): void {
    let surface = surfaces.get(name);
    if (surface === undefined) {
      surface = document.createElement("div");
      mount(surface);
      surfaces.set(name, surface);
    }

    panel.replaceChildren(surface);
  }

  // Tab buttons + `/name` / `#/name` hash routing select the same surface:
  // buttons record the route so a reload lands back on the same tab, and a
  // hand-entered `/playground` URL selects Playground on first paint.
  const routes = new Map<string, () => void>();
  function tab(name: string, text: string, mount: (host: HTMLElement) => void): void {
    const button = document.createElement("button");
    button.textContent = text;
    const route = (): void => {
      history.replaceState(null, "", `#${name}`);
      show(name, mount);
    };

    button.addEventListener("click", route);
    routes.set(name, route);
    tabs.append(button);
  }

  tab("chat", "Chat", mountChat);
  tab("voice", "Voice", mountVoice);
  tab("playground", "Playground", mountPlayground);
  tab("review", "Review", mountReview);
  tab("capabilities", "Capabilities", mountCapabilities);
  let downloadsPanel: DownloadsPanel | null = null;
  tab("downloads", "Downloads", (host) => {
    downloadsPanel = mountDownloads(host);
  });
  tab("models", "Models", (host) => mountModels(host, downloadsPanel ?? undefined));
  tab("residency", "Residency", mountResidency);
  tab("jobs", "Jobs", mountJobs);
  tab("probe", "Probe", mountProbe);
  window.addEventListener(
    "hashchange",
    () => routes.get(routeFromHash(window.location.hash, window.location.pathname))?.(),
  );

  app.append(heading, para, nav, tabs, panel);
  routes.get(routeFromHash(window.location.hash, window.location.pathname))?.();
}

await loadVersion().then(render);
