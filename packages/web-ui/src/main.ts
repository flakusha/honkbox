import { mountCapabilities } from "./capabilities";
import { mountChat } from "./chat";
import type { Version } from "./gen/api-types";
import { mountJobs } from "./jobs";
import { mountPlayground } from "./playground";
import { mountProbe } from "./probe";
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
  const chatBtn = document.createElement("button");
  chatBtn.textContent = "Chat";
  const voiceBtn = document.createElement("button");
  voiceBtn.textContent = "Voice";
  const playgroundBtn = document.createElement("button");
  playgroundBtn.textContent = "Playground";
  const reviewBtn = document.createElement("button");
  const capabilitiesBtn = document.createElement("button");
  capabilitiesBtn.textContent = "Capabilities";
  const jobsBtn = document.createElement("button");
  jobsBtn.textContent = "Jobs";
  const probeBtn = document.createElement("button");
  probeBtn.textContent = "Probe";
  reviewBtn.textContent = "Review";
  tabs.append(chatBtn, voiceBtn, playgroundBtn, reviewBtn, capabilitiesBtn, jobsBtn, probeBtn);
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

  chatBtn.addEventListener("click", () => show("chat", mountChat));
  voiceBtn.addEventListener("click", () => show("voice", mountVoice));
  playgroundBtn.addEventListener("click", () => show("playground", mountPlayground));
  reviewBtn.addEventListener("click", () => show("review", mountReview));
  capabilitiesBtn.addEventListener("click", () => show("capabilities", mountCapabilities));
  jobsBtn.addEventListener("click", () => show("jobs", mountJobs));
  probeBtn.addEventListener("click", () => show("probe", mountProbe));
  app.append(heading, para, nav, tabs, panel);
  show("chat", mountChat);
}

await loadVersion().then(render);
