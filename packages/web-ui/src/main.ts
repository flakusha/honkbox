import "./style.css";
import { createAppShell, resolveRoute } from "./app-shell";
import { mountCapabilities } from "./capabilities";
import { mountChat } from "./chat";
import { mountDocs, splitDocArg } from "./docs";
import type { DocsTab } from "./docs";
import { mountDownloads } from "./downloads";
import type { DownloadsPanel } from "./downloads";
import type { Version } from "./gen/api-types";
import { mountJobs } from "./jobs";
import { mountModels } from "./models";
import { PANELS } from "./panels";
import { mountPlayground } from "./playground";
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

// Bound on the version probe: a stalled /api/version must not keep the
// whole UI blank past a few seconds.
const VERSION_TIMEOUT_MS = 5_000;

function render(version: Version | null): void {
  const app = document.querySelector("#app");
  if (app === null) {
    return;
  }

  const status = version === null ? "unreachable" : `${version.name} ${version.version}`;
  const shell = createAppShell(`server: ${status}`);
  app.replaceChildren(shell.root);

  let downloadsPanel: DownloadsPanel | null = null;
  let docsTab: DocsTab | null = null;

  shell.register({ id: "chat", label: "Chat", mount: mountChat });
  shell.register({ id: "voice", label: "Voice", mount: mountVoice });
  shell.register({ id: "playground", label: "Playground", mount: mountPlayground });
  shell.register({ id: "review", label: "Review", mount: mountReview });
  shell.register({ id: "capabilities", label: "Capabilities", mount: mountCapabilities });
  shell.register({
    id: "downloads",
    label: "Downloads",
    mount: (host) => {
      downloadsPanel = mountDownloads(host);
    },
  });

  shell.register({
    id: "models",
    label: "Models",
    mount: (host) => mountModels(host, downloadsPanel ?? undefined),
  });

  shell.register({ id: "residency", label: "Residency", mount: mountResidency });
  shell.register({ id: "jobs", label: "Jobs", mount: mountJobs });
  shell.register({ id: "probe", label: "Probe", mount: mountProbe });
  shell.register({
    id: "docs",
    label: "Docs",
    mount: (host) => {
      docsTab = mountDocs(host);
    },
  });

  for (const panel of PANELS) {
    shell.register({ id: panel.id, label: panel.label, mount: panel.mount });
  }

  function route(): void {
    const target = resolveRoute(window.location.hash, window.location.pathname, shell.tabIds());
    shell.show(target.tab);
    if (target.tab === "docs" && target.arg !== "") {
      const path = splitDocArg(target.arg).path;
      if (docsTab?.selectedPath() !== path) {
        docsTab?.select(target.arg);
      }
    }
  }

  window.addEventListener("hashchange", route);
  route();
}

// The shell renders immediately; the version line fills in when the probe
// settles, so a hung /api/version cannot block the app.
render(null);
const versionTimeout = new Promise<null>((resolve) =>
  setTimeout(() => resolve(null), VERSION_TIMEOUT_MS)
);

void Promise.race([loadVersion(), versionTimeout]).then((version) => {
  if (version === null) return;
  const status = document.querySelector(".app-status");
  if (status !== null) status.textContent = `server: ${version.name} ${version.version}`;
});
