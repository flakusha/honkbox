import { el } from "../chat";
import type { ManagedApp, ManagedAppList } from "../gen/api-types";
import { httpJson } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** One line per managed app: state, launch mode and the honest failure reason. */
export function appLines(apps: ManagedApp[]): string[] {
  return apps.map((app) => {
    const endpoint = app.endpoint == null ? "" : ` · ${app.endpoint}`;
    const version = app.version == null ? "" : ` · ${app.version}`;
    const error = app.error == null ? "" : ` · error: ${app.error}`;
    return `${app.id ?? "?"} · ${app.state ?? "unknown"} · ${app.launch ?? "unknown"} · ${
      app.resource_kind ?? "unknown"
    }${endpoint}${version}${error}`;
  });
}

export const panel: Panel = {
  id: "apps",
  label: "Managed apps",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Managed apps");
    void httpJson<ManagedAppList>("/v1/apps")
      .then((list) => {
        const lines = appLines(list.apps);
        parts.status.textContent = `${lines.length} apps`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no managed apps declared"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
