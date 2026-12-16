import { el } from "../chat";
import type { ExternalTool, ExternalToolsCapability } from "../gen/api-types";
import { httpJson } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** One line per probed tool: identity, availability and what it proved. */
export function externalToolsLine(tool: ExternalTool): string {
  const flags = [
    tool.available
      ? "available"
      : `unavailable${tool.unavailable ? ` (${tool.unavailable})` : ""}`,
    tool.version == null ? "" : `version ${tool.version}`,
    (tool.capabilities ?? []).length === 0 ? "" : `caps ${tool.capabilities.join(", ")}`,
    (tool.devices ?? []).length === 0 ? "" : `devices ${tool.devices.join(", ")}`,
  ];

  return `${tool.id ?? "?"} · ${flags.filter((flag) => flag !== "").join(" · ")}`;
}

export const panel: Panel = {
  id: "external-tools",
  label: "External tools",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "External tools");
    void httpJson<ExternalToolsCapability>("/v1/external-tools")
      .then((caps) => {
        const lines = caps.tools.map(externalToolsLine);
        parts.status.textContent = `${lines.length} tools`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no external tools registered"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
