import { el } from "../chat";
import type { ScenarioDescriptor, ScenarioDescriptorList } from "../gen/api-types";
import { httpJson } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** One line per registered scenario: identity, blocks and verification state. */
export function scenarioLines(scenarios: ScenarioDescriptor[]): string[] {
  return scenarios.map((scenario) => {
    const blocks = (scenario.blocks ?? [])
      .map((block) => `${block.id ?? "?"}@${block.version ?? "?"}`)
      .join(", ");

    const available = scenario.availability == null
      ? ""
      : scenario.availability.available
      ? " · available"
      : " · unavailable";

    return `${scenario.id ?? "?"}@${scenario.version ?? "?"} · ${scenario.title ?? "?"} · ${
      scenario.verification?.state ?? "unknown"
    }`
      + `${available} · blocks: ${blocks}`;
  });
}

export const panel: Panel = {
  id: "scenarios",
  label: "Scenarios",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Scenarios");
    void httpJson<ScenarioDescriptorList>("/v1/scenarios")
      .then((list) => {
        const lines = scenarioLines(list.scenarios);
        parts.status.textContent = `${lines.length} scenarios · schema v${list.schema_version}`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no scenarios registered"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
