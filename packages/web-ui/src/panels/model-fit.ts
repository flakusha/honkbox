import { el } from "../chat";
import type { MachineHardwareProfile, ModelFitCatalog, ModelFitReport } from "../gen/api-types";
import { httpJson, humanBytes } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** The machine the verdicts were computed against. */
export function profileLine(profile: MachineHardwareProfile): string {
  const vram = profile.vram_bytes == null
    ? "no vram budget"
    : `vram ${humanBytes(profile.vram_bytes)}`;

  const ram = profile.total_ram_bytes == null
    ? "ram unknown"
    : `ram ${humanBytes(profile.total_ram_bytes)}`;

  return `${profile.accelerator ?? "unknown"} · ${profile.cpu_arch ?? "?"} · ${
    profile.cpu_cores ?? "?"
  } cores`
    + ` · ${vram} · ${ram}${profile.unified_memory ? " · unified memory" : ""}`;
}

/** One line per model: the verdict band, the run mode and what it rests on. */
export function fitLines(reports: ModelFitReport[]): string[] {
  return reports.map((report) => {
    const budget = report.available_bytes == null
      ? ""
      : ` / ${humanBytes(report.available_bytes)}`;

    return `${report.slug ?? "?"} · ${report.fit_level ?? "unknown"} · ${
      report.run_mode ?? "unknown"
    } · ${report.confidence ?? "unknown"}`
      + ` · needs ${humanBytes(report.required_bytes ?? 0n)}${budget}`;
  });
}

export const panel: Panel = {
  id: "model-fit",
  label: "Model fit",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Model fit");
    void httpJson<ModelFitCatalog>("/v1/models/fit")
      .then((catalog) => {
        const lines = fitLines(catalog.models);
        parts.status.textContent = `${lines.length} models · ${profileLine(catalog.profile)}`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no catalog models to fit"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
