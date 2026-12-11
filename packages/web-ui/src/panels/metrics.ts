import { el } from "../chat";
import { HttpError } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

export type MetricSample = { name: string; labels: string; value: number; };

/** Parse a Prometheus text exposition into flat samples (comments ignored). */
export function parseMetrics(text: string): MetricSample[] {
  const out: MetricSample[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (line === "" || line.startsWith("#")) continue;

    const space = line.indexOf(" ");
    if (space < 0) continue;

    const head = line.slice(0, space);
    const first = line.slice(space + 1).trim().split(" ")[0];
    if (first === undefined || first === "") continue;

    const value = Number(first);
    if (!Number.isFinite(value)) continue;

    const brace = head.indexOf("{");
    out.push({
      name: brace < 0 ? head : head.slice(0, brace),
      labels: brace < 0 ? "" : head.slice(brace + 1, head.length - 1),
      value,
    });
  }

  return out;
}

export const panel: Panel = {
  id: "metrics",
  label: "Metrics",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Metrics");
    void fetch("/metrics")
      .then(async (res) => {
        if (!res.ok) throw new HttpError(res.status, "/metrics", "GET");
        return await res.text();
      })
      .then((text) => {
        const samples = parseMetrics(text);
        parts.status.textContent = `${samples.length} samples`;
        if (samples.length === 0) {
          parts.body.append(el("p", "no metrics exposed"));
          return;
        }

        for (const sample of samples) {
          const labels = sample.labels === "" ? "" : `{${sample.labels}}`;
          parts.body.append(row(`${sample.name}${labels} ${sample.value}`));
        }
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
