import { el } from "../chat";
import { HttpError } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

export type MetricSample = { name: string; labels: string; value: number; };

/** Find the closing `}` for the `{` at `open`, honouring quotes and backslash escapes; -1 if unbalanced. */
function closingBrace(line: string, open: number): number {
  let quoted = false;
  let escaped = false;
  for (let i = open + 1; i < line.length; i++) {
    const ch = line[i]!;
    if (escaped) {
      escaped = false;
    } else if (quoted && ch === "\\") {
      escaped = true;
    } else if (ch === "\"") {
      quoted = !quoted;
    } else if (ch === "}" && !quoted) {
      return i;
    }
  }

  return -1;
}

/** Parse a Prometheus text exposition into flat samples (comments ignored). */
export function parseMetrics(text: string): MetricSample[] {
  const out: MetricSample[] = [];
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (line === "" || line.startsWith("#")) continue;

    let name: string;
    let labels = "";
    let rest: string;
    const open = line.indexOf("{");
    const close = open < 0 ? -1 : closingBrace(line, open);
    if (open < 0) {
      const space = line.indexOf(" ");
      if (space < 0) continue;
      name = line.slice(0, space);
      rest = line.slice(space + 1);
    } else if (close < 0) {
      continue;
    } else {
      name = line.slice(0, open);
      labels = line.slice(open + 1, close);
      rest = line.slice(close + 1);
    }

    const first = rest.trim().split(" ")[0];
    if (first === undefined || first === "") continue;
    const value = Number(first);
    if (!Number.isFinite(value)) continue;

    out.push({ name, labels, value });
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
