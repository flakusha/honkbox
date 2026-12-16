import { el } from "../chat";
import type { RunningList, RunningModel } from "../gen/api-types";
import { httpJson, humanBytes, num } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** One line per resident model: identity, pin state and the byte budget. */
export function runningLines(models: RunningModel[]): string[] {
  return models.map((model) => {
    const ttl = model.ttl_secs == null ? "pinned" : `ttl ${num(model.ttl_secs)}s`;
    const weights = model.weights_bytes == null
      ? ""
      : ` · weights ${humanBytes(model.weights_bytes)}`;

    const kv = model.kv_bytes == null ? "" : ` · kv ${humanBytes(model.kv_bytes)}`;
    return `${model.model ?? "?"} · ${model.state ?? "unknown"} · ${ttl}${weights}${kv}`;
  });
}

export const panel: Panel = {
  id: "running",
  label: "Warm set",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Warm set");
    void httpJson<RunningList>("/running")
      .then((list) => {
        const lines = runningLines(list.running);
        parts.status.textContent = `${lines.length} resident`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no resident models"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
