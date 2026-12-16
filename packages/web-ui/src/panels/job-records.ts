import { el } from "../chat";
import type { GenerationRecord, GenerationRecordList } from "../gen/api-types";
import { httpJson, num } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** One line per recorded bundle: the inputs that produced it. */
export function recordLines(records: GenerationRecord[]): string[] {
  return records.map((record) => {
    const engine = record.engine_version == null ? "" : ` · engine ${record.engine_version}`;
    const determinism = record.determinism_profile == null
      ? ""
      : ` · ${record.determinism_profile}`;

    return `${record.id ?? "?"} · ${record.model_slug ?? "?"} · seed ${
      num(record.seed ?? 0n)
    }${engine}${determinism}`;
  });
}

export const panel: Panel = {
  id: "job-records",
  label: "Generation records",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Generation records");
    void httpJson<GenerationRecordList>("/v1/jobs/records")
      .then((list) => {
        const lines = recordLines(list.data);
        parts.status.textContent = `${lines.length} records${list.has_more ? " (more pages)" : ""}`;
        if (lines.length === 0) {
          parts.body.append(el("p", "no generation records"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
