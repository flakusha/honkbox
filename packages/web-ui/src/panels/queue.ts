import { el } from "../chat";
import type { QueueSnapshot } from "../gen/api-types";
import { httpJson, num } from "../util";
import { panelParts, row, showError } from "./common";
import type { Panel } from "./types";

/** Ledger summary line: slots, waiters and the advertised wait bound. */
export function queueSummary(snapshot: QueueSnapshot): string {
  return `gpu slots ${num(snapshot.gpu_slots ?? 0n)} · queued ${num(snapshot.queued ?? 0n)}`
    + ` · wait bound ${num(snapshot.queue_wait_secs ?? 0n)}s`;
}

/** One line per queued ticket, in queue order. */
export function queueLines(snapshot: QueueSnapshot): string[] {
  return snapshot.jobs.map((job) => {
    const id = job.id == null ? "unadmitted" : job.id;
    const model = job.model == null ? "" : ` · ${job.model}`;
    return `#${job.position ?? 0} ${job.kind ?? "unknown"}${model} · ${
      job.state ?? "unknown"
    } · ttl ${num(job.ttl_secs ?? 0n)}s · ${id}`;
  });
}

export const panel: Panel = {
  id: "queue",
  label: "Queue",
  mount(host: HTMLElement): void {
    const parts = panelParts(host, "Queue");
    void httpJson<QueueSnapshot>("/v1/queue")
      .then((snapshot) => {
        const lines = queueLines(snapshot);
        parts.status.textContent = queueSummary(snapshot);
        if (lines.length === 0) {
          parts.body.append(el("p", "queue empty"));
          return;
        }

        for (const line of lines) parts.body.append(row(line));
      })
      .catch((err: unknown) => showError(parts, err));
  },
};
