import { el } from "./chat";
import type { JobCancelResult, JobInfo, JobList } from "./gen/api-types";
import { errMessage, httpJson, num } from "./util";

const POLL_MS = 2000;

export function jobLine(job: JobInfo): string {
  const model = job.model === null ? "" : ` · model ${job.model}`;
  const artifacts = job.artifacts === null ? "" : ` · ${job.artifacts.length} artifacts`;
  return `${job.id} · ${job.kind}${model} · ${new Date(num(job.started_at_ms)).toISOString()}`
    + ` · ${job.interruptible ? "interruptible" : "not interruptible"}${artifacts}`;
}

export function mountJobs(host: HTMLElement): void {
  host.innerHTML = "";
  const status = el("p", "polling…");
  const errorLine = el("p");
  errorLine.style.color = "#cf222e";
  const box = el("div");
  let notice = "";
  let cancelError = "";
  host.append(el("h2", "Jobs"), status, box, errorLine);

  const rows = new Map<string, { row: HTMLElement; text: Text; }>();
  const emptyLine = el("p", "no active jobs");
  box.append(emptyLine);

  function renderJobs(data: JobInfo[]): void {
    emptyLine.hidden = data.length > 0;
    const seen = new Set<string>();
    for (const job of data) {
      seen.add(job.id);
      let item = rows.get(job.id);
      if (item === undefined) {
        const row = el("div");
        const text = document.createTextNode("");
        const button = el("button", "Cancel");
        button.addEventListener("click", () => void cancel(job.id));
        row.append(text, " ", button);
        box.append(row);
        item = { row, text };
        rows.set(job.id, item);
      }

      item.text.data = jobLine(job);
    }

    for (const [id, item] of rows) {
      if (!seen.has(id)) {
        item.row.remove();
        rows.delete(id);
      }
    }
  }

  async function pollOnce(): Promise<void> {
    try {
      const list = await httpJson<JobList>("/v1/jobs");
      errorLine.textContent = cancelError;
      status.textContent = `${list.data.length} active job${list.data.length === 1 ? "" : "s"}`
        + `${notice === "" ? "" : ` · ${notice}`}`;

      renderJobs(list.data);
    } catch (err) {
      errorLine.textContent = `jobs: ${errMessage(err)}`;
    }
  }

  async function cancel(id: string): Promise<void> {
    try {
      const res = await httpJson<JobCancelResult>(
        `/v1/jobs/${encodeURIComponent(id)}/cancel`,
        { method: "POST" },
      );

      notice = res.cancelled
        ? `${id}: cancel requested`
        : `${id}: cancel was not requested`;

      cancelError = "";
    } catch (err) {
      cancelError = `cancel ${id}: ${errMessage(err)}`;
      errorLine.textContent = cancelError;
    }

    await pollOnce();
  }

  // Poll every 2s while the tab is visible; visibilitychange pauses/resumes.
  let timer: ReturnType<typeof setTimeout> | undefined;
  let running = false;
  const tick = (): void => {
    if (running || document.hidden) return;
    running = true;
    void pollOnce().finally(() => {
      running = false;
      if (!document.hidden) timer = setTimeout(tick, POLL_MS);
      else timer = undefined;
    });
  };

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    } else if (timer === undefined) {
      tick();
    }
  });

  tick();
}
