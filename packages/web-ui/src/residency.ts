import { el } from "./chat";
import type { MemoryInfo, ResidentModel, UnloadResult } from "./gen/api-types";
import { errMessage, httpJson, num } from "./util";

const POLL_MS = 2000;

function ttlLabel(seconds: number): string {
  if (seconds <= 0) return "expired";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m${Math.round(seconds % 60)}s`;
  return `${Math.floor(seconds / 3600)}h${Math.round((seconds % 3600) / 60)}m`;
}

function residentText(entry: ResidentModel): string {
  const flags: string[] = [];
  if (entry.pinned) flags.push("pinned");
  if (entry.in_use) flags.push("in_use");
  const ttl = entry.expires_at == null
    ? "no ttl"
    : ttlLabel(num(entry.expires_at) - Date.now() / 1000);

  return `${entry.alias ?? entry.slug}${entry.alias == null ? "" : ` (${entry.slug})`}`
    + `${flags.length === 0 ? "" : ` [${flags.join(", ")}]`}`
    + ` · ttl ${ttl} · loaded ${new Date(num(entry.loaded_at) * 1000).toLocaleString()}`;
}

export function mountResidency(host: HTMLElement): void {
  host.innerHTML = "";
  const status = el("p", "polling…");
  const errorLine = el("p");
  errorLine.style.color = "#cf222e";
  const box = el("div");
  let actionStatus = "";
  let actionError = "";
  host.append(el("h2", "Residency"), status, box, errorLine);

  const rows = new Map<string, { row: HTMLElement; text: Text; }>();
  const emptyLine = el("p", "nothing resident");
  box.append(emptyLine);

  function renderResident(entries: ResidentModel[]): void {
    emptyLine.hidden = entries.length > 0;
    const seen = new Set<string>();
    for (const entry of entries) {
      seen.add(entry.slug);
      let item = rows.get(entry.slug);
      if (item === undefined) {
        const row = el("div");
        const text = document.createTextNode("");
        const button = el("button", "Unload");
        button.addEventListener("click", () => void unload(entry.slug));
        row.append(text, " ", button);
        box.append(row);
        item = { row, text };
        rows.set(entry.slug, item);
      }

      item.text.data = residentText(entry);
    }

    for (const [slug, item] of rows) {
      if (!seen.has(slug)) {
        item.row.remove();
        rows.delete(slug);
      }
    }
  }

  async function pollOnce(): Promise<void> {
    try {
      const info = await httpJson<MemoryInfo>("/v1/memory");
      errorLine.textContent = actionError;
      status.textContent = `${actionStatus ? `${actionStatus} · ` : ""}`
        + `${info.resident.length} resident · capacity ${info.capacity.llm_max_loaded}`
        + ` · ttl ${info.capacity.llm_ttl_secs}s · gpu slot ${
          info.gpu.slot_busy ? "busy" : "free"
        }`;

      renderResident(info.resident);
    } catch (err) {
      errorLine.textContent = `memory: ${errMessage(err)}`;
    }
  }

  async function unload(slug: string): Promise<void> {
    try {
      const res = await httpJson<UnloadResult>(
        `/v1/models/${encodeURIComponent(slug)}/unload`,
        { method: "POST" },
      );

      actionStatus = `${res.slug}: ${res.reason}`;
      actionError = "";
    } catch (err) {
      actionError = `unload ${slug}: ${errMessage(err)}`;
      errorLine.textContent = actionError;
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
