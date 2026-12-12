import { el } from "./chat";
import type {
  DownloadAccepted,
  DownloadKind,
  DownloadList,
  DownloadRequest,
  DownloadState,
  DownloadStatus,
} from "./gen/api-types";

import { errMessage, httpJson, humanBytes, jsonInit, num } from "./util";

// Panel handle so sibling panels (curated catalog rows) can kick the poll
// loop when they enqueue a pull.
export type DownloadsPanel = { nudge: () => void; };

const ACTIVE: ReadonlySet<DownloadStatus> = new Set(["queued", "running", "resuming"]);
const KINDS: DownloadKind[] = ["llm", "sd", "stt", "tts"];
const POLL_MS = 1000;

function progress(state: DownloadState): string {
  const done = num(state.bytes_done);
  if (state.bytes_total === null) return humanBytes(done);
  const total = num(state.bytes_total);
  const pct = total > 0 ? ` (${((done / total) * 100).toFixed(1)}%)` : "";
  return `${humanBytes(done)} / ${humanBytes(total)}${pct}`;
}

// Safe optional-field accessor: the server may expose enrichment fields
// (failure_class, verification_state, …) before gen/api-types.ts is
// regenerated, so they are read through a guarded record view instead of
// untyped property access. `tsc --noEmit` stays clean either way.
function optField(state: DownloadState, key: string): string | null {
  const value = (state as unknown as Record<string, unknown>)[key];
  return typeof value === "string" && value.length > 0 ? value : null;
}

// One-line enrichment summary for a download row (only present fields).
function enrichment(state: DownloadState): string | null {
  const parts = [
    optField(state, "failure_class"),
    optField(state, "verification_state"),
    optField(state, "refresh_outcome"),
    optField(state, "resumable_reason"),
    optField(state, "already_present_reason"),
  ]
    .filter((part) => part !== null);

  return parts.length === 0 ? null : parts.join(" · ");
}

// Active rows are reconciled in place by renderActive().

// Terminal downloads stay for history but collapse into one <details>.
function collapsed(done: DownloadState[]): HTMLElement | null {
  if (done.length === 0) return null;
  const details = el("details");
  details.append(el("summary", `${done.length} finished`));
  for (const state of done) {
    let line = `${state.id} ${state.state}${state.error === null ? "" : ` — ${state.error}`}`;
    const extra = enrichment(state);
    if (extra !== null) line += ` [${extra}]`;
    details.append(el("div", line));
  }

  return details;
}

export function mountDownloads(host: HTMLElement): DownloadsPanel {
  host.innerHTML = "";
  const status = el("p");
  const errorLine = el("p");
  errorLine.style.color = "#cf222e";
  const activeBox = el("div");
  const doneBox = el("div");

  const repo = el("input");
  repo.placeholder = "repo (owner/name)";
  repo.required = true;
  const file = el("input");
  file.placeholder = "file path in repo";
  file.required = true;
  const kind = el("select");
  for (const value of KINDS) {
    const option = el("option", value);
    option.value = value;
    kind.append(option);
  }

  const url = el("input");
  url.placeholder = "https://…";
  url.required = true;
  url.disabled = true;
  const urlMode = el("input");
  urlMode.type = "checkbox";
  const urlLabel = el("label");
  urlLabel.append(urlMode, " direct URL");
  urlMode.addEventListener("change", () => {
    repo.disabled = urlMode.checked;
    file.disabled = urlMode.checked;
    url.disabled = !urlMode.checked;
  });

  const submit = el("button", "Download");
  const form = el("form");
  form.append(repo, file, kind, url, urlLabel, submit);

  async function start(request: DownloadRequest): Promise<void> {
    errorLine.textContent = "";
    try {
      const accepted = await httpJson<DownloadAccepted>("/v1/downloads", jsonInit("POST", request));
      status.textContent = `${accepted.id} → ${accepted.state}`;
      nudge();
    } catch (err) {
      status.textContent = "";
      errorLine.textContent = `download rejected: ${errMessage(err)}`;
    }
  }

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const body: DownloadRequest = urlMode.checked
      ? { url: url.value.trim(), kind: kind.value as DownloadKind }
      : { repo: repo.value.trim(), file: file.value.trim(), kind: kind.value as DownloadKind };

    void start(body);
  });

  async function cancel(id: string): Promise<void> {
    try {
      const res = await fetch(`/v1/downloads/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) errorLine.textContent = `cancel ${id} → ${res.status}`;
    } catch (err) {
      errorLine.textContent = `cancel ${id}: ${errMessage(err)}`;
    }

    nudge();
  }

  const activeRows = new Map<string, { row: HTMLElement; text: Text; }>();
  const emptyActive = el("p", "no active downloads");
  activeBox.append(emptyActive);
  let doneSig = "";

  function renderActive(active: DownloadState[]): void {
    emptyActive.hidden = active.length > 0;
    const seen = new Set<string>();
    for (const state of active) {
      seen.add(state.id);
      let item = activeRows.get(state.id);
      if (item === undefined) {
        const row = el("div");
        const text = document.createTextNode("");
        const button = el("button", "Cancel");
        button.addEventListener("click", () => void cancel(state.id));
        row.append(el("strong", state.id), text, " ", button);
        activeBox.append(row);
        item = { row, text };
        activeRows.set(state.id, item);
      }

      const extra = enrichment(state);
      item.text.data = ` ${state.state} · ${progress(state)}`
        + (state.error === null ? "" : ` — ${state.error}`)
        + (extra === null ? "" : ` [${extra}]`);
    }

    for (const [id, item] of activeRows) {
      if (!seen.has(id)) {
        item.row.remove();
        activeRows.delete(id);
      }
    }
  }

  // One pass over GET /v1/downloads; true while a non-terminal row remains.
  async function pollOnce(): Promise<boolean> {
    let list: DownloadList;
    try {
      list = await httpJson<DownloadList>("/v1/downloads");
    } catch (err) {
      // Keep polling: one transient failure must not freeze the panel.
      errorLine.textContent = `downloads: ${errMessage(err)}`;
      return true;
    }

    errorLine.textContent = "";
    const active = list.downloads.filter((state) => ACTIVE.has(state.state));
    const done = list.downloads.filter((state) => !ACTIVE.has(state.state));
    renderActive(active);
    const sig = done.map((state) => `${state.id}:${state.state}:${state.error ?? ""}`).join("|");
    if (sig !== doneSig) {
      doneSig = sig;
      doneBox.innerHTML = "";
      const history = collapsed(done);
      if (history !== null) doneBox.append(history);
    }

    return active.length > 0;
  }

  // Poll every 1s while any download is non-terminal; idle otherwise.
  let polling = false;
  async function poll(): Promise<void> {
    if (polling) return;
    polling = true;
    try {
      for (;;) {
        if (!(await pollOnce())) break;
        await new Promise((resolve) => setTimeout(resolve, POLL_MS));
      }
    } finally {
      polling = false;
    }
  }

  function nudge(): void {
    void poll();
  }

  host.append(el("h2", "Downloads"), form, status, errorLine, activeBox, doneBox);
  nudge();
  return { nudge };
}
