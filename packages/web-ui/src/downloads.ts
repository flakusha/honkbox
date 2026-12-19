import { el } from "./chat";
import type {
  DownloadAccepted,
  DownloadKind,
  DownloadList,
  DownloadRequest,
  DownloadState,
  DownloadStatus,
} from "./gen/api-types";

import { errMessage, httpJson, humanBytes, jsonInit, num, openaiErrorMessage } from "./util";

// Panel handle so sibling panels (curated catalog rows) can kick the poll
// loop when they enqueue a pull.
export type DownloadsPanel = { nudge: () => void; };

const ACTIVE: ReadonlySet<DownloadStatus> = new Set(["queued", "running", "resuming"]);
const KINDS: DownloadKind[] = ["llm", "sd", "stt", "tts", "upscaler", "ocr"];
const POLL_MS = 1000;

function progress(state: DownloadState): string {
  const done = num(state.bytes_done);
  if (state.bytes_total === null) return humanBytes(done);
  const total = num(state.bytes_total);
  const pct = total > 0 ? ` (${((done / total) * 100).toFixed(1)}%)` : "";
  return `${humanBytes(done)} / ${humanBytes(total)}${pct}`;
}

// One-line enrichment summary for a download row (only present fields).
// The fields are typed optionals on DownloadState, so they are read
// directly: a renamed server enum surfaces in `tsc` instead of silently
// blanking the row.
function enrichment(state: DownloadState): string | null {
  const parts: string[] = [];
  for (
    const part of [
      state.failure_class,
      state.verification_state,
      state.refresh_outcome,
      state.resumable_reason,
      state.already_present_reason,
      state.auth_dropped,
    ]
  ) {
    if (typeof part === "string" && part.length > 0) parts.push(part);
  }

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
  kind.setAttribute("aria-label", "kind");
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

  // A failed cancel must survive the next successful poll (mirrors the
  // jobs.ts cancelError pattern), or it is wiped within a second.
  let cancelError = "";
  async function cancel(id: string): Promise<void> {
    try {
      const res = await fetch(`/v1/downloads/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) {
        const detail = openaiErrorMessage(await res.json().catch(() => null));
        cancelError = `cancel ${id} → ${res.status}${detail ? ` · ${detail}` : ""}`;
        errorLine.textContent = cancelError;
      } else {
        cancelError = "";
      }
    } catch (err) {
      cancelError = `cancel ${id}: ${errMessage(err)}`;
      errorLine.textContent = cancelError;
    }

    nudge();
  }

  const activeRows = new Map<string, { row: HTMLElement; text: Text; }>();
  const emptyActive = el("p", "no active downloads");
  activeBox.append(emptyActive);
  let doneSig = "";
  // Set on the first successful poll. Until then the loop must keep
  // retrying: an error before any snapshot proves nothing about idle state.
  let polledOk = false;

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
      // Keep polling while rows are live — one transient failure must not
      // freeze the panel. Before the first successful poll, keep retrying
      // too: the panel may have mounted on an unreachable server and must
      // recover when it comes up. Only an error AFTER a snapshot that
      // showed nothing active stops the loop (no retry spin on a dead
      // server with nothing in flight); a new download or a cancel nudges
      // the loop back to life from there.
      errorLine.textContent = `downloads: ${errMessage(err)}`;
      return !polledOk || activeRows.size > 0;
    }

    polledOk = true;
    errorLine.textContent = cancelError;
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
  // While the tab is hidden the loop parks (mirrors the jobs.ts pattern):
  // the visibilitychange handler nudges it back when the panel is visible
  // again.
  let polling = false;
  async function poll(): Promise<void> {
    if (polling) return;
    polling = true;
    try {
      for (;;) {
        if (document.hidden) return;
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

  document.addEventListener("visibilitychange", nudge);

  host.append(el("h2", "Downloads"), form, status, errorLine, activeBox, doneBox);
  nudge();
  return { nudge };
}
