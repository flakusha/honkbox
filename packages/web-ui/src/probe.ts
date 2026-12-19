import { el } from "./chat";
import {
  deadlineNoteText,
  DEFAULT_PROBE_TIMEOUT_MS,
  docTimeoutMessage,
  failureText,
  fileToDataUri,
  formatEvidence,
  insertDataUri,
  MAX_TIMEOUT_SECONDS,
  MIN_TIMEOUT_SECONDS,
  NOT_VIA_FETCH_NOTE,
  parseTimeoutMs,
  timeoutMessage,
} from "./probe-core";

import {
  bodyDescription,
  dataUriField,
  dataUriNote,
  type DocOutcome,
  extractRoutes,
  probeability,
  type ProbeRoute,
  readDocument,
  requiredFields,
  streamHint,
  streamRowNote,
} from "./probe-doc";

import { fetchDocument, probeRequest } from "./probe-http";

import { safeStorageGet, safeStorageSet } from "./util";

const DOC_URL = "/v1/openapi.json";

// The operator deadline choice, kept in seconds (what the input shows).
const TIMEOUT_KEY = "honkbox.probe.timeoutSeconds";

// Generic probe panel: the route rows come from the running server's own
// OpenAPI document, so no route table can drift here. The panel shows what
// was sent and what came back — the server's own words, never a rewritten
// summary.
export function mountProbe(host: HTMLElement): void {
  host.innerHTML = "";
  const status = el("p", "loading openapi document…");
  const errorLine = el("p");
  errorLine.style.color = "#cf222e";
  const routeList = el("div");
  routeList.style.maxHeight = "18rem";
  routeList.style.overflow = "auto";
  const hint = el("p");
  const bodyBox = el("textarea");
  bodyBox.rows = 6;
  bodyBox.style.width = "100%";
  bodyBox.value = "{}";
  const deadlineNote = el("p");

  const fileInput = el("input");
  fileInput.type = "file";
  const fileNote = el("p");
  // The deadline the operator sets, in seconds. It bounds the document fetch
  // and every probe request alike.
  const timeoutInput = el("input");
  timeoutInput.type = "number";
  timeoutInput.min = String(MIN_TIMEOUT_SECONDS);
  timeoutInput.max = String(MAX_TIMEOUT_SECONDS);
  timeoutInput.step = "1";
  const stored = safeStorageGet(TIMEOUT_KEY);
  timeoutInput.value = stored === null || stored === ""
    ? String(DEFAULT_PROBE_TIMEOUT_MS / 1000)
    : stored;

  const timeoutLabel = el("label", "timeout (s) ");
  timeoutLabel.append(timeoutInput);
  const send = el("button", "Send");
  // Cancel's enabled state is owned by run() (enabled while a request runs); no init here.
  const cancel = el("button", "Cancel");
  const refresh = el("button", "Refresh routes");
  const output = el("pre");
  host.append(
    el("h2", "Probe"),
    el("p", NOT_VIA_FETCH_NOTE),
    el(
      "p",
      "The browser sends no Authorization header: on a bearer-mode server every route answers 401.",
    ),
    status,
    errorLine,
    routeList,
    hint,
    bodyBox,
    deadlineNote,
    fileInput,
    fileNote,
    timeoutLabel,
    send,
    cancel,
    refresh,
    output,
  );

  let doc: unknown = null;
  let routes: ProbeRoute[] = [];
  const rows: HTMLButtonElement[] = [];
  let selected = -1;

  // One request at a time: the panel owns the controller, so Cancel stops the
  // wait and the buttons say what is running.
  let inflight: AbortController | null = null;

  async function run<T>(work: (signal: AbortSignal) => Promise<T>): Promise<T> {
    const controller = new AbortController();
    inflight = controller;
    send.disabled = true;
    refresh.disabled = true;
    cancel.disabled = false;

    try {
      return await work(controller.signal);
    } finally {
      inflight = null;
      send.disabled = false;
      refresh.disabled = false;
      cancel.disabled = true;
    }
  }

  // The deadline in force, in milliseconds: the operator input, clamped.
  function timeoutMs(): number {
    return parseTimeoutMs(timeoutInput.value);
  }

  function showRoute(index: number): void {
    const route = routes[index];
    if (route === undefined) return;

    selected = index;
    const fields = requiredFields(doc, route);
    const parts = [`${route.method} ${route.path}`];
    if (fields.length > 0) {
      parts.push(`required: ${fields.join(", ")}`);
    } else {
      // A multipart body is documented as prose, not as a schema.
      const described = bodyDescription(doc, route);
      parts.push(
        described === "" ? "no required body fields documented" : `documented body: ${described}`,
      );
    }

    const note = probeability(doc, route);
    if (note !== "") parts.push(note);
    const stream = streamHint(doc, route, timeoutMs());
    if (stream !== "") parts.push(stream);
    hint.textContent = parts.join(" · ");
    rows.forEach((row, rowIndex) => {
      row.style.fontWeight = rowIndex === index ? "bold" : "";
    });
  }

  function renderRoutes(): void {
    routeList.replaceChildren();
    rows.length = 0;
    routes.forEach((route, index) => {
      // A route that can answer with a stream is marked in the list too, so it
      // does not look like an ordinary probeable route.
      const notes = [probeability(doc, route), streamRowNote(doc, route)];
      const label = notes.filter((note) => note !== "").map((note) => ` — ${note}`).join("");
      const row = el("button", `${route.method} ${route.path}${label}`);
      row.style.display = "block";
      row.style.width = "100%";
      row.style.textAlign = "left";
      row.addEventListener("click", () => showRoute(index));
      routeList.append(row);
      rows.push(row);
    });

    if (routes.length > 0) showRoute(0);
  }

  // The document fetch and its parse, as one outcome: the panel never
  // sees a half-loaded document.
  async function fetchDoc(): Promise<DocOutcome> {
    try {
      const res = await run((signal) => fetchDocument(DOC_URL, timeoutMs(), signal));
      return readDocument(res.status, res.body);
    } catch (err) {
      const message = failureText(err, "openapi document fetch", docTimeoutMessage);

      return { kind: "error", message, body: "" };
    }
  }

  async function loadDoc(): Promise<void> {
    status.textContent = "loading openapi document…";
    errorLine.textContent = "";
    const outcome = await fetchDoc();
    if (outcome.kind === "error") {
      status.textContent = outcome.message;
      errorLine.textContent = outcome.body;
      routes = [];
      routeList.replaceChildren();
      return;
    }

    doc = outcome.doc;
    routes = extractRoutes(doc);
    status.textContent = `${routes.length} routes from ${DOC_URL}`;
    renderRoutes();
  }

  async function submit(): Promise<void> {
    const route = routes[selected];
    if (route === undefined) {
      errorLine.textContent = "pick a route first";
      return;
    }

    const note = probeability(doc, route);
    if (note !== "") {
      errorLine.textContent = note;
      return;
    }

    errorLine.textContent = "";
    const body = bodyBox.value;
    const sendsBody = route.method !== "GET" && route.method !== "HEAD";
    const init: RequestInit = { method: route.method };
    if (sendsBody) {
      init.headers = { "content-type": "application/json" };
      init.body = body;
    }

    try {
      const res = await run((signal) => probeRequest(route.path, init, timeoutMs(), signal));
      output.textContent = formatEvidence({
        method: route.method,
        path: route.path,
        requestBody: sendsBody ? body : "",
        status: res.status,
        contentType: res.contentType,
        body: res.body,
        bodyBytes: res.bodyBytes,
      }).join("\n");

      output.style.color = res.status < 400 ? "" : "#cf222e";
    } catch (err) {
      output.textContent = "";
      errorLine.textContent = failureText(
        err,
        `${route.method} ${route.path}`,
        (ms) => timeoutMessage(route.method, route.path, ms),
      );
    }
  }

  send.addEventListener("click", () => void submit());
  cancel.addEventListener("click", () => inflight?.abort());
  refresh.addEventListener("click", () => void loadDoc());
  // The note and the route hint always name the deadline in force.
  function showDeadline(): void {
    deadlineNote.textContent = deadlineNoteText(timeoutInput.value);
    if (selected >= 0) showRoute(selected);
  }

  timeoutInput.addEventListener("input", () => showDeadline());
  // On commit the operator's value is kept as typed and stored for the next
  // visit; the note names the deadline in force and says when the clamp
  // changed it.
  timeoutInput.addEventListener("change", () => {
    safeStorageSet(TIMEOUT_KEY, timeoutInput.value);
    showDeadline();
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file === undefined) return;
    const route = routes[selected];
    void fileToDataUri(file).then((uri) => {
      const at = bodyBox.selectionStart ?? bodyBox.value.length;
      const field = route === undefined ? null : dataUriField(doc, route);
      bodyBox.value = insertDataUri(bodyBox.value, uri, field, at);
      fileNote.textContent = dataUriNote(doc, route, uri.length);
    });
  });

  showDeadline();
  void loadDoc();
}
