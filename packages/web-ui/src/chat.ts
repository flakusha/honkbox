// size-allow: 306
import type { ContentPart, OpenAiChatCompletion, OpenAiChunk } from "./gen/api-types";
import { openaiErrorMessage, safeStorageGet, safeStorageSet } from "./util";

export type Role = "user" | "assistant" | "system";
// One conversation message as the UI holds it: text plus optional image
// attachments (data: URIs, REQ-8 vision chat).
export type ChatMessage = { role: Role; content: string; images?: string[]; };
// Optional generation knobs mapped onto ChatRequest; omitted keys use the
// server default.
export type ChatParams = { max_tokens?: number; temperature?: number; };

const MODEL_KEY = "honkbox.chat.model";

function loadModel(): string {
  return safeStorageGet(MODEL_KEY) ?? "";
}

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  text = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  return node;
}

// One UI message → the wire ChatMessage: attachments ride as `image_url`
// content parts after the text part — the data:-URI shape the chat routes
// already parse (REQ-8); a message without images stays the plain string
// form.
function wireMessage(message: ChatMessage): {
  role: Role;
  content: string | ContentPart[];
} {
  const images = message.images ?? [];
  if (images.length === 0) {
    return { role: message.role, content: message.content };
  }

  return {
    role: message.role,
    content: [
      { type: "text", text: message.content },
      ...images.map((url) => ({ type: "image_url" as const, image_url: { url } })),
    ],
  };
}

function chatBody(
  model: string,
  messages: ChatMessage[],
  params: ChatParams,
): string {
  return JSON.stringify({ model, messages: messages.map(wireMessage), ...params });
}

async function postChat(
  model: string,
  messages: ChatMessage[],
  params: ChatParams = {},
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch("/v1/chat", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: chatBody(model, messages, params),
    signal,
  });

  if (!res.ok) {
    // The server answers errors in the OpenAI envelope: keep its message so
    // the user sees the named reason, not a bare status.
    const detail = openaiErrorMessage(await res.json().catch(() => null));
    throw new Error(detail ?? `chat ${res.status}`);
  }

  const body = (await res.json()) as { text: string; };
  return body.text;
}

// SSE line sentinel: the per-line handler returns this to end the stream
// early (the `[DONE]` frame).
const SSE_DONE = Symbol("sse-done");

// Reads `reader` to EOF (or until `onLine` returns `SSE_DONE`), feeding it
// each newline-stripped SSE line. On every exit — completion, `[DONE]`, a
// thrown error frame, or the caller's abort — the underlying stream is
// released instead of holding the response body until the peer closes it.
async function readSseLines(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  onLine: (line: string) => typeof SSE_DONE | undefined,
): Promise<void> {
  const decoder = new TextDecoder();
  let buf = "";
  let stop = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) {
        if (onLine(line.trim()) === SSE_DONE) {
          stop = true;
          break;
        }
      }

      if (stop) break;
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

// Streams SSE `data: {"token":"..."}` frames, `event: error` frames and
// `data: [DONE]`; throws if unusable so the caller falls back to POST /v1/chat.
export async function streamChat(
  model: string,
  messages: ChatMessage[],
  onToken: (token: string) => void,
  params: ChatParams = {},
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch("/v1/chat/stream", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: chatBody(model, messages, params),
    signal,
  });

  if (!res.ok || !res.body) {
    const detail = openaiErrorMessage(await res.json().catch(() => null));
    throw new Error(detail ?? `stream ${res.status}`);
  }

  let out = "";
  let done = false;
  let event = "message";
  await readSseLines(res.body.getReader(), (line) => {
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
      return undefined;
    }

    if (!line.startsWith("data:")) return undefined;
    const data = line.slice(5).trim();
    const name = event;
    event = "message";
    if (data === "[DONE]") {
      done = true;
      return SSE_DONE;
    }

    if (name === "error") throw new Error(data);
    let frame: unknown;
    try {
      frame = JSON.parse(data);
    } catch {
      // Skip keep-alive / partial frames.
      return undefined;
    }

    // A frame is a JSON object: null, arrays and scalars are not frames
    // and must not throw (RF-F9).
    if (typeof frame !== "object" || frame === null) return undefined;
    const obj = frame as { token?: string; error?: unknown; };
    if (typeof obj.token !== "string") {
      // The server's terminal error frame is a plain data: frame.
      if ("error" in obj) throw new Error(String(obj.error));
      return undefined;
    }

    out += obj.token;
    onToken(obj.token);
    return undefined;
  });

  // `[DONE]` ends the turn with whatever arrived, even nothing; a stream
  // that closed without it produced no turn at all.
  if (done) return out;
  if (!out) throw new Error("empty stream");
  return out;
}

async function postChatOpenAI(
  model: string,
  messages: ChatMessage[],
  params: ChatParams = {},
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model, messages: messages.map(wireMessage), ...params }),
    signal,
  });

  if (!res.ok) {
    const message = openaiErrorMessage(await res.json().catch(() => null))
      ?? `completions ${res.status}`;

    throw new Error(message);
  }

  const body = (await res.json()) as OpenAiChatCompletion;
  const text = body.choices[0]?.message.content ?? "";
  if (!text) throw new Error("empty completion");
  return text;
}

// Streams OpenAI `chat.completion.chunk` SSE frames plus the final
// `data: [DONE]`; throws if unusable so the caller falls back to the
// non-streaming JSON path above.
async function streamChatOpenAI(
  model: string,
  messages: ChatMessage[],
  onToken: (token: string) => void,
  params: ChatParams = {},
  signal?: AbortSignal,
): Promise<string> {
  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model, messages: messages.map(wireMessage), stream: true, ...params }),
    signal,
  });

  if (!res.ok || !res.body) {
    const message = openaiErrorMessage(await res.json().catch(() => null))
      ?? `stream ${res.status}`;

    throw new Error(message);
  }

  let out = "";
  await readSseLines(res.body.getReader(), (line) => {
    if (!line.startsWith("data:")) return undefined;
    const data = line.slice(5).trim();
    if (data === "[DONE]") return SSE_DONE;
    try {
      const chunk = JSON.parse(data) as OpenAiChunk;
      const piece = chunk.choices[0]?.delta.content;
      if (piece) {
        out += piece;
        onToken(piece);
      }
    } catch {
      // Skip keep-alive / partial frames.
    }

    return undefined;
  });

  if (!out) throw new Error("empty stream");
  return out;
}

// A turn the operator cancelled: keep whatever arrived, mark the turn
// cancelled, and never re-run anything over the aborted signal. Returns
// true when the signal was aborted and the turn was handled.
function renderCancelled(
  signal: AbortSignal,
  streamed: boolean,
  partial: string,
  reply: HTMLElement,
  history: ChatMessage[],
): boolean {
  if (!signal.aborted) return false;

  if (streamed) {
    history.push({ role: "assistant", content: partial });
    reply.textContent = `assistant: ${partial}`;
    const note = el("span", " cancelled");
    note.style.fontStyle = "italic";
    reply.append(note);

    return true;
  }

  // No token ever arrived: an empty "assistant: " line would read as a
  // blank turn, so a single italic note stands in for the whole reply.
  reply.textContent = "cancelled before any output";
  reply.style.fontStyle = "italic";

  return true;
}

// A failed turn: with partial output the error replaces what the user is
// already reading (never re-run the whole generation over it); with no
// output yet, fall back to the non-streaming endpoint once.
function recoverFailure(
  err: unknown,
  streamed: boolean,
  fail: (err: unknown) => void,
  post: () => Promise<string>,
  finish: (final: string) => void,
): void {
  if (streamed) {
    fail(err);
    return;
  }

  post().then(finish).catch(fail);
}

export type ChatControls = {
  // Model id for ChatRequest.model; "" = server default.
  getModel: () => string;
  // Generation knobs for ChatRequest; omit to use server defaults.
  getParams?: () => ChatParams;
  // Route through POST /v1/chat/completions (OpenAI shape, stream:true)
  // instead of the native /v1/chat endpoints; default stays native. The
  // OpenAI route requires a non-empty model (server 400s otherwise).
  useOpenAI?: () => boolean;
  // True when the active model is vision-capable (catalog
  // `capabilities.vision`): shows the image-attach affordance (REQ-8).
  // Absent/false hides it — the composer never offers images it cannot
  // attribute to a vision-capable model.
  supportsVision?: () => boolean;
};

// Handle to a mounted chat surface; lets callers react to state the
// composer cannot observe (e.g. a model switch).
export type ChatCoreHandle = {
  // Re-evaluate the image-attach affordance visibility; call when the
  // active model changes.
  refreshAttach: () => void;
};

// Shared chat surface: message list + send form with SSE token streaming and
// a POST /v1/chat fallback. Callers own the host and any controls appended
// before it.
export function mountChatCore(host: HTMLElement, controls: ChatControls): ChatCoreHandle {
  const list = el("div");
  const form = el("form");
  // Image attach (REQ-8 vision chat): the file picker and drag-drop feed
  // the pending list; each image renders as a removable thumbnail chip.
  // The whole affordance stays hidden unless the active model is
  // vision-capable — the composer never offers images it cannot send.
  const attach = el("button", "Attach image");
  attach.type = "button";
  const fileInput = el("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.multiple = true;
  fileInput.hidden = true;
  const chips = el("div");
  const pendingImages: string[] = [];

  function renderChips(): void {
    chips.innerHTML = "";
    pendingImages.forEach((url, index) => {
      const chip = el("span");
      const thumb = el("img");
      thumb.src = url;
      thumb.alt = "attached image";
      thumb.style.maxWidth = "48px";
      thumb.style.maxHeight = "48px";
      thumb.style.verticalAlign = "middle";
      const remove = el("button", "×");
      remove.type = "button";
      remove.setAttribute("aria-label", "remove attached image");
      remove.addEventListener("click", () => {
        pendingImages.splice(index, 1);
        renderChips();
      });

      chip.append(thumb, remove);
      chips.append(chip);
    });
  }

  function addImageFiles(files: FileList | null): void {
    if (!files) return;
    for (let i = 0; i < files.length; i += 1) {
      const file = files.item(i);
      if (file === null || !file.type.startsWith("image/")) continue;
      const reader = new FileReader();
      reader.addEventListener("load", () => {
        if (typeof reader.result === "string") {
          pendingImages.push(reader.result);
          renderChips();
        }
      });

      reader.readAsDataURL(file);
    }
  }

  attach.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    addImageFiles(fileInput.files);
    fileInput.value = "";
  });

  form.addEventListener("dragover", (ev) => {
    if (!attach.hidden) ev.preventDefault();
  });

  form.addEventListener("drop", (ev) => {
    if (attach.hidden) return;
    ev.preventDefault();
    addImageFiles(ev.dataTransfer?.files ?? null);
  });

  function refreshAttach(): void {
    attach.hidden = controls.supportsVision?.() !== true;
  }

  refreshAttach();

  const input = el("input");
  input.placeholder = "message";
  const send = el("button", "Send");
  // Cancel: enabled only while a turn is in flight; aborts the turn's
  // fetch/stream so a stalled server cannot lock the composer forever.
  const cancel = el("button", "Cancel");
  cancel.type = "button";
  cancel.disabled = true;
  form.append(chips, attach, input, send, cancel);
  host.append(list, form);

  const history: ChatMessage[] = [];
  // One turn at a time: a second submit must not start a second generation
  // over the same history.
  let inFlight = false;
  // The in-flight turn's controller; null when idle.
  let controller: AbortController | null = null;
  cancel.addEventListener("click", () => controller?.abort());
  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    if (inFlight) return;
    const text = input.value.trim();
    const images = [...pendingImages];
    // Text alone or images alone ("describe this") — never both empty.
    if (!text && images.length === 0) return;
    input.value = "";
    pendingImages.length = 0;
    renderChips();
    const model = controls.getModel();
    const params = controls.getParams?.() ?? {};
    const message: ChatMessage = { role: "user", content: text };
    if (images.length > 0) message.images = images;
    history.push(message);
    list.append(el("p", `you: ${"[image] ".repeat(images.length)}${text}`));
    // Slow backends (ash-llm ~40-160 s/token) have no first token for
    // minutes; show a visible in-flight placeholder until one arrives.
    const reply = el("p", "assistant: generating…");
    list.append(reply);
    // Partial output is tracked by a flag, not by the rendered text: the
    // guard below must not depend on the assistant label (RF-F9).
    let streamed = false;
    let partial = "";
    const append = (token: string): void => {
      if (!streamed) reply.textContent = "assistant: ";
      streamed = true;
      partial += token;
      reply.textContent += token;
    };

    const finish = (final: string): void => {
      history.push({ role: "assistant", content: final });
      reply.textContent = `assistant: ${final}`;
    };

    const openai = controls.useOpenAI?.() === true;
    const stream = openai ? streamChatOpenAI : streamChat;
    const post = openai ? postChatOpenAI : postChat;
    const fail = (err: unknown): void => {
      reply.textContent = `error: ${err instanceof Error ? err.message : err}`;
    };

    inFlight = true;
    send.disabled = true;
    cancel.disabled = false;
    controller = new AbortController();
    const signal = controller.signal;
    const release = (): void => {
      inFlight = false;
      send.disabled = false;
      cancel.disabled = true;
      controller = null;
    };

    stream(model, history, append, params, signal)
      .then(finish)
      .catch((err: unknown) => {
        if (renderCancelled(signal, streamed, partial, reply, history)) return;
        recoverFailure(err, streamed, fail, () => post(model, history, params, signal), finish);
      })
      .finally(release);
  });

  return { refreshAttach };
}

export function mountChat(host: HTMLElement): void {
  host.innerHTML = "";
  const slug = el("input");
  slug.placeholder = "model slug";
  slug.value = loadModel();
  slug.addEventListener("change", () => safeStorageSet(MODEL_KEY, slug.value));
  const core = el("div");
  host.append(slug, core);
  mountChatCore(core, {
    getModel: () => {
      safeStorageSet(MODEL_KEY, slug.value);
      return slug.value;
    },
  });
}
