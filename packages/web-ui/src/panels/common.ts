import { el } from "../chat";
import { errMessage } from "../util";

/** Shared DOM scaffolding for a panel: heading, loading line, error line, body. */
export type PanelParts = {
  status: HTMLParagraphElement;
  error: HTMLParagraphElement;
  body: HTMLDivElement;
};

export function panelParts(host: HTMLElement, title: string): PanelParts {
  host.innerHTML = "";
  const status = el("p", "loading…");
  const error = el("p");
  error.style.color = "#cf222e";
  const body = el("div");
  host.append(el("h2", title), status, error, body);
  return { status, error, body };
}

/** Report a failed fetch; the server's named reason rides in the message. */
export function showError(parts: PanelParts, err: unknown): void {
  parts.status.textContent = "unavailable";
  parts.error.textContent = errMessage(err);
}

/** One text row; `text` is always plain text, never markup. */
export function row(text: string): HTMLDivElement {
  return el("div", text);
}
