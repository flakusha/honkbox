import { el } from "./chat";
import type { Capabilities } from "./gen/api-types";
import { errMessage, httpJson } from "./util";

export type CapabilityLine = { text: string; disabled: boolean; };

// Flatten the generated document into readable rows. A false flag is a
// disabled route gate carrying the server reason it reports — the flag
// itself — never a broken link or a guessed success.
function walk(value: unknown, path: string, into: CapabilityLine[]): void {
  if (Array.isArray(value)) {
    if (value.every((item) => item === null || typeof item !== "object")) {
      into.push({
        text: `${path}: ${value.map(String).join(", ") || "(none)"}`,
        disabled: false,
      });

      return;
    }

    value.forEach((item, index) => walk(item, `${path}[${index}]`, into));
    return;
  }

  if (value === null) {
    into.push({ text: `${path}: not advertised by this server`, disabled: true });
    return;
  }

  if (typeof value === "object") {
    for (const [key, child] of Object.entries(value)) walk(child, `${path}.${key}`, into);
    return;
  }

  if (typeof value === "boolean") {
    into.push({
      text: value
        ? `${path}: enabled`
        : `${path}: disabled — server reports ${path} = false`,
      disabled: !value,
    });

    return;
  }

  into.push({ text: `${path}: ${String(value)}`, disabled: false });
}

export function capabilityLines(caps: Capabilities): CapabilityLine[] {
  const out: CapabilityLine[] = [{
    text: `${caps.server.name} ${caps.server.version} · api ${caps.api_version}`,
    disabled: false,
  }];

  // Walk every generated field: additive DTO keys must never be dropped by
  // a hand-maintained section list. The header already names identity/API.
  for (const [key, value] of Object.entries(caps)) {
    if (key === "api_version" || key === "server") continue;
    out.push({ text: key, disabled: false });
    walk(value, key, out);
  }

  return out;
}

export function mountCapabilities(host: HTMLElement): void {
  host.innerHTML = "";
  const status = el("p", "loading capabilities…");
  const errorLine = el("p");
  errorLine.style.color = "#cf222e";
  host.append(el("h2", "Capabilities"), status, errorLine);
  httpJson<Capabilities>("/v1/capabilities")
    .then((caps) => {
      status.textContent = "";
      const list = el("div");
      for (const line of capabilityLines(caps)) {
        const row = el("div", line.text);
        if (line.disabled) row.style.color = "#cf222e";
        list.append(row);
      }

      host.append(list);
    })
    .catch((err: unknown) => {
      status.textContent = "capabilities unavailable";
      // 501/404 errors from httpJson carry the error.message the server sent.
      errorLine.textContent = errMessage(err);
    });
}
