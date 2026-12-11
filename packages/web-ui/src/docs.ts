// Docs tab: honest links to the docs this server actually serves.
// There is no /v1/docs listing endpoint; the in-repo markdown lives in docs/.
import { el } from "./chat";

export type DocsTab = {
  select(path: string): void;
  selectedPath(): string | null;
};

/** Split a docs arg into its path and its `?query`/`#fragment` suffix. */
export function splitDocArg(arg: string): { path: string; suffix: string; } {
  const cut = arg.search(/[?#]/);
  return cut < 0 ? { path: arg, suffix: "" } : { path: arg.slice(0, cut), suffix: arg.slice(cut) };
}

export function mountDocs(host: HTMLElement): DocsTab {
  let selected: string | null = null;

  const intro = el("p", "Server docs are served as static endpoints (no /v1/docs listing).");
  const list = document.createElement("ul");

  const api = document.createElement("a");
  api.href = "/api-docs/index.html";
  api.textContent = "/api-docs/index.html (Swagger UI)";
  const apiItem = document.createElement("li");
  apiItem.append(api);

  const openapi = document.createElement("a");
  openapi.href = "/v1/openapi.json";
  openapi.textContent = "/v1/openapi.json (OpenAPI schema)";
  const openapiItem = document.createElement("li");
  openapiItem.append(openapi);

  list.append(apiItem, openapiItem);

  const note = el("p", "In-repo guides live under docs/ (e.g. docs/guide/configuration.md).");
  note.className = "docs-entry-path";

  host.replaceChildren(intro, list, note);

  return {
    select(path: string): void {
      selected = splitDocArg(path).path;
    },
    selectedPath(): string | null {
      return selected;
    },
  };
}
