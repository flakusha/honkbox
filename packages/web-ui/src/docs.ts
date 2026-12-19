// Docs tab: browses the markdown tree served by GET /v1/docs.
// Pure helpers (path building, index parsing, link rewriting) stay DOM-free so
// `bun test` can exercise them; `mountDocs` is the only DOM entry point.
import { el } from "./chat";
import { renderMarkdown } from "./markdown";
import type { FetchLike } from "./playground-checks";
import { errMessage, HttpError } from "./util";

/** One markdown file under the docs root, as listed by GET /v1/docs. */
export type DocsEntry = {
  path: string;
  title: string;
  bytes: number;
};

/** The GET /v1/docs payload. */
export type DocsIndex = {
  root: string;
  entries: DocsEntry[];
};

export type DocsTab = {
  select(path: string): void;
  selectedPath(): string | null;
};

/** Split a docs arg into its path and its `?query`/`#fragment` suffix. */
export function splitDocArg(arg: string): { path: string; suffix: string; } {
  const cut = arg.search(/[?#]/);
  return cut < 0 ? { path: arg, suffix: "" } : { path: arg.slice(0, cut), suffix: arg.slice(cut) };
}

/** The docs listing endpoint. */
export function docsIndexPath(): string {
  return "/v1/docs";
}

/** `/v1/docs/<path>` with each segment percent-encoded; suffixes are dropped. */
export function docsEntryPath(path: string): string {
  const { path: bare } = splitDocArg(path);
  // ".." is dropped too, like rewriteDocLink: a crafted hash must not climb
  // out of the docs root on the client side.
  const segments = bare
    .split("/")
    .filter((segment) => segment !== "" && segment !== "." && segment !== "..");

  return `${docsIndexPath()}/${segments.map(encodeURIComponent).join("/")}`;
}

/** Hash that mirrors a selection: `#/docs/<path>` (suffix kept). */
export function docsHash(path: string): string {
  const { path: bare, suffix } = splitDocArg(path);
  return `#/docs/${bare}${suffix}`;
}

/**
 * Validate the GET /v1/docs payload. Malformed entries are skipped; a body
 * without an entries array is rejected.
 */
export function parseDocsIndex(body: unknown): DocsIndex {
  if (typeof body !== "object" || body === null) {
    throw new Error("docs index: expected an object");
  }

  const record = body as Record<string, unknown>;
  const raw = record["entries"];
  if (!Array.isArray(raw)) {
    throw new Error("docs index: missing entries array");
  }

  const entries: DocsEntry[] = [];
  for (const item of raw) {
    if (typeof item !== "object" || item === null) continue;
    const entry = item as Record<string, unknown>;
    const path = entry["path"];
    if (typeof path !== "string" || path === "") continue;
    const title = entry["title"];
    const bytes = entry["bytes"];
    entries.push({
      path,
      title: typeof title === "string" && title !== "" ? title : path,
      bytes: typeof bytes === "number" && Number.isFinite(bytes) ? bytes : 0,
    });
  }

  const root = record["root"];
  return { root: typeof root === "string" && root !== "" ? root : "docs", entries };
}

export async function loadDocsIndex(doFetch: FetchLike): Promise<DocsIndex> {
  const url = docsIndexPath();
  const res = await doFetch(url);
  if (!res.ok) {
    throw new HttpError(res.status, url, "GET");
  }

  return parseDocsIndex(await res.json());
}

/** Raw markdown of one doc; `path` excludes any `?query`/`#fragment` suffix. */
export async function loadDoc(doFetch: FetchLike, path: string): Promise<string> {
  const url = docsEntryPath(path);
  const res = await doFetch(url);
  if (!res.ok) {
    throw new HttpError(res.status, url, "GET");
  }

  return await res.text();
}

/**
 * Resolve a markdown link found in `currentPath`: relative `.md` targets are
 * resolved against the current file's directory (normalized). A target that
 * climbs above the docs root returns null, so the link renders as plain text.
 * Absolute, anchor-only, scheme (http, mailto, javascript) and non-`.md`
 * targets are returned unchanged and left to `safeHref`.
 */
export function rewriteDocLink(currentPath: string, target: string): string | null {
  const trimmed = target.trim();
  if (trimmed === "" || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed)) return target;
  if (trimmed.startsWith("#") || trimmed.startsWith("/")) return target;

  const { path, suffix } = splitDocArg(trimmed);
  if (!path.endsWith(".md")) return target;

  const parts = currentPath.split("/").slice(0, -1).filter((segment) => segment !== "");
  for (const segment of path.split("/")) {
    if (segment === "" || segment === ".") continue;
    if (segment === "..") {
      if (parts.length === 0) return null;
      parts.pop();
      continue;
    }

    parts.push(segment);
  }

  return parts.length === 0 ? null : `${parts.join("/")}${suffix}`;
}

/** Decode the percent-encoding a browser may put in the hash, segment-wise. */
function decodeSegments(path: string): string {
  return path
    .split("/")
    .map((segment) => {
      try {
        return decodeURIComponent(segment);
      } catch {
        return segment;
      }
    })
    .join("/");
}

/** The docs arg of a hash like `#/docs/guide/x.md`, or null for another tab. */
function docsArgFromHash(hash: string): string | null {
  const raw = hash.replace(/^#/, "").replace(/^\//, "");
  if (raw === "docs") return "";
  return raw.startsWith("docs/") ? raw.slice("docs/".length) : null;
}

export function mountDocs(host: HTMLElement): DocsTab {
  let selected: string | null = null;
  let index: DocsIndex | null = null;
  let token = 0;

  const layout = el("div");
  layout.className = "docs-layout";
  const list = el("nav");
  list.className = "docs-list";
  list.setAttribute("aria-label", "Docs");
  const article = el("article");
  article.className = "docs-article";
  layout.append(list, article);
  host.replaceChildren(layout);

  function status(text: string): HTMLElement {
    const note = el("p", text);
    note.className = "docs-entry-path";
    return note;
  }

  function markCurrent(): void {
    for (const button of list.querySelectorAll<HTMLButtonElement>("button[data-path]")) {
      button.setAttribute("aria-current", button.dataset["path"] === selected ? "true" : "false");
    }
  }

  function renderList(): void {
    if (index === null) return;
    if (index.entries.length === 0) {
      list.replaceChildren(status("No markdown docs are published by this server."));
      return;
    }

    const buttons = index.entries.map((entry) => {
      const button = el("button");
      button.type = "button";
      button.className = "docs-entry";
      button.dataset["path"] = entry.path;
      const title = el("span", entry.title);
      title.className = "docs-entry-title";
      const path = el("span", entry.path);
      path.className = "docs-entry-path";
      button.append(title, path);
      button.addEventListener("click", () => select(entry.path));
      return button;
    });

    list.replaceChildren(...buttons);
    markCurrent();
  }

  async function open(path: string): Promise<void> {
    const current = ++token;
    article.replaceChildren(status(`Loading ${path}…`));
    try {
      const source = await loadDoc(fetch, path);
      if (current !== token) return;
      if (source.trim() === "") {
        article.replaceChildren(status(`${path} is empty.`));
        return;
      }

      renderMarkdown(article, source, (target) => rewriteDocLink(path, target));
    } catch (err) {
      if (current !== token) return;
      article.replaceChildren(status(`Could not load ${path}: ${errMessage(err)}`));
    }
  }

  function select(arg: string): void {
    const { path: raw } = splitDocArg(arg);
    if (raw === "") return;
    const path = decodeSegments(raw);
    const hash = docsHash(arg);
    if (window.location.hash !== hash) {
      window.location.hash = hash;
    }

    if (path === selected) return;
    selected = path;
    markCurrent();
    void open(path);
  }

  async function loadIndex(): Promise<void> {
    list.replaceChildren(status("Loading docs…"));
    try {
      index = await loadDocsIndex(fetch);
      renderList();
    } catch (err) {
      list.replaceChildren(status(`Could not load docs index: ${errMessage(err)}`));
    }
  }

  window.addEventListener("hashchange", () => {
    const arg = docsArgFromHash(window.location.hash);
    if (arg !== null) select(arg);
  });

  void loadIndex().then(() => {
    const arg = docsArgFromHash(window.location.hash);
    if (arg !== null && arg !== "") select(arg);
  });

  return {
    select,
    selectedPath: () => selected,
  };
}
