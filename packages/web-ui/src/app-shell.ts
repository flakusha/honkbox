// App shell: header (product name + live server status), a left sidebar nav
// and one content pane. Tabs are registered by id; a tab's surface is
// mounted on first use and kept, so switching tabs preserves panel state.
import { el } from "./chat";
import { routeFromHash } from "./playground-checks";

export type ShellTab = {
  id: string;
  label: string;
  mount: (host: HTMLElement) => void;
};

export type ShellRoute = {
  tab: string;
  /** Path below the tab id, e.g. "guide/configuration.md". */
  arg: string;
};

export type AppShell = {
  root: HTMLElement;
  content: HTMLElement;
  register(tab: ShellTab): void;
  show(id: string): void;
  tabIds(): string[];
};

/**
 * Hash routing: a registered tab id wins; anything else falls back to
 * `routeFromHash`, which keeps `#/tab` and bare `/tab` working and maps
 * unknown routes to chat.
 */
export function resolveRoute(
  hash: string,
  pathname: string,
  known: Iterable<string>,
): ShellRoute {
  const raw = (hash || pathname).replace(/^#/, "").replace(/^\//, "");
  const segment = raw.split("/")[0] ?? "";
  for (const id of known) {
    if (id === segment) {
      return { tab: id, arg: raw.slice(id.length).replace(/^\//, "") };
    }
  }

  return { tab: routeFromHash(hash, pathname), arg: "" };
}

function link(href: string, text: string): HTMLAnchorElement {
  const anchor = el("a", text);
  anchor.href = href;
  return anchor;
}

export function createAppShell(statusText: string): AppShell {
  const root = el("div");
  root.className = "app-shell";
  const header = el("header");
  header.className = "app-header";
  const title = el("h1", "honkbox");
  title.className = "app-title";
  const status = el("span", statusText);
  status.className = "app-status";
  const links = el("nav");
  links.className = "app-links";
  links.append(
    link("/health", "health"),
    link("/v1/openapi.json", "openapi"),
    link("/api-docs/index.html", "api-docs"),
  );

  header.append(title, status, links);
  const body = el("div");
  body.className = "app-body";
  const sidebar = el("nav");
  sidebar.className = "app-nav";
  const content = el("main");
  content.className = "app-content";
  body.append(sidebar, content);
  root.append(header, body);

  const tabs = new Map<string, ShellTab>();
  const surfaces = new Map<string, HTMLElement>();
  const buttons = new Map<string, HTMLButtonElement>();

  function show(id: string): void {
    const tab = tabs.get(id);
    if (tab === undefined) return;
    let surface = surfaces.get(id);
    if (surface === undefined) {
      surface = el("div");
      surface.className = "app-surface";
      tab.mount(surface);
      surfaces.set(id, surface);
    }

    for (const [key, button] of buttons) {
      button.setAttribute("aria-current", key === id ? "page" : "false");
    }

    content.replaceChildren(surface);
  }

  function register(tab: ShellTab): void {
    tabs.set(tab.id, tab);
    const button = el("button", tab.label);
    button.className = "app-tab";
    button.addEventListener("click", () => {
      // Keep the sub-path of the current route (e.g. a docs deep link)
      // when the clicked tab is the one already shown.
      const current = window.location.hash.replace(/^#\/?/, "");
      const keep = current.split("/")[0] === tab.id ? `#/${current}` : `#${tab.id}`;
      history.replaceState(null, "", keep);
      show(tab.id);
    });

    buttons.set(tab.id, button);
    sidebar.append(button);
  }

  return {
    root,
    content,
    register,
    show,
    tabIds(): string[] {
      return [...tabs.keys()];
    },
  };
}
