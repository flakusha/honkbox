import { describe, expect, test } from "bun:test";
import { parseInline, parseMarkdown, renderMarkdown, safeHref } from "./markdown";

// Minimal DOM double: the renderer must only ever write text through
// `textContent` / text nodes, so the fake element records any innerHTML use
// and refuses it.
class FakeEl {
  readonly tag: string;
  readonly children: FakeEl[] = [];
  text = "";
  attrs: Record<string, string> = {};
  href = "";
  rel = "";

  constructor(tag: string) {
    this.tag = tag;
  }

  get textContent(): string {
    return this.text + this.children.map((child) => child.textContent).join("");
  }

  set textContent(value: string) {
    this.text = value;
    this.children.length = 0;
  }

  append(...nodes: FakeEl[]): void {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes: FakeEl[]): void {
    this.children.length = 0;
    this.children.push(...nodes);
  }

  setAttribute(name: string, value: string): void {
    this.attrs[name] = value;
  }

  set innerHTML(_value: string) {
    throw new Error("innerHTML must not be used for server content");
  }
}

function render(source: string): FakeEl {
  const original = (globalThis as Record<string, unknown>)["document"];
  (globalThis as Record<string, unknown>)["document"] = {
    createElement: (tag: string): FakeEl => new FakeEl(tag),
    createTextNode: (text: string): FakeEl => {
      const node = new FakeEl("#text");
      node.textContent = text;
      return node;
    },
  };
  const host = new FakeEl("div");
  try {
    renderMarkdown(host as unknown as HTMLElement, source);
  } finally {
    (globalThis as Record<string, unknown>)["document"] = original;
  }

  return host;
}

describe("renderMarkdown", () => {
  test("script markup stays text, never markup", () => {
    const host = render("a <script>alert(1)</script> b");
    expect(host.textContent).toContain("<script>alert(1)</script>");
    expect(host.children.map((child) => child.tag)).not.toContain("script");
  });

  test("an ampersand is kept as the literal character", () => {
    const host = render("a & b");
    expect(host.textContent).toBe("a & b");
  });

  test("headings become heading elements", () => {
    const host = render("# Title\n\n### Sub");
    expect(host.children.map((child) => child.tag)).toEqual(["h1", "h3"]);
  });

  test("a fenced block keeps its text verbatim", () => {
    const host = render("```ts\nconst a = 1;\n```");
    const pre = host.children[0];
    expect(pre?.tag).toBe("pre");
    expect(pre?.textContent).toBe("const a = 1;");
  });

  test("links become anchors with the filtered href", () => {
    const host = render("[x](/guide/a.md)");
    const anchor = host.children[0]?.children[0];
    expect(anchor?.tag).toBe("a");
    expect(anchor?.href).toBe("/guide/a.md");
  });
});

describe("safeHref", () => {
  test("relative paths and http(s) URLs are kept", () => {
    expect(safeHref("/guide/configuration.md")).toBe("/guide/configuration.md");
    expect(safeHref("./local.md")).toBe("./local.md");
    expect(safeHref("../up.md")).toBe("../up.md");
    expect(safeHref("#anchor")).toBe("#anchor");
    expect(safeHref("https://example.test/x")).toBe("https://example.test/x");
    expect(safeHref("http://example.test/x")).toBe("http://example.test/x");
  });

  test("dangerous schemes are dropped", () => {
    expect(safeHref("javascript:alert(1)")).toBeNull();
    expect(safeHref("data:text/html,<script>")).toBeNull();
    expect(safeHref("//evil.test/x")).toBeNull();
    expect(safeHref("")).toBeNull();
  });
});

describe("parseInline", () => {
  test("code spans stay text", () => {
    expect(parseInline("run `bun test` now")).toEqual([
      { kind: "text", text: "run " },
      { kind: "code", text: "bun test" },
      { kind: "text", text: " now" },
    ]);
  });

  test("unsafe links degrade to plain text", () => {
    expect(parseInline("[x](javascript:alert(1))")).toEqual([{ kind: "text", text: "x" }]);
    expect(parseInline("[x](data:text/html,<b>)")).toEqual([{ kind: "text", text: "x" }]);
  });

  test("safe links keep their href", () => {
    expect(parseInline("[x](/docs/a.md)")).toEqual([
      { kind: "link", text: "x", href: "/docs/a.md" },
    ]);
  });

  test("markup in the source is never turned into markup", () => {
    expect(parseInline("<script>alert(1)</script>")).toEqual([
      { kind: "text", text: "<script>alert(1)</script>" },
    ]);
  });
});

describe("parseMarkdown", () => {
  test("headings keep their level", () => {
    const blocks = parseMarkdown("# One\n\n## Two\n\n### Three\n\n#### Four");
    expect(blocks.map((block) => block.kind === "heading" ? block.level : 0)).toEqual([1, 2, 3, 4]);
  });

  test("fenced code keeps its body verbatim", () => {
    const blocks = parseMarkdown("```ts\nconst a = 1;\n```");
    expect(blocks).toEqual([{ kind: "code", text: "const a = 1;", lang: "ts" }]);
  });

  test("lists are parsed as unordered or ordered", () => {
    const bullets = parseMarkdown("- one\n- two");
    expect(bullets[0]?.kind === "list" ? bullets[0].ordered : true).toBe(false);
    const numbers = parseMarkdown("1. one\n2. two");
    expect(numbers[0]?.kind === "list" ? numbers[0].ordered : false).toBe(true);
  });

  test("paragraphs join wrapped lines", () => {
    const blocks = parseMarkdown("one\ntwo\n\nnext");
    expect(blocks).toHaveLength(2);
    expect(blocks[0]?.kind).toBe("paragraph");
  });

  test("blockquotes keep their inner blocks", () => {
    const blocks = parseMarkdown("> quoted");
    expect(blocks[0]?.kind).toBe("quote");
    expect(blocks[0]?.kind === "quote" ? blocks[0].children[0]?.kind : null).toBe("paragraph");
  });

  test("pipe tables become head and rows", () => {
    const blocks = parseMarkdown("| a | b |\n| --- | --- |\n| 1 | 2 |");
    expect(blocks[0]?.kind).toBe("table");
    expect(blocks[0]?.kind === "table" ? blocks[0].rows.length : 0).toBe(1);
  });
});
