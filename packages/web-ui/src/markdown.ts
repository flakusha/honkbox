// Minimal SAFE markdown renderer: pure parse over strings, DOM build with
// textContent only (never innerHTML, so server content is never markup).

export type InlineNode =
  | { kind: "text"; text: string; }
  | { kind: "code"; text: string; }
  | { kind: "link"; text: string; href: string; };

/**
 * Rewrites a raw link target before the safety gate runs. Returning null
 * drops the link (it is rendered as plain text); the returned target is
 * still checked by `safeHref`.
 */
export type LinkTransform = (target: string) => string | null;

export type BlockNode =
  | { kind: "heading"; level: number; children: InlineNode[]; }
  | { kind: "paragraph"; children: InlineNode[]; }
  | { kind: "code"; text: string; lang: string; }
  | { kind: "list"; ordered: boolean; items: InlineNode[][]; }
  | { kind: "quote"; children: BlockNode[]; }
  | { kind: "table"; head: InlineNode[][]; rows: InlineNode[][][]; };

/**
 * Only relative paths and http(s) URLs may reach an anchor; `javascript:`,
 * `data:` and protocol-relative URLs are dropped.
 */
export function safeHref(url: string): string | null {
  const trimmed = url.trim();
  if (trimmed === "") return null;
  if (trimmed.startsWith("#")) return trimmed;
  if (trimmed.startsWith("//")) return null;
  if (trimmed.startsWith("/") || trimmed.startsWith("./") || trimmed.startsWith("../")) {
    return trimmed;
  }

  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? trimmed : null;
  } catch {
    return null;
  }
}

/** Inline pass: code spans and links; everything else is plain text. */
export function parseInline(text: string, transform?: LinkTransform): InlineNode[] {
  // The link target may contain one level of nested parens (e.g. a URL
  // with a parenthesised segment); the closing paren of the link is the
  // one that follows the whole target.
  const pattern = /`([^`]+)`|\[([^\]]*)\]\(((?:[^()]|\([^()]*\))*)\)/g;
  const nodes: InlineNode[] = [];
  let last = 0;
  let match = pattern.exec(text);
  while (match !== null) {
    if (match.index > last) {
      nodes.push({ kind: "text", text: text.slice(last, match.index) });
    }

    const code = match[1];
    if (code !== undefined) {
      nodes.push({ kind: "code", text: code });
    } else {
      const label = match[2] ?? "";
      const raw = match[3] ?? "";
      const target = transform === undefined ? raw : transform(raw);
      const href = target === null ? null : safeHref(target);
      nodes.push(
        href === null
          ? { kind: "text", text: label }
          : { kind: "link", text: label, href },
      );
    }

    last = match.index + match[0].length;
    match = pattern.exec(text);
  }

  if (last < text.length) {
    nodes.push({ kind: "text", text: text.slice(last) });
  }

  return nodes;
}

function isTableSeparator(line: string): boolean {
  return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);
}

function splitRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function startsBlock(line: string): boolean {
  return /^#{1,6}\s/.test(line)
    || /^```/.test(line.trim())
    || /^>\s?/.test(line)
    || /^\s*[-*]\s+/.test(line)
    || /^\s*\d+\.\s+/.test(line);
}

/** Block pass over the raw markdown source. */
export function parseMarkdown(source: string, transform?: LinkTransform): BlockNode[] {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  const blocks: BlockNode[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i] ?? "";
    if (line.trim() === "") {
      i += 1;
      continue;
    }

    const fence = /^```(.*)$/.exec(line.trim());
    if (fence !== null) {
      const lang = (fence[1] ?? "").trim();
      const body: string[] = [];
      i += 1;
      while (i < lines.length && !/^```/.test((lines[i] ?? "").trim())) {
        body.push(lines[i] ?? "");
        i += 1;
      }

      i += 1;
      blocks.push({ kind: "code", text: body.join("\n"), lang });
      continue;
    }

    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading !== null) {
      blocks.push({
        kind: "heading",
        level: (heading[1] ?? "#").length,
        children: parseInline((heading[2] ?? "").trim(), transform),
      });

      i += 1;
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quoted: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i] ?? "")) {
        quoted.push((lines[i] ?? "").replace(/^>\s?/, ""));
        i += 1;
      }

      blocks.push({ kind: "quote", children: parseMarkdown(quoted.join("\n"), transform) });
      continue;
    }

    const next = lines[i + 1] ?? "";
    if (line.includes("|") && isTableSeparator(next)) {
      const head = splitRow(line);
      i += 2;
      const rows: InlineNode[][][] = [];
      while (i < lines.length) {
        const row = lines[i] ?? "";
        if (row.trim() === "" || !row.includes("|")) break;
        rows.push(splitRow(row).map((cell) => parseInline(cell, transform)));
        i += 1;
      }

      blocks.push({ kind: "table", head: head.map((cell) => parseInline(cell, transform)), rows });
      continue;
    }

    const bullet = /^\s*[-*]\s+(.*)$/.exec(line);
    const numbered = /^\s*\d+\.\s+(.*)$/.exec(line);
    if (bullet !== null || numbered !== null) {
      const ordered = bullet === null;
      const pattern = ordered ? /^\s*\d+\.\s+(.*)$/ : /^\s*[-*]\s+(.*)$/;
      const items: InlineNode[][] = [];
      while (i < lines.length) {
        const item = pattern.exec(lines[i] ?? "");
        if (item === null) break;
        items.push(parseInline(item[1] ?? "", transform));
        i += 1;
      }

      blocks.push({ kind: "list", ordered, items });
      continue;
    }

    const paragraph: string[] = [];
    while (i < lines.length) {
      const current = lines[i] ?? "";
      if (current.trim() === "" || startsBlock(current)) break;
      paragraph.push(current.trim());
      i += 1;
    }

    blocks.push({ kind: "paragraph", children: parseInline(paragraph.join(" "), transform) });
  }

  return blocks;
}

function appendInline(parent: HTMLElement, nodes: InlineNode[]): void {
  for (const node of nodes) {
    if (node.kind === "text") {
      parent.append(document.createTextNode(node.text));
    } else if (node.kind === "code") {
      const code = document.createElement("code");
      code.textContent = node.text;
      parent.append(code);
    } else {
      const anchor = document.createElement("a");
      anchor.href = node.href;
      anchor.textContent = node.text;
      anchor.rel = "noopener noreferrer";
      parent.append(anchor);
    }
  }
}

function appendBlock(parent: HTMLElement, block: BlockNode): void {
  if (block.kind === "heading") {
    const heading = document.createElement(`h${Math.min(block.level, 6)}`);
    appendInline(heading, block.children);
    parent.append(heading);
  } else if (block.kind === "paragraph") {
    const para = document.createElement("p");
    appendInline(para, block.children);
    parent.append(para);
  } else if (block.kind === "code") {
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = block.text;
    if (block.lang !== "") {
      code.setAttribute("data-lang", block.lang);
    }

    pre.append(code);
    parent.append(pre);
  } else if (block.kind === "list") {
    const list = document.createElement(block.ordered ? "ol" : "ul");
    for (const item of block.items) {
      const entry = document.createElement("li");
      appendInline(entry, item);
      list.append(entry);
    }

    parent.append(list);
  } else if (block.kind === "quote") {
    const quote = document.createElement("blockquote");
    for (const child of block.children) {
      appendBlock(quote, child);
    }

    parent.append(quote);
  } else {
    const table = document.createElement("table");
    const head = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const cell of block.head) {
      const th = document.createElement("th");
      appendInline(th, cell);
      headRow.append(th);
    }

    head.append(headRow);
    const body = document.createElement("tbody");
    for (const row of block.rows) {
      const tr = document.createElement("tr");
      for (const cell of row) {
        const td = document.createElement("td");
        appendInline(td, cell);
        tr.append(td);
      }

      body.append(tr);
    }

    table.append(head, body);
    parent.append(table);
  }
}

/** Render markdown into a host element; the host content is replaced. */
export function renderMarkdown(
  host: HTMLElement,
  source: string,
  transform?: LinkTransform,
): void {
  host.replaceChildren();
  for (const block of parseMarkdown(source, transform)) {
    appendBlock(host, block);
  }
}
