// Shared Rust-source text scanning used by the audit gates: length-preserving
// comment/string blanking, brace matching, `fn` extraction and callee sets.
// All functions keep byte offsets stable, so callers can slice the ORIGINAL
// source with the same indices as the cleaned text.

// `\\[\s\S]` (not `\\.`): `.` never matches `\n`, but Rust allows a `\`
// newline continuation inside a string literal, and a missed literal desyncs
// string/comment state for the rest of the file.
// Raw strings (r"..." / r#"..."#) are unhandled.
const STR_RE = /^"(?:[^"\\]|\\[\s\S])*"/;

/** The string literal starting at index 0 of `src`, or null. */
function stringAt(src: string): string | null {
  return STR_RE.exec(src)?.[0] ?? null;
}

/** Blank out comments and string literals (or comments only); length-preserving. */
export function blank(src: string, keepStrings: boolean): string {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const c = src[i]!;
    if (c === "/" && src[i + 1] === "/") {
      const end = src.indexOf("\n", i);
      out += " ".repeat((end === -1 ? src.length : end) - i);
      i = end === -1 ? src.length : end;
    } else if (c === "/" && src[i + 1] === "*") {
      const close = src.indexOf("*/", i + 2);
      const end = close === -1 ? src.length : close + 2;
      out += src.slice(i, end).replace(/[^\n]/g, " ");
      i = end;
    } else {
      const str = c === "\"" ? stringAt(src.slice(i)) : null;
      if (str) {
        out += keepStrings ? str : str.replace(/[^\n]/g, " ");
        i += str.length;
      } else {
        out += c;
        i++;
      }
    }
  }

  return out;
}

/** Index just past the pair opened at `start` (`(`, `[` or `{`). */
export function matchPair(src: string, start: number): number {
  const closer = ({ "(": ")", "[": "]", "{": "}" })[src[start]!];
  if (closer === undefined) return src.length;
  let depth = 0;
  let i = start;
  while (i < src.length) {
    const str = src[i] === "\"" ? stringAt(src.slice(i)) : null;
    if (str) {
      i += str.length;
      continue;
    }

    if (src[i] === src[start]) depth++;
    else if (src[i] === closer) {
      depth--;
      if (depth === 0) return i + 1;
    }

    i++;
  }

  return src.length;
}

/** Remove assertion macro bodies and `for x in [...]` route lists. */
export function stripDocContext(src: string): string {
  let out = "";
  let i = 0;
  // Sticky: the pattern must match AT the cursor, not anywhere after it.
  const assert = /\bassert(?:_eq|_ne|_matches)?!\s*\(/y;
  const forList = /\bfor\s+[A-Za-z_][A-Za-z0-9_]*\s+in\s*\[/y;
  while (i < src.length) {
    assert.lastIndex = 0;
    forList.lastIndex = 0;
    const m = assert.exec(src.slice(i)) ?? forList.exec(src.slice(i));
    if (m) {
      const end = matchPair(src, i + m[0].length - 1);
      out += " ".repeat(end - i);
      i = end;
    } else {
      out += src[i++]!;
    }
  }

  return out;
}

export interface FnItem {
  name: string;
  body: string;
  clean: string;
  attrs: string;
}

const FN_RE = /^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)/gm;
const ATTR_RE = /^#\[([A-Za-z0-9_:]+)\]/;

/** Every `fn` item in a Rust source file, with its brace-matched body. */
export function fnItems(src: string): Map<string, FnItem> {
  const clean = blank(src, false);
  const out = new Map<string, FnItem>();
  for (const m of clean.matchAll(FN_RE)) {
    const open = clean.indexOf("{", m.index + m[0].length);
    if (open === -1) continue;
    const end = matchPair(clean, open);
    // An item's attributes are the contiguous `#[...]` lines directly above it,
    // blank lines allowed; the first other line ends the item's head. When
    // several attributes are stacked the last plain-named one (nearest the fn)
    // wins; attributes with arguments are skipped.
    const head = clean.slice(0, m.index).split("\n");
    let attrs = "";
    for (let i = head.length - 1; i >= 0; i--) {
      const line = head[i]!.trim();
      if (line === "") continue;
      if (!line.startsWith("#[")) break;
      // Attributes with arguments (#[ignore = ".."]) are not named attributes.
      const attr = ATTR_RE.exec(line)?.[1];
      if (attr !== undefined) attrs ||= attr;
    }

    out.set(m[1]!, {
      name: m[1]!,
      body: src.slice(open, end),
      clean: clean.slice(open, end),
      attrs,
    });
  }

  return out;
}

const CALL_RE = /\b([a-z_][A-Za-z0-9_]*)\s*\(/g;
const QUAL_CALL_RE = /\b([a-z_][A-Za-z0-9_]*)::([a-z_][A-Za-z0-9_]*)\s*\(/g;

/** The identifiers called from a body, plus `module::handler` qualified calls. */
export function callees(clean: string): Set<string> {
  const out = new Set([...clean.matchAll(CALL_RE)].map((m) => m[1]!));
  for (const m of clean.matchAll(QUAL_CALL_RE)) out.add(`${m[1]}::${m[2]}`);
  return out;
}
