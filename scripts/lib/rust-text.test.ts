import { describe, expect, test } from "bun:test";
import { blank, callees, fnItems, matchPair, stripDocContext } from "./rust-text";

describe("blank", () => {
  test("output has the same length as input on a mixed sample", () => {
    const src = "let a = 1; // note\n/* block\nspan */ let b = \"s//t /* u\";\n";
    const out = blank(src, false);
    expect(out.length).toBe(src.length);
    // Newlines survive so line numbers are stable.
    expect([...out].filter((c) => c === "\n").length).toBe(
      [...src].filter((c) => c === "\n").length,
    );
  });

  test("line comments become spaces up to (not including) the newline", () => {
    const src = "let a = 1; // hi\nlet b = 2;";
    const out = blank(src, false);
    // Indices 11..15 ("// hi") become spaces; index 10 was already a space.
    expect(out.slice(10, 16)).toBe("      ");
    expect(out[16]).toBe("\n");
    expect(out.slice(17)).toBe("let b = 2;");
  });

  test("a multi-line block comment is blanked, newlines kept", () => {
    const src = "a /* one\ntwo */ b";
    const out = blank(src, false);
    // The 14-char block becomes spaces with its newline kept in place.
    expect(out.startsWith("a ")).toBe(true);
    expect(out.endsWith(" b")).toBe(true);
    expect(out.split("\n").length).toBe(2);
    expect(out.includes("one")).toBe(false);
    expect(out.includes("two")).toBe(false);
  });

  test("a string literal containing // and /* is not blanked", () => {
    const src = "let s = \"x//y/*z\"; let t = 1;";
    const out = blank(src, false);
    expect(out).toBe("let s = " + " ".repeat(9) + "; let t = 1;");
  });

  test("a string with an escaped quote ends at the real closing quote", () => {
    const src = "let s = \"a\\\"b // c\"; let t = 1;";
    const out = blank(src, false);
    // The literal `"a\"b // c"` is 11 chars; only it is blanked.
    expect(out.slice(8, 19)).toBe("           ");
    expect(out.slice(19)).toBe("; let t = 1;");
    expect(out.includes("//")).toBe(false);
  });

  test("keepStrings keeps string contents while preserving length", () => {
    const src = "call(\"abc\"); /* c */ let d = 2;";
    const kept = blank(src, true);
    const clean = blank(src, false);
    expect(kept.length).toBe(src.length);
    expect(kept).not.toBe(clean);
    // keepStrings=true keeps string literals; only comments are blanked.
    expect(kept.startsWith("call(\"abc\");")).toBe(true);
    expect(kept.includes("c */")).toBe(false);
    expect(clean.includes("abc")).toBe(false);
  });

  test("a string with a backslash-newline continuation is one literal", () => {
    const src =
      "eprintln!(\"a={:?} \\\n     b={:?}\", x, y); // tail\nlet _slot = L.lock().await;\n";
    const clean = blank(src, false);
    expect(clean.length).toBe(src.length);
    // Newlines survive so line numbers stay stable across the literal.
    expect([...clean].filter((c) => c === "\n").length).toBe(
      [...src].filter((c) => c === "\n").length,
    );
    // The literal is blanked, and so is the comment after it.
    expect(clean.includes("a={:?}")).toBe(false);
    expect(clean.includes("b={:?}")).toBe(false);
    expect(clean.includes("//")).toBe(false);
    // Code after the continuation still blanks correctly.
    expect(clean.includes("x, y);")).toBe(true);
    expect(clean.includes("let _slot = L.lock().await;")).toBe(true);
  });
});

describe("matchPair", () => {
  test("balanced parens with nesting return the index just past the closer", () => {
    const src = "f(a(b), c) + 1";
    // f( → depth 1; a( → 2; ')' after b → 1; ')' after c → 0 at index 9.
    expect(matchPair(src, 1)).toBe(10);
  });

  test("nested braces and brackets return just past their own closer", () => {
    expect(matchPair("{ x: [1, { y: 2 }] }", 0)).toBe(20);
    expect(matchPair("a[ b(1) ]", 1)).toBe(9);
  });

  test("unbalanced input returns src.length", () => {
    expect(matchPair("( never closed", 0)).toBe(14);
    expect(matchPair("no opener here", 3)).toBe(14);
  });

  test("a closer inside a string is skipped", () => {
    // f ( " ) " ) — the ')' inside the string is skipped; closer at index 5.
    expect(matchPair("f(\")\") ; x", 1)).toBe(6);
  });
});

describe("stripDocContext", () => {
  test("an assert_eq! macro body is blanked to the matching close paren", () => {
    const src = "let x = 1;\nassert_eq!(x, f(2));\nlet y = 2;";
    const out = stripDocContext(src);
    expect(out.length).toBe(src.length);
    // Blanked region spans the 19 chars `assert_eq!(x, f(2))`; `;` remains.
    expect(out.slice(11, 30)).toBe(" ".repeat(19));
    expect(out[30]).toBe(";");
    expect(out.slice(31)).toBe("\nlet y = 2;");
    expect(out.includes("assert")).toBe(false);
  });

  test("a `for x in [...]` route list is blanked through the closing bracket", () => {
    const src = "for p in [\"a\", \"b\"] { g(p); }";
    const out = stripDocContext(src);
    expect(out.length).toBe(src.length);
    expect(out.includes("\"a\"")).toBe(false);
    expect(out.includes("g(p)")).toBe(true);
  });

  test("plain code is returned unchanged", () => {
    const src = "let v = vec![1, 2];";
    expect(stripDocContext(src)).toBe(src);
  });
});

describe("fnItems", () => {
  const sample = ["#[test]", "pub fn a() {}", "pub async fn b() -> u8 { 1 }", "fn c() { if x { } }"]
    .join(
      "\n",
    );

  test("finds all three names with bodies ending at the correct brace", () => {
    const items = fnItems(sample);
    expect([...items.keys()].sort()).toEqual(["a", "b", "c"]);
    expect(items.get("a")!.body).toBe("{}");
    expect(items.get("b")!.body).toBe("{ 1 }");
    expect(items.get("c")!.body).toBe("{ if x { } }");
    // `a` carries the attribute directly above it.
    expect(items.get("a")!.attrs).toBe("test");
    // `b` has no attributes of its own; `a`'s #[test] stops at `a`'s line.
    expect(items.get("b")!.attrs).toBe("");
  });

  test("a fn keyword inside a string or comment is not an item", () => {
    const src = "fn real() { let s = \"fn fake() {}\"; }\n// fn ghost() {}\n";
    const items = fnItems(src);
    expect([...items.keys()]).toEqual(["real"]);
    // `body` slices the original source; the cleaned copy drops fakes.
    expect(items.get("real")!.body).toContain("fn fake");
    expect(items.get("real")!.clean).not.toContain("fn fake");
  });

  test("pub(crate) fn and pub(super) fn are found", () => {
    const src = "pub(crate) fn inner() { 1 }\npub(super) fn outer() { 2 }";
    const items = fnItems(src);
    expect([...items.keys()].sort()).toEqual(["inner", "outer"]);
    expect(items.get("inner")!.body).toBe("{ 1 }");
  });

  test("an unattributed helper right after a #[test] fn is not a test", () => {
    const src = ["#[test]", "fn a() { let r = make_req(); }", "fn make_req() { req() }"].join("\n");
    const items = fnItems(src);
    expect(items.get("a")!.attrs).toBe("test");
    expect(items.get("make_req")!.attrs).toBe("");
  });

  test("blank lines between the attribute and the fn keep the attribute", () => {
    expect(fnItems("#[test]\n\npub fn a() {}").get("a")!.attrs).toBe("test");
  });

  test("a stacked attribute list yields the last attribute, the one nearest the fn", () => {
    expect(fnItems("#[cfg(test)]\n#[test]\nfn a() {}").get("a")!.attrs).toBe("test");
  });

  test("consecutive attributed items each keep their own attribute", () => {
    const items = fnItems("#[test]\nfn a() {}\n#[tokio::test]\nfn b() {}");
    expect(items.get("a")!.attrs).toBe("test");
    expect(items.get("b")!.attrs).toBe("tokio::test");
  });

  test("blank lines between items do not detach the next item's attribute", () => {
    const items = fnItems("#[test]\nfn a() {}\n\n#[tokio::test]\nasync fn b() {}");
    expect(items.get("b")!.attrs).toBe("tokio::test");
  });

  test("an attribute with arguments is skipped, not treated as the item boundary", () => {
    const items = fnItems("#[test]\n#[ignore = \"live\"]\nfn a() {}\nfn b() {}");
    expect(items.get("a")!.attrs).toBe("test");
    expect(items.get("b")!.attrs).toBe("");
  });

  test("an attribute inside a body is not stolen by the next fn", () => {
    const items = fnItems("#[test]\nfn a() { #[derive(Debug)] struct S; }\nfn helper() {}\n");
    expect(items.get("helper")!.attrs).toBe("");
  });
});

describe("callees", () => {
  test("a bare call and a qualified call are both captured", () => {
    const set = callees(blank("foo(a); module::handler(x);", false));
    expect(set.has("foo")).toBe(true);
    expect(set.has("module::handler")).toBe(true);
  });

  test("a call-shaped token inside a string or comment is not captured", () => {
    const src = "fn real() { let s = \"fake()\"; /* ghost() */ bar(); }";
    const items = fnItems(src);
    const set = callees(items.get("real")!.clean);
    expect(set.has("fake")).toBe(false);
    expect(set.has("ghost")).toBe(false);
    expect(set.has("bar")).toBe(true);
  });

  test("a method call x.method() is captured by its method name", () => {
    const set = callees("let y = x.method();");
    expect(set.has("method")).toBe(true);
    expect(set.has("x")).toBe(false);
  });
});
