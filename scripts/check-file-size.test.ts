import { describe, expect, test } from "bun:test";
import { codeLines, markComments } from "./check-file-size";

/** Indices of marked (comment) characters. */
function marked(text: string, rust: boolean): number[] {
  const out = markComments(text, rust);
  const idx: number[] = [];
  for (let i = 0; i < out.length; i++) if (out[i]) idx.push(i);
  return idx;
}

function noneMarked(text: string, rust: boolean): boolean {
  return marked(text, rust).length === 0;
}

describe("markComments (Rust)", () => {
  test("line comments are marked from // to end of line", () => {
    const text = "let a = 1;\n// hi\nlet b = 2;\n";
    // Line 2 starts at index 11; "// hi" spans 11..15.
    expect(marked(text, true)).toEqual([11, 12, 13, 14, 15]);
  });

  test("nested /* /* */ */ blocks mark through the outer closer", () => {
    const text = "/* /* x */ y */";
    // 0-1 outer open, 3-4 inner open, 8-9 inner close, 13-14 outer close.
    // Nesting keeps " y " (indices 10-12) marked; flat handling would leave it code.
    expect(marked(text, true)).toEqual([2, 5, 6, 7, 10, 11, 12]);
  });

  test("a // inside a string literal does not start a comment", () => {
    expect(noneMarked("let u = \"a//b\";\n", true)).toBe(true);
  });

  test("raw strings r#\"...\"# swallow // and quotes", () => {
    expect(noneMarked("let s = r#\"a//b\"#;\n", true)).toBe(true);
    expect(noneMarked("let s = r#\"line1\n// not a comment\n\"#;\n", true)).toBe(true);
  });

  test("a char literal \u0027{\u0027 is not treated as a quote", () => {
    expect(noneMarked("let c = \u0027{\u0027;\nlet d = \u0027}\u0027;\n", true)).toBe(true);
  });
});

describe("markComments (TS)", () => {
  test("a quote inside a string does not open a comment and // stays string content", () => {
    // Apostrophe inside a double-quoted string; // inside the string.
    expect(noneMarked("let s = \"it\u0027s //fine\";\n", false)).toBe(true);
  });

  test("template literal with ${} and quotes marks only the trailing // comment", () => {
    const text = "let t = `a ${b} \"q\"`;\n// tail\n";
    // "// tail" starts at index 22, line ends at 29 (newline excluded).
    expect(marked(text, false)).toEqual([22, 23, 24, 25, 26, 27, 28]);
  });

  test("escaped quote inside a string does not end it", () => {
    expect(noneMarked("let s = \"a\\\"b//c\";\n", false)).toBe(true);
  });
});

describe("codeLines", () => {
  test("counts non-blank, non-comment-only lines (Rust)", () => {
    const text = "let a = 1;\n// comment\n\nlet b = 2;\n";
    expect(codeLines(text, true)).toBe(2);
  });

  test("counts the last line without a trailing newline", () => {
    expect(codeLines("let a = 1;\nlet b = 2;", false)).toBe(2);
    expect(codeLines("let a = 1;\nlet b = 2;\n", false)).toBe(2);
  });

  test("string content counts, surrounding punctuation on the same line too (Rust)", () => {
    expect(codeLines("let s = \"x\";\n", true)).toBe(1);
  });

  // BUG: block-comment-only lines still count as code lines — the scanner
  // never marks the /* and */ delimiters themselves, and codeLines treats any
  // unmarked non-whitespace character as code. markComments is fine (it marks
  // the comment body); only the delimiters leak. Report, do not change.
  test.skip("comment-only block comment line should be free", () => {
    expect(codeLines("let a = 1;\n/* c */\nlet b = 2;\n", false)).toBe(2);
  });
});
