import { describe, expect, test } from "bun:test";
import {
  applyPatchBytes,
  type GitApply,
  type GitResult,
  patchCandidates,
} from "./vendor-patch-bytes";

function fakeApply(results: GitResult[]): { apply: GitApply; calls: Buffer[]; } {
  const calls: Buffer[] = [];
  return {
    calls,
    apply: (patch) => {
      calls.push(patch);
      return results[Math.min(calls.length - 1, results.length - 1)]!;
    },
  };
}

describe("patchCandidates", () => {
  test("LF-only bytes produce only the raw candidate", () => {
    const bytes = Buffer.from("diff --git a/x b/x\n+let a = 1;\n");
    const { raw, lf } = patchCandidates(bytes);
    expect(Buffer.compare(raw, bytes)).toBe(0);
    expect(lf).toBeUndefined();
  });

  test("CR-bearing bytes produce both candidates with the LF copy equal to CRLF→LF normalization", () => {
    const bytes = Buffer.from("diff --git a/x b/x\r\n+let a = 1;\r\n");
    const { raw, lf } = patchCandidates(bytes);
    expect(Buffer.compare(raw, bytes)).toBe(0);
    const expected = Buffer.from(bytes.toString("binary").replace(/\r\n/g, "\n"), "binary");
    expect(lf).toBeDefined();
    expect(Buffer.compare(lf!, expected)).toBe(0);
    expect(lf!.includes(0x0d)).toBe(false);
  });
});

describe("applyPatchBytes", () => {
  test("raw accepted: no fallback apply, first result returned", () => {
    const bytes = Buffer.from("+a\n");
    const { apply, calls } = fakeApply([{ rc: 0, out: "ok", err: "" }]);
    const result = applyPatchBytes(apply, bytes);
    expect(calls.length).toBe(1);
    expect(Buffer.compare(calls[0]!, bytes)).toBe(0);
    expect(result).toEqual({ rc: 0, out: "ok", err: "" });
  });

  test("raw refused + lf accepted: fallback result wins, second call gets LF bytes", () => {
    const bytes = Buffer.from("+a\r\n");
    const { apply, calls } = fakeApply([
      { rc: 1, out: "", err: "error: patch failed" },
      { rc: 0, out: "applied lf", err: "" },
    ]);
    const result = applyPatchBytes(apply, bytes);
    expect(calls.length).toBe(2);
    expect(Buffer.compare(calls[1]!, Buffer.from("+a\n"))).toBe(0);
    expect(result).toEqual({ rc: 0, out: "applied lf", err: "" });
  });

  test("both refused: first attempt\u0027s rc/out plus err ending with the exact refusal note", () => {
    const bytes = Buffer.from("+a\r\n");
    const { apply, calls } = fakeApply([
      { rc: 7, out: "oops", err: "error: patch failed" },
      { rc: 2, out: "", err: "error: lf refused" },
    ]);
    const result = applyPatchBytes(apply, bytes);
    expect(calls.length).toBe(2);
    expect(result.rc).toBe(7);
    expect(result.out).toBe("oops");
    expect(result.err.endsWith("note: the LF-normalized copy was refused too")).toBe(true);
    expect(result.err).toBe("error: patch failed\nnote: the LF-normalized copy was refused too");
  });

  test("both refused with empty stderr: err is built from first attempt\u0027s stdout", () => {
    const { apply } = fakeApply([
      { rc: 1, out: "stdout only", err: "" },
      { rc: 1, out: "", err: "nope" },
    ]);
    const result = applyPatchBytes(apply, Buffer.from("+a\r\n"));
    expect(result.err).toBe("stdout only\nnote: the LF-normalized copy was refused too");
  });

  test("LF-only input calls apply exactly once even when refused", () => {
    const { apply, calls } = fakeApply([{ rc: 1, out: "", err: "boom" }]);
    const result = applyPatchBytes(apply, Buffer.from("+a\n"));
    expect(calls.length).toBe(1);
    expect(result).toEqual({ rc: 1, out: "", err: "boom" });
  });
});
