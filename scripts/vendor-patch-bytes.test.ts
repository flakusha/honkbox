import { describe, expect, test } from "bun:test";
import {
  applyPatchBytes,
  type GitApply,
  type GitResult,
  patchCandidates,
  planCratePatch,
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
  test("LF-only bytes produce the raw candidate plus the CRLF copy, equal to LF→CRLF normalization", () => {
    const bytes = Buffer.from("diff --git a/x b/x\n+let a = 1;\n");
    const { raw, crlf, lf } = patchCandidates(bytes);
    expect(Buffer.compare(raw, bytes)).toBe(0);
    expect(lf).toBeUndefined();
    const expected = Buffer.from(bytes.toString("binary").replace(/\n/g, "\r\n"), "binary");
    expect(crlf).toBeDefined();
    expect(Buffer.compare(crlf!, expected)).toBe(0);
    expect(crlf!.includes(0x0d)).toBe(true);
    expect(crlf!.length).toBe(bytes.length + 2);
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

  test("LF patch refused against CRLF target: fallback call gets the CRLF copy and its result wins", () => {
    const bytes = Buffer.from("+a\n+b\n");
    const { apply, calls } = fakeApply([
      { rc: 1, out: "", err: "error: patch does not apply" },
      { rc: 0, out: "applied crlf", err: "" },
    ]);
    const result = applyPatchBytes(apply, bytes);
    expect(calls.length).toBe(2);
    const expected = Buffer.from(bytes.toString("binary").replace(/\n/g, "\r\n"), "binary");
    expect(Buffer.compare(calls[1]!, expected)).toBe(0);
    expect(result).toEqual({ rc: 0, out: "applied crlf", err: "" });
  });

  test("LF patch refused twice: first attempt's rc/out plus the exact CRLF refusal note", () => {
    const { apply, calls } = fakeApply([
      { rc: 7, out: "oops", err: "error: patch failed" },
      { rc: 2, out: "", err: "error: crlf refused" },
    ]);
    const result = applyPatchBytes(apply, Buffer.from("+a\n"));
    expect(calls.length).toBe(2);
    expect(result.rc).toBe(7);
    expect(result.out).toBe("oops");
    expect(result.err).toBe("error: patch failed\nnote: the CRLF-normalized copy was refused too");
  });
});

describe("planCratePatch", () => {
  const ok = { rc: 0, out: "", err: "" };
  const no = { rc: 1, out: "", err: "error: patch failed" };
  const rev = () => no;
  const fwd = () => ok;

  test("missing target tree defers without probing", () => {
    let probes = 0;
    const plan = planCratePatch(
      () => {
        probes++;
        return no;
      },
      () => {
        probes++;
        return no;
      },
      false,
      false,
    );
    expect(plan.action).toBe("defer");
    expect(probes).toBe(0);
  });

  test("reverse-applying patch skips (already applied)", () => {
    let forwardProbes = 0;
    const plan = planCratePatch(
      () => ok,
      () => {
        forwardProbes++;
        return ok;
      },
      true,
      false,
    );
    expect(plan.action).toBe("skip");
    expect(forwardProbes).toBe(0);
  });

  test("ready, unapplied, forward-applicable patch applies (first sweep or deferred second sweep)", () => {
    const plan = planCratePatch(rev, fwd, true, false);
    expect(plan.action).toBe("apply");
  });

  test("inside the applied prefix, a patch that neither reverse- nor forward-checks is shadowed-applied: skip", () => {
    const plan = planCratePatch(rev, () => no, true, true);
    expect(plan.action).toBe("skip");
  });

  test("inside the applied prefix, a missed predecessor that forward-checks applies (late-landed target)", () => {
    const plan = planCratePatch(rev, fwd, true, true);
    expect(plan.action).toBe("apply");
  });
});
