import { describe, expect, test } from "bun:test";
import { isAllowed } from "./check-bun-licenses";

describe("check-bun-licenses isAllowed", () => {
  test("single ids follow the allowlist", () => {
    expect(isAllowed("MIT")).toBe(true);
    expect(isAllowed("Python-2.0")).toBe(true);
    expect(isAllowed("GPL-2.0-only")).toBe(false);
    expect(isAllowed("GPL-3.0-only")).toBe(true);
    expect(isAllowed("AGPL-3.0-only")).toBe(false);
  });

  test("OR elects an allowed branch, AND requires every conjunct", () => {
    expect(isAllowed("MIT OR GPL-2.0-only")).toBe(true);
    expect(isAllowed("MIT AND GPL-2.0-only")).toBe(false);
    expect(isAllowed("(MIT OR Apache-2.0) AND (ISC OR GPL-2.0-only)")).toBe(true);
    expect(isAllowed("Apache-2.0 WITH LLVM-exception")).toBe(true);
  });

  test("prototype-chain keys are not allowlisted", () => {
    expect(isAllowed("constructor")).toBe(false);
    expect(isAllowed("__proto__")).toBe(false);
  });

  test("malformed expressions fail closed", () => {
    expect(() => isAllowed("(MIT")).toThrow();
    expect(() => isAllowed("MIT AND")).toThrow();
    expect(() => isAllowed("")).toThrow();
  });
});
