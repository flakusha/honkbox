import { describe, expect, test } from "bun:test";
import { resolveRoute } from "./app-shell";

// Same tab set the shell registers in main.ts plus the built-in ids
// `routeFromHash` knows; `resolveRoute` is pure, so no DOM is needed.
const known = ["chat", "docs", "models", "jobs", "downloads"];

describe("resolveRoute", () => {
  test("exact tab id wins and keeps the rest as arg", () => {
    expect(resolveRoute("#/docs/guide/x.md", "", known)).toEqual({
      tab: "docs",
      arg: "guide/x.md",
    });
  });

  test("nested arg segments are preserved verbatim", () => {
    expect(resolveRoute("#/jobs/42/logs", "", known)).toEqual({
      tab: "jobs",
      arg: "42/logs",
    });
  });

  test("exact tab id with no arg yields empty arg", () => {
    expect(resolveRoute("#/docs", "", known)).toEqual({ tab: "docs", arg: "" });
    expect(resolveRoute("#/docs/", "", known)).toEqual({ tab: "docs", arg: "" });
  });

  test("bare pathname is used when the hash is empty", () => {
    expect(resolveRoute("", "/docs/guide/x.md", known)).toEqual({
      tab: "docs",
      arg: "guide/x.md",
    });
    expect(resolveRoute("", "/models", known)).toEqual({ tab: "models", arg: "" });
  });

  test("non-empty hash takes precedence over the pathname", () => {
    expect(resolveRoute("#/jobs/7", "/docs/other.md", known)).toEqual({
      tab: "jobs",
      arg: "7",
    });
  });

  test("unknown first segment falls back to the chat route", () => {
    expect(resolveRoute("#/nonsense/deep/path", "", known)).toEqual({
      tab: "chat",
      arg: "",
    });
  });

  test("a longer segment starting with a tab id does not match that tab", () => {
    // "downloads-extra" !== "downloads": the guard is exact equality.
    expect(resolveRoute("#/downloads-extra", "", known)).toEqual({
      tab: "chat",
      arg: "",
    });
  });

  test("empty hash and empty/root pathname map to chat", () => {
    expect(resolveRoute("", "", known)).toEqual({ tab: "chat", arg: "" });
    expect(resolveRoute("", "/", known)).toEqual({ tab: "chat", arg: "" });
    expect(resolveRoute("#", "", known)).toEqual({ tab: "chat", arg: "" });
  });

  test("empty known set never matches", () => {
    expect(resolveRoute("#/docs/guide/x.md", "", [])).toEqual({
      tab: "chat",
      arg: "",
    });
  });
});
