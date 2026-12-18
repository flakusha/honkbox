import { describe, expect, test } from "bun:test";
import { duplicateSymbols, explicitTests, section } from "./check-default-link";

describe("section", () => {
  test("extracts a table body up to the next header", () => {
    const src = [
      "[workspace]",
      "members = [\"crates/a\", \"crates/b\"]",
      "",
      "[workspace.dependencies]",
      "serde = \"1\"",
    ].join("\n");

    expect(section(src, "[workspace]")).toBe("members = [\"crates/a\", \"crates/b\"]\n");
  });

  test("matches headers with surrounding whitespace and returns empty when absent", () => {
    const src = ["  [package]  ", "name = \"honkbox\"", "[dependencies]"].join("\n");

    expect(section(src, "[package]")).toBe("name = \"honkbox\"");
    expect(section(src, "[missing]")).toBe("");
  });

  test("returns empty when the header is only an array-table prefix", () => {
    const src = ["[[test]]", "name = \"smoke\""].join("\n");

    expect(section(src, "[test]")).toBe("");
  });
});

describe("explicitTests", () => {
  test("collects names from multiple [[test]] tables", () => {
    const src = [
      "[package]",
      "name = \"honkbox-server\"",
      "",
      "[[test]]",
      "name = \"capabilities\"",
      "",
      "[[test]]",
      "name = \"integration\"",
      "harness = false",
    ].join("\n");

    expect(explicitTests(src)).toEqual(["capabilities", "integration"]);
  });

  test("ignores names outside [[test]] tables and stops at later headers", () => {
    const src = [
      "[package]",
      "name = \"not-a-test\"",
      "",
      "[[test]]",
      "name = \"real\"",
      "",
      "[dependencies]",
      "name = \"dependency\"",
      "",
      "[[bin]]",
      "name = \"binary\"",
    ].join("\n");

    expect(explicitTests(src)).toEqual(["real"]);
  });

  test("ignores name keys not at the start of a table value", () => {
    const src = ["[[test]]", "description = \"name = \\\"fake\\\"\""].join("\n");

    expect(explicitTests(src)).toEqual([]);
  });
});

describe("duplicateSymbols", () => {
  test("extracts symbols from lld, Apple ld, and GNU ld diagnostics", () => {
    const log = [
      "ld.lld: error: duplicate symbol: ggml_vec_dot",
      "duplicate symbol '_ggml_init' in:",
      "libggml.a(ggml.o): multiple definition of `ggml_backend_alloc'",
      "other linker noise",
    ].join("\n");

    expect(duplicateSymbols(log)).toEqual([
      "ggml_backend_alloc",
      "ggml_init",
      "ggml_vec_dot",
    ]);
  });

  test("extracts multiple-definition symbols, deduplicated and sorted", () => {
    const log = [
      "ld.lld: error: duplicate symbol: zeta_symbol",
      "multiple definition of `alpha_symbol'",
      "ld.lld: error: duplicate symbol: zeta_symbol",
      "multiple definition of `beta_symbol`",
      "multiple definition of `alpha_symbol'",
      "unrelated linker error",
    ].join("\n");

    expect(duplicateSymbols(log)).toEqual([
      "alpha_symbol",
      "beta_symbol",
      "zeta_symbol",
    ]);
  });

  test("returns an empty list when the log has no duplicate-symbol lines", () => {
    const log = [
      "error: linking with `cc` failed: exit status: 1",
      "note: duplicate symbols are not reported here",
    ].join("\n");

    expect(duplicateSymbols(log)).toEqual([]);
  });
});
