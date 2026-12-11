import { describe, expect, test } from "bun:test";
import { splitDocArg } from "./docs";

describe("splitDocArg", () => {
  test("splits path from query/fragment suffix", () => {
    expect(splitDocArg("guide/configuration.md#models")).toEqual({
      path: "guide/configuration.md",
      suffix: "#models",
    });
    expect(splitDocArg("guide/configuration.md?plain=1")).toEqual({
      path: "guide/configuration.md",
      suffix: "?plain=1",
    });
  });

  test("keeps a plain path intact", () => {
    expect(splitDocArg("guide/configuration.md")).toEqual({
      path: "guide/configuration.md",
      suffix: "",
    });
  });
});
