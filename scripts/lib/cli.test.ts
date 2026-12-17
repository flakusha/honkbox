import { formatMessage } from "@optique/core/message";
import type { ValueParserResult } from "@optique/core/valueparser";
import { describe, expect, test } from "bun:test";
import { nonNegativeNumber, positiveNumber } from "./cli.ts";

function unwrapOk(result: ValueParserResult<number>): number {
  expect(result.success).toBe(true);
  if (!result.success) throw new Error("expected success");
  return result.value;
}

function unwrapErr(result: ValueParserResult<number>): string {
  expect(result.success).toBe(false);
  if (result.success) throw new Error("expected failure");
  return formatMessage(result.error);
}

describe("positiveNumber", () => {
  const parser = positiveNumber();

  test.each(["1", "0.5", "1e-3", "2.5", "1e3"])("accepts %s", (input) => {
    expect(unwrapOk(parser.parse(input))).toBe(Number(input));
  });

  test.each(["0", "-0", "-1", "-0.5", "NaN", "Infinity", "-Infinity", "", " ", "abc"])(
    "rejects %j",
    (input) => {
      expect(parser.parse(input).success).toBe(false);
    },
  );

  test("pinpoints the offending input in the range error", () => {
    expect(unwrapErr(parser.parse("0"))).toBe("must be a positive number, got \"0\"");
    expect(unwrapErr(parser.parse("-1"))).toBe("must be a positive number, got \"-1\"");
  });

  test("pinpoints the offending input in the finite error", () => {
    expect(unwrapErr(parser.parse("NaN"))).toBe(
      "\"the value\" must be a finite number, got \"NaN\"",
    );
  });

  test("accepts a custom metavar without changing behaviour", () => {
    expect(unwrapOk(positiveNumber("SECONDS").parse("3"))).toBe(3);
    expect(positiveNumber("SECONDS").parse("0").success).toBe(false);
  });
});

describe("nonNegativeNumber", () => {
  const parser = nonNegativeNumber();

  test.each(["0", "0.0", "1", "0.5", "1e3"])("accepts %s", (input) => {
    expect(unwrapOk(parser.parse(input))).toBe(Number(input));
  });

  test.each(["-0.1", "-1", "-2.5", "NaN", "Infinity", "-Infinity", "", " ", "abc", "1abc", "1,5"])(
    "rejects %j",
    (input) => {
      expect(parser.parse(input).success).toBe(false);
    },
  );

  test("accepts -0 verbatim, distinct from +0", () => {
    expect(1 / unwrapOk(parser.parse("-0"))).toBe(-Infinity);
  });

  test("pinpoints a blank input in the finite error", () => {
    expect(unwrapErr(parser.parse(""))).toBe(
      "\"the value\" must be a finite number, got \"\"",
    );
    expect(unwrapErr(parser.parse(" "))).toBe(
      "\"the value\" must be a finite number, got \" \"",
    );
  });

  test("pinpoints the offending input in the range error", () => {
    expect(unwrapErr(parser.parse("-1"))).toBe("must be >= 0, got \"-1\"");
    expect(unwrapErr(parser.parse("-0.1"))).toBe("must be >= 0, got \"-0.1\"");
  });

  test("pinpoints the offending input in the finite error", () => {
    expect(unwrapErr(parser.parse("Infinity"))).toBe(
      "\"the value\" must be a finite number, got \"Infinity\"",
    );
  });

  test("pinpoints a blank input in the finite error", () => {
    expect(unwrapErr(parser.parse(""))).toBe(
      "\"the value\" must be a finite number, got \"\"",
    );
    expect(unwrapErr(parser.parse(" "))).toBe(
      "\"the value\" must be a finite number, got \" \"",
    );
  });

  test("still parses a real number surrounded by whitespace", () => {
    expect(unwrapOk(parser.parse(" 2 "))).toBe(Number(" 2 "));
  });
});
