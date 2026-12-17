// Shared CLI-argument parsing for scripts/ entrypoints — the single parsing
// convention in this repo's scripts. Every entrypoint that reads command-line
// flags builds its grammar from @optique combinators and resolves it through
// runCli(); no entrypoint slices Bun.argv/process.argv by hand.
//
// runCli() wires the parser to @optique/run's runner, which defaults to
// `process.argv.slice(2)`, supports both `--flag value` and `--flag=value`,
// rejects unknown options, and provides built-in `--help`/`-h` listing every
// option. Parse errors exit with `errorExitCode` (default 1) after printing
// the usage line — matching the repo's 0-success/1-usage-error convention.

import { message } from "@optique/core/message";
import { optional, withDefault } from "@optique/core/modifiers";
import type { Parser } from "@optique/core/parser";
import { option } from "@optique/core/primitives";
import type { ValueParser, ValueParserResult } from "@optique/core/valueparser";
import { float, string } from "@optique/core/valueparser";
import { run, type RunOptions } from "@optique/run";

/**
 * Parse this entrypoint's CLI arguments and return the parsed value.
 * Exits the process on `--help` (0) or a parse error (`errorExitCode`).
 */
export function runCli<T>(parser: Parser<"sync", T, unknown>, options: RunOptions = {}): T {
  return run(parser, { help: "option", ...options });
}

/** Value parser accepting any finite number. */
function finiteNumber(
  metavar: ValueParser<"sync", number>["metavar"],
  extra: string,
): ValueParser<"sync", number> {
  return {
    mode: "sync",
    metavar,
    parse(input: string): ValueParserResult<number> {
      const value = input.trim() === "" ? Number.NaN : Number(input);
      if (!Number.isFinite(value)) {
        return { success: false, error: message`${extra} must be a finite number, got ${input}` };
      }

      return { success: true, value };
    },
    format: (value: number): string => String(value),
    placeholder: 0,
  };
}

/** Positive finite number (`> 0`), as the bench flags required. */
export function positiveNumber(
  metavar: ValueParser<"sync", number>["metavar"] = "NUM",
): ValueParser<"sync", number> {
  const base = finiteNumber(metavar, "the value");
  return {
    mode: "sync",
    metavar,
    parse(input: string): ValueParserResult<number> {
      const parsed = base.parse(input);
      if (!parsed.success) return parsed;
      if (parsed.value <= 0) {
        return { success: false, error: message`must be a positive number, got ${input}` };
      }

      return parsed;
    },
    format: base.format,
    placeholder: 0,
  };
}

/** Non-negative finite number (`>= 0`), e.g. idle hours. */
export function nonNegativeNumber(
  metavar: ValueParser<"sync", number>["metavar"] = "NUM",
): ValueParser<"sync", number> {
  const base = finiteNumber(metavar, "the value");
  return {
    mode: "sync",
    metavar,
    parse(input: string): ValueParserResult<number> {
      const parsed = base.parse(input);
      if (!parsed.success) return parsed;
      if (parsed.value < 0) {
        return { success: false, error: message`must be >= 0, got ${input}` };
      }

      return parsed;
    },
    format: base.format,
    placeholder: 0,
  };
}

/** Boolean `--dry-run` flag (present in several maintenance scripts). */
export function dryRunFlag() {
  return option("--dry-run", { description: message`Show what would happen without doing it.` });
}

/** `--url` for the llm-bench chat endpoints, with the stock default. */
export function urlOption() {
  return withDefault(
    option("--url", string(), {
      description: message`Base URL of the honkbox chat-completions endpoint.`,
    }),
    "http://127.0.0.1:8080",
  );
}

/** Optional `--model` slug passed through to chat-completion requests. */
export function modelOption() {
  return optional(
    option("--model", string(), { description: message`Model slug for the request body.` }),
  );
}

/** `--max-tokens` with a per-script default. */
export function maxTokensOption(defaultValue: number) {
  return withDefault(
    option("--max-tokens", positiveNumber(), {
      description: message`Maximum completion tokens per request.`,
    }),
    defaultValue,
  );
}

export interface KldGateFlags {
  maxKld: number;
  minCovered: number;
}

/** Shared `--max-kld` / `--min-covered` flags of the parity gate scripts. */
export function kldGateOptions(defaultMaxKld: number) {
  return {
    maxKld: withDefault(
      option("--max-kld", float(), { description: message`KLD gate threshold.` }),
      defaultMaxKld,
    ),
    minCovered: withDefault(
      option("--min-covered", float(), {
        description: message`Minimum covered softmax mass (gate fails closed below it).`,
      }),
      0.95,
    ),
  };
}
