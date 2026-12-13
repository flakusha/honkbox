// Ash vs llama.cpp parity gate for `honkbox logits` dumps
// (TASK-ash-llm-kld-parity, TASK-ash-llm-token-agreement).
//
// Opt-in and GPU-required: no model is downloaded, the artifact comes from the
// operator (`--model` or `HONKBOX_ASH_QWEN35_MODEL`). Three dumps are taken on
// the SAME GGUF + prompt + `--top-k` + `--max-tokens`:
//
// 1. `llama-cpp` twice  — stock-vs-stock noise calibration. Greedy logits are
//    deterministic per build, so byte-identical dumps give noise 0; anything
//    else is measured with `kld.ts` and reported.
// 2. `ash` once         — the candidate under test.
//
// Gates (all fail closed):
// - KLD: `kld.ts` gate between the llama.cpp baseline and the Ash dump under
//   `--max-kld` (default: CALIBRATED_KLD_BOUND below, must be >= measured noise).
// - Token agreement: the greedy `steps[].sampled` sequences are compared.
//   Exact equality passes. A divergence is accepted only as a float-drift
//   case, i.e. when the KLD gate passes on the common prefix; the first
//   diverging step is reported. Any structural mismatch fails.
//
// Usage:
//   bun scripts/llm-bench/ash-parity.ts --model <file.gguf> [--prompt <file|text>]
//     [--top-k 20] [--max-tokens 16] [--max-kld K] [--min-covered 0.95]
//     [--out-dir <dir>] [--bin <honkbox>]
// Env: HONKBOX_ASH_QWEN35_MODEL (default --model), HONKBOX_BIN (default binary),
//      HONKBOX_LLM_PARITY_PROMPT (default --prompt).
// Pick one GPU with GGML_VK_VISIBLE_DEVICES=<index>.
//
// Exit codes: 0 = pass, 1 = gate failure or Ash decode unavailable, 2 = usage.

import { object } from "@optique/core/constructs";
import { optional, withDefault } from "@optique/core/modifiers";
import { option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { spawn } from "node:child_process";
import { kldGateOptions, positiveNumber, runCli } from "../lib/cli";
import { kldGate, type KldResult } from "./kld";
import type { KldOptions, LogitsDump } from "./kld";

// Default KLD bound. Calibrated 2026-12-03 on one RX 7900 XTX with a
/// Qwen3.5-9B Q4_K_M GGUF, 20-token prompt, top-k 20, 16 steps: two
/// `llama-cpp` dumps were byte-identical (stock-vs-stock noise 0.000000), so
/// the bound is the harness floor, not measured noise. Re-calibrate whenever
/// the llama.cpp pin or the KV type changes.
export const CALIBRATED_KLD_BOUND = 0.05;
const DEFAULT_PROMPT = new URL("./kld-prompt.txt", import.meta.url).pathname;
// Placeholder for a failed run whose `--out` was never written; never gated.
const EMPTY_DUMP: LogitsDump = {
  backend_id: "",
  model: "",
  n_vocab: 0,
  prompt_hash: "",
  prompt_tokens: 0,
  steps: [],
  top_k: 0,
};

export type TokenAgreement =
  | { kind: "exact"; tokens: number; }
  | { kind: "kld-bounded-drift"; tokens: number; firstDivergence: number; }
  | { kind: "mismatch"; reason: string; };

/// Compare two greedy `steps[].sampled` sequences.
export function tokenAgreement(
  baseline: LogitsDump,
  candidate: LogitsDump,
  kld: KldResult,
): TokenAgreement {
  const base = baseline.steps.map((step) => step.sampled);
  const other = candidate.steps.map((step) => step.sampled);
  if (base.length === 0 || other.length === 0) {
    return { kind: "mismatch", reason: `empty sequence: ${base.length} vs ${other.length}` };
  }

  let first = -1;
  for (let index = 0; index < Math.min(base.length, other.length); index += 1) {
    if (base[index] !== other[index]) {
      first = index;
      break;
    }
  }

  if (first === -1 && base.length === other.length) {
    return { kind: "exact", tokens: base.length };
  }

  const divergence = first === -1 ? Math.min(base.length, other.length) : first;
  return kld.pass
    ? { kind: "kld-bounded-drift", tokens: divergence, firstDivergence: divergence }
    : {
      kind: "mismatch",
      reason: `sampled tokens diverge at step ${divergence} outside the KLD bound`,
    };
}

interface Run {
  exitCode: number | null;
  stdout: string;
  stderr: string;
}

function dumpCommand(
  bin: string,
  model: string,
  prompt: string,
  backend: string,
  topK: number,
  maxTokens: number,
  out: string,
): string[] {
  return [
    bin,
    "logits",
    "--model",
    model,
    "--prompt",
    prompt,
    "--llm-backend",
    backend,
    "--top-k",
    String(topK),
    "--max-tokens",
    String(maxTokens),
    "--out",
    out,
  ];
}

function runDump(args: string[]): Promise<Run> {
  const { promise, resolve, reject } = Promise.withResolvers<Run>();
  const child = spawn(args[0]!, args.slice(1), { stdio: ["ignore", "pipe", "pipe"] });
  let stdout = "";
  let stderr = "";
  child.stdout.on("data", (chunk: Buffer) => {
    stdout += chunk.toString();
  });

  child.stderr.on("data", (chunk: Buffer) => {
    stderr += chunk.toString();
  });

  child.on("error", reject);
  child.on("close", (exitCode) => resolve({ exitCode, stdout, stderr }));
  return promise;
}

async function readDump(path: string, label: string): Promise<LogitsDump> {
  const text = await Bun.file(path).text();
  try {
    return JSON.parse(text) as LogitsDump;
  } catch (error) {
    throw new Error(
      `${label}: not valid JSON: ${error instanceof Error ? error.message : String(error)}`,
      {
        cause: error,
      },
    );
  }
}

function usage(): number {
  console.error(
    "usage: ash-parity.ts --model <file.gguf> [--prompt <file|text>] [--top-k K] "
      + "[--max-tokens N] [--max-kld K] [--min-covered C] [--out-dir D] [--bin <honkbox>]",
  );

  return 2;
}

async function main(): Promise<number> {
  const args = runCli(
    object({
      model: optional(option("--model", string({ metavar: "FILE" }))),
      prompt: optional(option("--prompt", string({ metavar: "FILE|TEXT" }))),
      topK: withDefault(option("--top-k", positiveNumber("K")), 20),
      maxTokens: withDefault(option("--max-tokens", positiveNumber("N")), 16),
      ...kldGateOptions(CALIBRATED_KLD_BOUND),
      outDir: optional(option("--out-dir", string({ metavar: "DIR" }))),
      bin: optional(option("--bin", string({ metavar: "HONKBOX" }))),
    }),
    { programName: "bun scripts/llm-bench/ash-parity.ts", errorExitCode: 2 },
  );

  const model = args.model ?? process.env.HONKBOX_ASH_QWEN35_MODEL;
  if (model === undefined) return usage();
  const prompt = args.prompt ?? process.env.HONKBOX_LLM_PARITY_PROMPT ?? DEFAULT_PROMPT;
  const topK = args.topK;
  const maxTokens = args.maxTokens;
  const options: KldOptions = { maxKld: args.maxKld, minCovered: args.minCovered };
  const outDir = args.outDir ?? `${process.cwd()}/.tmp/ash-llm-parity`;
  const bin = args.bin ?? process.env.HONKBOX_BIN ?? "honkbox";
  await Bun.write(`${outDir}/.keep`, "");

  // One `honkbox logits` dump; `dump` is read only after a zero exit.
  const dump = async (name: string, backend: string): Promise<{ run: Run; dump: LogitsDump; }> => {
    const out = `${outDir}/${name}.json`;
    const run = await runDump(dumpCommand(bin, model, prompt, backend, topK, maxTokens, out));
    if (run.exitCode !== 0) return { run, dump: await readDump(out, name).catch(() => EMPTY_DUMP) };
    return { run, dump: await readDump(out, name) };
  };

  // 1. Stock-vs-stock calibration.
  const base = await dump("llama-cpp-a", "llama-cpp");
  if (base.run.exitCode !== 0) {
    console.error(`FAIL: llama.cpp baseline failed:\n${base.run.stderr}`);
    return 1;
  }

  const again = await dump("llama-cpp-b", "llama-cpp");
  if (again.run.exitCode !== 0) {
    console.error(`FAIL: llama.cpp calibration rerun failed:\n${again.run.stderr}`);
    return 1;
  }

  const byteIdentical = (await Bun.file(`${outDir}/llama-cpp-a.json`).text())
    === (await Bun.file(`${outDir}/llama-cpp-b.json`).text());

  const noise = byteIdentical ? 0 : kldGate(base.dump, again.dump, options).maxKld;
  console.log(
    `calibration: llama.cpp vs llama.cpp ${
      byteIdentical ? "byte-identical" : "NOT identical"
    }, noise KLD ${noise.toFixed(6)}`,
  );

  if (noise > options.maxKld) {
    console.error(`FAIL: measured noise ${noise.toFixed(6)} exceeds --max-kld ${options.maxKld}`);
    return 1;
  }

  // 2. Ash candidate.
  const ash = await dump("ash", "ash");
  if (ash.run.exitCode !== 0) {
    console.error(
      `FAIL: Ash decode unavailable on this artifact/build:\n${ash.run.stderr.trim()}`,
    );

    return 1;
  }

  const kld = kldGate(base.dump, ash.dump, options);
  for (const step of kld.steps) {
    console.log(
      `step ${String(step.step).padEnd(4)} kld ${step.kld.toFixed(6).padEnd(10)} covered ${
        step.coveredBaseline.toFixed(6)
      } / ${step.coveredCandidate.toFixed(6)}`,
    );
  }

  console.log(
    `mean kld ${kld.meanKld.toFixed(6)}  max-step kld ${kld.maxKld.toFixed(6)}  min covered ${
      kld.minCovered.toFixed(6)
    }`,
  );

  for (const failure of kld.failures) console.error(`FAIL: ${failure}`);
  const tokens = tokenAgreement(base.dump, ash.dump, kld);
  const tokenLine = (() => {
    switch (tokens.kind) {
      case "exact":
        return `token agreement: exact over ${tokens.tokens} steps`;
      case "kld-bounded-drift":
        return `token agreement: drift at step ${tokens.firstDivergence} (${tokens.tokens} agreeing steps), within the KLD bound`;
      case "mismatch":
        return `token agreement: FAIL: ${tokens.reason}`;
    }
  })();

  console.log(tokenLine);
  const pass = kld.pass && tokens.kind !== "mismatch";
  console.log(pass ? "Ash parity gate: PASS" : "Ash parity gate: FAIL");
  return pass ? 0 : 1;
}

if (import.meta.main) {
  process.exit(await main());
}
