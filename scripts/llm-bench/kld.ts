// KLD gate for `honkbox logits` dumps (TASK-vendor-patch-stack-layering-kld-gate).
//
// Compares two top-k logits dumps — baseline (unpatched build) vs candidate
// (patched build) — step by step over a fixed greedy prompt, and exits 1 when
// the candidate's numerics drift beyond the gate.
//
// The dump is top-k only: `honkbox logits` records, per step, the ids+logits
// of the k highest-probability tokens. A full softmax over the vocabulary is
// therefore impossible, so the divergence is computed over the UNION of the
// two sides' top-k ids with an explicit, conservative remainder model:
//
// - For each side, any union id missing from that side's top-k is assigned
//   that side's LOWEST known logit. A missing token is strictly less
//   probable than the side's k-th entry, so its true logit is <= the minimum
//   known logit; substituting the minimum is an upper bound on its mass and
//   never inflates the divergence beyond what the dump can support.
// - Both sides are softmaxed over the same union vector, so probabilities are
//   directly comparable.
// - `covered` reports 1 - sum of the substituted-missing mass per side: how
//   much of the comparison rests on measured logits rather than the bound.
//   If either side's covered mass drops below --min-covered the gate fails
//   CLOSED (the dumps are too narrow to certify numerics), even at KLD 0.
//
// --max-kld defaults to 0.05, PROVISIONAL until stock-vs-stock noise is
// measured on lavapipe (research §3.4: rdna-boosts' threshold is unverified).
//
// Usage:
//   bun scripts/llm-bench/kld.ts --baseline base.json --candidate cand.json \
//     [--step N] [--max-kld 0.05] [--min-covered 0.95]
//
import { object } from "@optique/core/constructs";
import { optional } from "@optique/core/modifiers";
import { option } from "@optique/core/primitives";
import { integer, string } from "@optique/core/valueparser";
import { kldGateOptions, runCli } from "../lib/cli";

// Exit codes: 0 = pass, 1 = gate failure (KLD too high OR low coverage OR
// structurally incomparable dumps).

interface LogitsStep {
  sampled: number;
  top_k: Array<[number, number]>;
}

export interface LogitsDump {
  backend_id: string;
  model: string;
  n_vocab: number;
  prompt_hash: string;
  prompt_tokens: number;
  steps: LogitsStep[];
  top_k: number;
}

interface StepKld {
  step: number;
  kld: number;
  coveredBaseline: number;
  coveredCandidate: number;
}

export interface KldOptions {
  maxKld: number;
  minCovered: number;
}

export interface KldResult {
  steps: StepKld[];
  meanKld: number;
  maxKld: number;
  minCovered: number;
  pass: boolean;
  failures: string[];
}

function parseDump(text: string, label: string): LogitsDump {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (error) {
    throw new Error(
      `${label}: not valid JSON: ${error instanceof Error ? error.message : String(error)}`,
      { cause: error },
    );
  }

  const dump = parsed as LogitsDump;
  if (!Array.isArray(dump.steps) || dump.steps.length === 0) {
    throw new Error(`${label}: no steps`);
  }

  if (typeof dump.prompt_hash !== "string") {
    throw new Error(`${label}: missing prompt_hash`);
  }

  for (const [index, step] of dump.steps.entries()) {
    if (!Array.isArray(step.top_k) || step.top_k.length === 0) {
      throw new Error(`${label}: step ${index} has empty top_k`);
    }
  }

  return dump;
}

function softmax(vector: number[]): number[] {
  const ceiling = Math.max(...vector);
  const exponentials = vector.map((value) => Math.exp(value - ceiling));
  const sum = exponentials.reduce((total, value) => total + value, 0);
  return exponentials.map((value) => value / sum);
}

// KLD between one pair of steps over the union of their top-k ids, with the
// remainder model documented at the top of this file. Exported for tests.
export function stepKld(baseline: LogitsStep, candidate: LogitsStep, index: number): StepKld {
  const ids = new Set<number>();
  for (const [id] of baseline.top_k) ids.add(id);
  for (const [id] of candidate.top_k) ids.add(id);
  const union = [...ids].sort((a, b) => a - b);

  const fill = (step: LogitsStep): { logits: number[]; floor: number; } => {
    let floor = Number.POSITIVE_INFINITY;
    const known = new Map<number, number>();
    for (const [id, logit] of step.top_k) {
      known.set(id, logit);
      if (logit < floor) floor = logit;
    }

    const logits = union.map((id) => known.get(id) ?? floor);
    return { logits, floor };
  };

  const base = fill(baseline);
  const cand = fill(candidate);
  const baseProb = softmax(base.logits);
  const candProb = softmax(cand.logits);

  // Covered mass = 1 - the mass carried by substituted (missing) entries.
  let baseSubstituted = 0;
  let candSubstituted = 0;
  for (const [slot, id] of union.entries()) {
    if (!baseline.top_k.some(([knownId]) => knownId === id)) baseSubstituted += baseProb[slot]!;
    if (!candidate.top_k.some(([knownId]) => knownId === id)) candSubstituted += candProb[slot]!;
  }

  const coveredBaseline = 1 - baseSubstituted;
  const coveredCandidate = 1 - candSubstituted;

  let kld = 0;
  for (const [slot, prob] of baseProb.entries()) {
    if (prob > 0) kld += prob * Math.log(prob / candProb[slot]!);
  }

  return { step: index, kld, coveredBaseline, coveredCandidate };
}

export function kldGate(
  baseline: LogitsDump,
  candidate: LogitsDump,
  options: KldOptions,
): KldResult {
  const failures: string[] = [];
  if (baseline.prompt_hash !== candidate.prompt_hash) {
    failures.push(`prompt_hash mismatch: ${baseline.prompt_hash} vs ${candidate.prompt_hash}`);
  }

  if (baseline.model !== candidate.model) {
    failures.push(`model mismatch: ${baseline.model} vs ${candidate.model}`);
  }

  if (baseline.n_vocab !== candidate.n_vocab) {
    failures.push(`n_vocab mismatch: ${baseline.n_vocab} vs ${candidate.n_vocab}`);
  }

  if (baseline.steps.length !== candidate.steps.length) {
    failures.push(`step count mismatch: ${baseline.steps.length} vs ${candidate.steps.length}`);
  }

  const count = Math.min(baseline.steps.length, candidate.steps.length);
  const steps: StepKld[] = [];
  for (let index = 0; index < count; index += 1) {
    steps.push(stepKld(baseline.steps[index]!, candidate.steps[index]!, index));
  }

  const meanKld = steps.length === 0
    ? 0
    : steps.reduce((total, step) => total + step.kld, 0) / steps.length;

  const maxStepKld = steps.reduce((max, step) => Math.max(max, step.kld), 0);
  if (maxStepKld > options.maxKld) {
    failures.push(
      `max-step KLD ${maxStepKld.toFixed(6)} exceeds --max-kld ${options.maxKld}`,
    );
  }

  const minCovered = steps.reduce(
    (min, step) => Math.min(min, step.coveredBaseline, step.coveredCandidate),
    Number.POSITIVE_INFINITY,
  );

  if (meanKld > options.maxKld) {
    failures.push(`mean KLD ${meanKld.toFixed(6)} exceeds --max-kld ${options.maxKld}`);
  }

  if (minCovered < options.minCovered) {
    failures.push(
      `covered mass ${
        minCovered.toFixed(6)
      } below --min-covered ${options.minCovered} (fail-closed)`,
    );
  }

  return {
    steps,
    meanKld,
    maxKld: maxStepKld,
    minCovered: Number.isFinite(minCovered) ? minCovered : 0,
    pass: failures.length === 0,
    failures,
  };
}

function printTable(result: KldResult): void {
  console.log("step      kld        covered(base)  covered(cand)");
  for (const step of result.steps) {
    console.log(
      `${String(step.step).padEnd(9)} ${step.kld.toFixed(6).padEnd(10)} ${
        step.coveredBaseline.toFixed(6).padEnd(14)
      } ${step.coveredCandidate.toFixed(6)}`,
    );
  }

  console.log(
    `mean kld  ${result.meanKld.toFixed(6)}  max-step kld ${
      result.maxKld.toFixed(6)
    }  min covered ${result.minCovered.toFixed(6)}`,
  );
}

async function main(): Promise<number> {
  const args = runCli(
    object({
      baseline: option("--baseline", string({ metavar: "DUMP.json" })),
      candidate: option("--candidate", string({ metavar: "DUMP.json" })),
      step: optional(option("--step", integer({ metavar: "N" }))),
      ...kldGateOptions(0.05),
    }),
    { programName: "bun scripts/llm-bench/kld.ts", errorExitCode: 2 },
  );

  const options: KldOptions = { maxKld: args.maxKld, minCovered: args.minCovered };
  const baseline = parseDump(await Bun.file(args.baseline).text(), `baseline ${args.baseline}`);
  const candidate = parseDump(
    await Bun.file(args.candidate).text(),
    `candidate ${args.candidate}`,
  );

  const stepFilter = args.step !== undefined ? String(args.step) : undefined;
  if (stepFilter !== undefined) {
    const wanted = Number(stepFilter);
    baseline.steps = baseline.steps.slice(wanted, wanted + 1);
    candidate.steps = candidate.steps.slice(wanted, wanted + 1);
    if (baseline.steps.length === 0 || candidate.steps.length === 0) {
      console.error(`--step ${wanted}: out of range`);
      return 2;
    }
  }

  const result = kldGate(baseline, candidate, options);
  printTable(result);
  for (const failure of result.failures) console.error(`FAIL: ${failure}`);
  console.log(result.pass ? "KLD gate: PASS" : "KLD gate: FAIL");
  return result.pass ? 0 : 1;
}

if (import.meta.main) {
  process.exit(await main());
}
