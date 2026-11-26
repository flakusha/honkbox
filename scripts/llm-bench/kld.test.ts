import { describe, expect, test } from "bun:test";

import { kldGate, stepKld } from "./kld";
import type { KldOptions, LogitsDump } from "./kld";

// Deterministic fixtures built in-test: no model, no network.
function dump(stepLists: Array<Array<[number, number]>>): LogitsDump {
  return {
    backend_id: "llama-cpp-vulkan",
    model: "tiny.gguf",
    n_vocab: 128,
    prompt_hash: "abc123",
    prompt_tokens: 4,
    steps: stepLists.map((top_k) => ({ sampled: 0, top_k })),
    top_k: 5,
  };
}

const OPTIONS: KldOptions = { maxKld: 0.05, minCovered: 0.95 };

const SAME: Array<Array<[number, number]>> = [
  [[7, 12.0], [3, 9.0], [11, 4.0], [5, 1.0], [2, -2.0]],
  [[7, 10.5], [9, 8.25], [1, 2.0], [4, 0.5], [6, -1.0]],
];

// Tiny perturbation of SAME: shifts probability mass well inside the gate.
const NEAR: Array<Array<[number, number]>> = [
  [[7, 11.9], [3, 9.0], [11, 4.0], [5, 1.0], [2, -2.0]],
  [[7, 10.4], [9, 8.25], [1, 2.0], [4, 0.5], [6, -1.0]],
];

// A different token wins by a landslide: KLD far above any sane gate.
const DIFFERENT: Array<Array<[number, number]>> = [
  [[7, -5.0], [3, -9.0], [11, -14.0], [5, -21.0], [2, -22.0]],
  [[9, 12.0], [3, -9.0], [11, -14.0], [5, -21.0], [2, -22.0]],
];

describe("stepKld", () => {
  test("identical steps give exactly zero", () => {
    const step = { sampled: 0, top_k: SAME[0]! };
    const result = stepKld(step, step, 0);
    expect(result.kld).toBe(0);
    expect(result.coveredBaseline).toBe(1);
    expect(result.coveredCandidate).toBe(1);
  });

  test("disjoint top-k sets stay comparable (remainder bound)", () => {
    // Floor logits sit close to the max so the substituted mass is large.
    const a = { sampled: 0, top_k: [[1, 10], [2, 9.5]] as Array<[number, number]> };
    const b = { sampled: 0, top_k: [[3, 10], [4, 9.5]] as Array<[number, number]> };
    const result = stepKld(a, b, 0);
    // Fully disjoint: the missing-side mass is substituted with the floor
    // logit, so covered mass is far below 1 and reported for the gate.
    expect(result.kld).toBeGreaterThan(0);
    expect(result.coveredBaseline).toBeLessThan(0.95);
    expect(result.coveredCandidate).toBeLessThan(0.95);
    expect(Number.isFinite(result.kld)).toBe(true);
  });
});

describe("kldGate", () => {
  test("identical dumps pass with zero KLD", () => {
    const result = kldGate(dump(SAME), dump(SAME), OPTIONS);
    expect(result.meanKld).toBe(0);
    expect(result.maxKld).toBe(0);
    expect(result.pass).toBe(true);
    expect(result.failures).toEqual([]);
  });

  test("small perturbation passes at the provisional gate", () => {
    const result = kldGate(dump(SAME), dump(NEAR), OPTIONS);
    expect(result.meanKld).toBeGreaterThan(0);
    expect(result.meanKld).toBeLessThan(OPTIONS.maxKld);
    expect(result.pass).toBe(true);
  });

  test("token swap fails the KLD ceiling", () => {
    const result = kldGate(dump(SAME), dump(DIFFERENT), OPTIONS);
    expect(result.pass).toBe(false);
    expect(result.failures.some((failure) => failure.includes("--max-kld"))).toBe(true);
  });

  test("low covered mass fails closed even with zero KLD", () => {
    // Identical dumps but a narrow top-k next to a wide union: with top_k=1
    // per side and disjoint ids, both sides' covered mass collapses below the
    // threshold while KLD is symmetric and bounded.
    const narrow = dump([[[7, 12.0]], [[9, 8.0]]]);
    const result = kldGate(narrow, dump([[[9, 12.0]], [[7, 8.0]]]), OPTIONS);
    expect(result.failures.some((failure) => failure.includes("--min-covered"))).toBe(true);
    expect(result.pass).toBe(false);
  });

  test("structurally incomparable dumps fail loudly", () => {
    const other = { ...dump(SAME), prompt_hash: "different" };
    const result = kldGate(dump(SAME), other, OPTIONS);
    expect(result.failures.some((failure) => failure.includes("prompt_hash"))).toBe(true);
    expect(result.pass).toBe(false);
  });

  test("step count mismatch is a named failure", () => {
    const shorter = { ...dump(SAME), steps: dump(SAME).steps.slice(0, 1) };
    const result = kldGate(dump(SAME), shorter, OPTIONS);
    expect(result.failures.some((failure) => failure.includes("step count"))).toBe(true);
  });

  test("one drifting step fails even when the mean stays under the gate", () => {
    const steady = [[7, 12], [3, 0], [11, 0], [5, 0], [2, 0]] as Array<[number, number]>;
    const flipped = [[3, 12], [7, -12], [11, -13], [5, -14], [2, -15]] as Array<[number, number]>;
    const baseline = Array.from({ length: 600 }, () => steady);
    const candidate = baseline.map((step, i) => (i === 599 ? flipped : step));
    const result = kldGate(dump(baseline), dump(candidate), OPTIONS);
    expect(result.meanKld).toBeLessThan(OPTIONS.maxKld);
    expect(result.failures.some((failure) => failure.includes("max-step KLD"))).toBe(true);
    expect(result.pass).toBe(false);
  });
});
