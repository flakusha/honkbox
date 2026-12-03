import { describe, expect, test } from "bun:test";

import { tokenAgreement } from "./ash-parity";
import { kldGate, type KldResult } from "./kld";
import type { KldOptions, LogitsDump } from "./kld";

// Deterministic fixtures built in-test: no model, no GPU.
function dump(stepLists: Array<Array<[number, number]>>, sampled?: number[]): LogitsDump {
  return {
    backend_id: "test",
    model: "fixture.gguf",
    n_vocab: 32,
    prompt_hash: "abc",
    prompt_tokens: 3,
    top_k: stepLists[0]?.length ?? 0,
    steps: stepLists.map((top_k, index) => ({ top_k, sampled: sampled?.[index] ?? top_k[0]![0] })),
  };
}

const OPTIONS: KldOptions = { maxKld: 0.05, minCovered: 0.95 };

const BASE: Array<Array<[number, number]>> = [
  [[7, 12.0], [3, 9.0], [11, 4.0], [5, 1.0], [2, -2.0]],
  [[7, 10.5], [9, 8.25], [1, 2.0], [4, 0.5], [6, -1.0]],
];
const NEAR: Array<Array<[number, number]>> = [
  [[7, 11.9], [3, 9.0], [11, 4.0], [5, 1.0], [2, -2.0]],
  [[7, 10.4], [9, 8.25], [1, 2.0], [4, 0.5], [6, -1.0]],
];
const FAR: Array<Array<[number, number]>> = [
  [[7, -5.0], [3, -9.0], [11, -14.0], [5, -21.0], [2, -22.0]],
  [[9, 12.0], [3, -9.0], [11, -14.0], [5, -21.0], [2, -22.0]],
];

function gate(baseline: LogitsDump, candidate: LogitsDump): KldResult {
  return kldGate(baseline, candidate, OPTIONS);
}

describe("tokenAgreement", () => {
  test("identical greedy sequences are exact", () => {
    const result = tokenAgreement(dump(BASE), dump(BASE), gate(dump(BASE), dump(BASE)));
    expect(result).toEqual({ kind: "exact", tokens: 2 });
  });

  test("a near-tie flip inside the KLD bound is reported as bounded drift", () => {
    const baseline = dump(BASE);
    // Same logits as NEAR, but the near-tie at step 1 resolves to token 9.
    const candidate = dump(NEAR, [7, 9]);
    const result = tokenAgreement(baseline, candidate, gate(baseline, candidate));
    expect(result).toEqual({ kind: "kld-bounded-drift", tokens: 1, firstDivergence: 1 });
  });

  test("a token flip outside the KLD bound is a mismatch naming the step", () => {
    const baseline = dump(BASE);
    const candidate = dump(FAR);
    const result = tokenAgreement(baseline, candidate, gate(baseline, candidate));
    expect(result.kind).toBe("mismatch");
    expect(result.kind === "mismatch" && result.reason).toContain("step 1");
  });

  test("an empty candidate sequence is a mismatch, never a silent pass", () => {
    const result = tokenAgreement(dump(BASE), dump([]), gate(dump(BASE), dump([])));
    expect(result.kind).toBe("mismatch");
  });
});
