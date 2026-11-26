// Deterministic unit tests for the pure bench-harness math
// (`scripts/llm-bench/lib.ts`). No network, no server, no model.

import { describe, expect, test } from "bun:test";

import {
  buildNeedlePrompt,
  kvBytesPerElem,
  kvCacheBytes,
  lcg,
  maxKvCtx,
  median,
  relNoisePct,
  theoreticalCeiling,
} from "./lib";

describe("median", () => {
  test("odd-length sample picks the middle value", () => {
    expect(median([3, 1, 2])).toBe(2);
  });

  test("even-length sample averages the middle pair", () => {
    expect(median([1, 2, 3, 4])).toBe(2.5);
  });

  test("empty sample is undefined", () => {
    expect(median([])).toBeUndefined();
  });

  test("input order does not matter", () => {
    expect(median([10, 40, 20, 30])).toBe(25);
  });
});

describe("relNoisePct", () => {
  test("constant sample is zero noise", () => {
    expect(relNoisePct([5, 5, 5, 5])).toBe(0);
  });

  test("spread around the median matches (max-min)/(2*median)*100", () => {
    // median 100, spread 90..110 → (20)/(200)*100 = 10.
    expect(relNoisePct([90, 100, 110])).toBeCloseTo(10, 6);
  });

  test("single-point sample is zero, empty is NaN", () => {
    expect(relNoisePct([42])).toBe(0);
    expect(Number.isNaN(relNoisePct([]))).toBeTrue();
  });
});

describe("theoreticalCeiling", () => {
  test("memory roofline: bytes/token over bandwidth", () => {
    // 4 GB model at 512 GB/s → 128 t/s; 8e9 active params * 2 = 16 GFLOP
    // at 80 TFLOPS * 0.5 → 2500 t/s. Memory limits.
    const ceiling = theoreticalCeiling({
      modelBytes: 4e9,
      activeParams: 8e9,
      bandwidthGBs: 512,
      peakTflops: 80,
    });
    expect(ceiling.memoryBoundTps).toBeCloseTo(128, 6);
    expect(ceiling.computeBoundTps).toBeCloseTo(2500, 6);
    expect(ceiling.bound).toBe("memory");
    expect(ceiling.ceilingTps).toBeCloseTo(128, 6);
  });

  test("compute roofline limits tiny models on slow memory", () => {
    // 1 MB model at 10 GB/s → 10000 t/s; compute 20 TFLOPS*0.5 over
    // 2 * 1e12 FLOPs/token = 5 t/s. Compute limits.
    const ceiling = theoreticalCeiling({
      modelBytes: 1e6,
      activeParams: 1e12,
      bandwidthGBs: 10,
      peakTflops: 20,
    });
    expect(ceiling.bound).toBe("compute");
    expect(ceiling.ceilingTps).toBeCloseTo(5, 6);
  });

  test("flops utilization override (sybil 50% default)", () => {
    const base = theoreticalCeiling({
      modelBytes: 1e8,
      activeParams: 1e9,
      bandwidthGBs: 1e6,
      peakTflops: 100,
    });
    const tuned = theoreticalCeiling({
      modelBytes: 1e8,
      activeParams: 1e9,
      bandwidthGBs: 1e6,
      peakTflops: 100,
      flopsUtil: 1.0,
    });
    expect(tuned.computeBoundTps).toBeCloseTo(base.computeBoundTps * 2, 6);
  });
});

describe("kv cache math", () => {
  test("matches the Rust kv_cache_bytes rule (layers*embd*2*bytesPerElem)", () => {
    // honkbox_llm_worker::kv_cache_bytes_per_token: 32 layers * 4096 embd
    // * 2 (K+V) * 2 bytes (F16) = 524288 bytes/token.
    expect(kvCacheBytes(1, 32, 4096, 2)).toBe(524288);
    expect(kvCacheBytes(8192, 32, 4096, 2)).toBe(8192 * 524288);
    // Q8_0 halves the bytes.
    expect(kvCacheBytes(1, 32, 4096, 1)).toBe(262144);
  });

  test("maxKvCtx floors the budget division and keeps at least one token", () => {
    expect(maxKvCtx(524288 * 10, 524288)).toBe(10);
    expect(maxKvCtx(1, 524288)).toBe(1);
    expect(maxKvCtx(1, 0)).toBe(Number.POSITIVE_INFINITY);
  });
});

describe("kvBytesPerElem", () => {
  test("uses the Rust conservative rounding for all five honkbox labels", () => {
    expect(kvBytesPerElem("f16")).toBe(2);
    expect(kvBytesPerElem("bf16")).toBe(2);
    expect(kvBytesPerElem("q8_0")).toBe(1);
    expect(kvBytesPerElem("q4_0")).toBe(1);
    expect(kvBytesPerElem("iq4_nl")).toBe(1);
  });

  test("prices a named quant into the same KV bytes as the Rust rule", () => {
    expect(kvCacheBytes(131072, 32, 4096, kvBytesPerElem("q4_0")))
      .toBe(131072 * 32 * 4096 * 2);
    expect(kvCacheBytes(131072, 32, 4096, kvBytesPerElem("f16")))
      .toBe(131072 * 32 * 4096 * 4);
  });

  test("fails closed on an unknown label instead of pricing it as F16", () => {
    expect(() => kvBytesPerElem("q5_k")).toThrow("unknown KV quant label: q5_k");
    expect(() => kvBytesPerElem("__proto__"))
      .toThrow("unknown KV quant label: __proto__");
  });
});

describe("buildNeedlePrompt", () => {
  test("deterministic: same seed, byte-identical output", () => {
    const a = buildNeedlePrompt({
      needle: "the magic word is PLUM",
      fillerWords: 64,
      needlePos: 32,
      seed: 7,
    });
    const b = buildNeedlePrompt({
      needle: "the magic word is PLUM",
      fillerWords: 64,
      needlePos: 32,
      seed: 7,
    });
    expect(a).toBe(b);
  });

  test("different seeds differ, needle lands at the requested position", () => {
    const a = buildNeedlePrompt({
      needle: "the magic word is PLUM",
      fillerWords: 64,
      needlePos: 10,
      seed: 1,
    });
    const b = buildNeedlePrompt({
      needle: "the magic word is PLUM",
      fillerWords: 64,
      needlePos: 10,
      seed: 2,
    });
    expect(a).not.toBe(b);
    const words = a.split("\n\n")[0]!.split(" ");
    // 64 slots, one of them the 5-word needle.
    expect(words.length).toBe(68);
    expect(words.slice(10, 15).join(" ")).toBe("the magic word is PLUM");
  });

  test("needle position is clamped into the haystack", () => {
    const prompt = buildNeedlePrompt({
      needle: "the magic word is PLUM",
      fillerWords: 8,
      needlePos: 100,
      seed: 3,
    });
    const words = prompt.split("\n\n")[0]!.split(" ");
    expect(words.slice(7, 12).join(" ")).toBe("the magic word is PLUM");
  });
});

describe("lcg", () => {
  test("same seed, same sequence", () => {
    const a = lcg(42);
    const b = lcg(42);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });
});
