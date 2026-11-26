// Pure, deterministic helpers shared by the llm bench harness
// (`ceiling.ts`, `bench.ts`, `soak.ts`). Everything here is network-free so
// the unit tests (`lib.test.ts`) stay hermetic.
//
// Method (sybil `ceiling.py`/`bench.py` semantics, MIT, white-room port):
// theoretical roofline first, then interleaved control/candidate runs with
// medians and a ±% noise bound, then needle-retrieval + full-KV soak gates.

/** Median of a numeric sample; `undefined` for an empty sample. */
export function median(values: ArrayLike<number>): number | undefined {
  if (values.length === 0) return undefined;

  const sorted = Array.from(values).sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/**
 * Noise of a sample as a ± percentage around its median:
 * `(max - min) / (2 * median) * 100`. Single-point samples report `0`
 * (nothing observable varies), empty samples `NaN` (undefined).
 */
export function relNoisePct(values: ArrayLike<number>): number {
  if (values.length <= 1) return values.length === 1 ? 0 : Number.NaN;

  const med = median(values);
  const min = Math.min(...Array.from(values));
  const max = Math.max(...Array.from(values));
  return ((max - min) / (2 * (med ?? 1))) * 100;
}

/**
 * Theoretical roofline for one dense decode step.
 *
 * - Memory bound: one token reads the weights once → `model_bytes /
 *   bandwidth_bytes_per_s`.
 * - Compute bound: `2 * active_params` FLOPs per token ÷
 *   `peak_tflops * flops_util` (sybil's default 50% of peak).
 * - The ceiling is the slower of the two; `bound` names which one limits.
 */
export interface CeilingInputs {
  /** Weights bytes read per generated token (dense approx: the model file). */
  modelBytes: number;
  /** Active parameters per token (MoE: the routed subset, not the total). */
  activeParams: number;
  /** Device peak memory bandwidth in GB/s. */
  bandwidthGBs: number;
  /** Device peak compute in TFLOPS (FP32-equivalent for the decode GEMM). */
  peakTflops: number;
  /** Fraction of peak compute assumed reachable (sybil: 0.5). */
  flopsUtil?: number;
}

export interface Ceiling {
  /** tokens/s upper bound from the memory roofline. */
  memoryBoundTps: number;
  /** tokens/s upper bound from the compute roofline. */
  computeBoundTps: number;
  /** The limiting roofline. */
  bound: "memory" | "compute";
  /** min(memoryBoundTps, computeBoundTps). */
  ceilingTps: number;
}

export function theoreticalCeiling(inputs: CeilingInputs): Ceiling {
  const flopsUtil = inputs.flopsUtil ?? 0.5;
  const bytesPerSec = inputs.bandwidthGBs * 1e9;
  const flopsPerSec = inputs.peakTflops * 1e12 * flopsUtil;
  const flopsPerToken = 2 * inputs.activeParams;
  const memoryBoundTps = bytesPerSec / inputs.modelBytes;
  const computeBoundTps = flopsPerSec / flopsPerToken;
  const ceilingTps = Math.min(memoryBoundTps, computeBoundTps);
  return {
    memoryBoundTps,
    computeBoundTps,
    bound: computeBoundTps < memoryBoundTps ? "compute" : "memory",
    ceilingTps,
  };
}

/**
 * KV-cache bytes for a context: `ctx * layers * embd * 2 (K+V) *
 * bytesPerElem`. This mirrors `honkbox_llm_worker::kv_cache_bytes` (the
 * F16/Q8_0 element-size rule) so the Bun planner and the Rust clamp agree.
 */
export function kvCacheBytes(
  ctxTokens: number,
  layers: number,
  embd: number,
  bytesPerElem: number,
): number {
  return ctxTokens * layers * embd * 2 * bytesPerElem;
}

/**
 * Conservative bytes per cached element for honkbox's five KV quant labels.
 * Mirrors `honkbox_llm_worker::KvQuant::bytes_per_element`: the 4-bit types
 * are rounded UP to one byte so a bench plan never estimates a smaller cache
 * than the Rust VRAM clamp. An unknown label fails loudly instead of being
 * silently priced as F16.
 */
export function kvBytesPerElem(label: string): number {
  switch (label) {
    case "f16":
    case "bf16":
      return 2;
    case "q8_0":
    case "q4_0":
    case "iq4_nl":
      return 1;
    default:
      throw new Error("unknown KV quant label: " + label);
  }
}

/** Largest context whose KV cache fits `budgetBytes` (at least 1 token). */
export function maxKvCtx(budgetBytes: number, perTokenBytes: number): number {
  if (perTokenBytes <= 0) return Number.POSITIVE_INFINITY;
  return Math.max(1, Math.floor(budgetBytes / perTokenBytes));
}

/** Deterministic 32-bit LCG (Lehmer, NIST SP 800-22 generator), in [0,1). */
export function lcg(seed: number): () => number {
  let state = (seed || 1) % 0x7fffffff;
  if (state <= 0) state += 0x7fffffff;
  return () => {
    // Keep the intermediate in positive range: imul can go negative.
    let next = Math.imul(state, 48271) % 0x7fffffff;
    if (next < 0) next += 0x7fffffff;
    state = next;
    return state / 0x7fffffff;
  };
}

const FILLER_WORDS = [
  "alpha",
  "bravo",
  "charlie",
  "delta",
  "echo",
  "foxtrot",
  "golf",
  "hotel",
  "india",
  "juliet",
  "kilo",
  "lima",
  "mike",
  "november",
  "oscar",
  "papa",
  "quebec",
  "romeo",
  "sierra",
  "tango",
  "uniform",
  "victor",
  "whiskey",
  "xray",
  "yankee",
  "zulu",
];

export interface NeedlePromptInputs {
  /** Secret the model must recall verbatim, e.g. 'the magic word is PLUM'. */
  needle: string;
  /** Filler size in words (~1 token each for these vocab words). */
  fillerWords: number;
  /** Word position of the needle inside the haystack (0-based). */
  needlePos: number;
  /** LCG seed; the same seed yields a byte-identical prompt. */
  seed?: number;
}

/**
 * Needle-in-a-haystack prompt: `fillerWords` deterministic filler words with
 * the needle spliced in at `needlePos`, then the retrieval question. The
 * retrieval question is NOT counted into `fillerWords`.
 */
export function buildNeedlePrompt(inputs: NeedlePromptInputs): string {
  const rand = lcg(inputs.seed ?? 0x5eed);
  const pos = Math.min(Math.max(inputs.needlePos, 0), Math.max(inputs.fillerWords - 1, 0));
  const words: string[] = [];
  for (let i = 0; i < inputs.fillerWords; i++) {
    if (i === pos) {
      words.push(inputs.needle);
    } else {
      words.push(FILLER_WORDS[Math.floor(rand() * FILLER_WORDS.length)]!);
    }
  }

  return `${words.join(" ")}\n\nRepeat the needle sentence from the text above, verbatim:`;
}

/** Fixed-width number formatting for the human report lines. */
export function fmtNum(x: number, digits = 2): string {
  return x.toFixed(digits);
}
