// Theoretical ceiling (sybil ceiling.py semantics): bytes/token over
// bandwidth, FLOPs/token over 50% peak, KV max for a budget.
//
// Inputs come from flags (--model-bytes / --model-file, --bandwidth-gbs,
// --tflops, --active-params, --flops-util) or, for the KV block, from the
// model geometry (--kv-layers/--kv-embd/--ctx plus either --kv-quant or
// --kv-bytes-per-elem). When --capabilities-url is given, GET /v1/capabilities
// is consulted first and
// any flag it can answer is filled from it; honkbox does not expose device
// bandwidth/TFLOPS today, so those flags remain mandatory for a full roofline.
//
// Output: one JSON object on stdout, keys sorted. Missing mandatory inputs
// exit 1 with a plain message on stderr.
//
// Usage:
//   bun scripts/llm-bench/ceiling.ts --model-file m.gguf --bandwidth-gbs 900 --tflops 80

import { statSync } from "node:fs";

import { object } from "@optique/core/constructs";
import { optional } from "@optique/core/modifiers";
import { option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { positiveNumber, runCli } from "../lib/cli";
import { kvBytesPerElem, kvCacheBytes, maxKvCtx, theoreticalCeiling } from "./lib";

interface Args {
  modelBytes?: number;
  activeParams?: number;
  bandwidthGBs?: number;
  peakTflops?: number;
  flopsUtil?: number;
  kvLayers?: number;
  kvEmbd?: number;
  kvBytesPerElem?: number;
  kvQuant?: string;
  ctxTokens?: number;
  capabilitiesUrl?: string;
  /** VRAM budget reported by /v1/capabilities, when it exposes one. */
  kvBudgetBytes?: number;
}

const ceilingOptions = object({
  modelBytes: optional(option("--model-bytes", positiveNumber("BYTES"))),
  modelFile: optional(option("--model-file", string({ metavar: "FILE" }))),
  activeParams: optional(option("--active-params", positiveNumber("N"))),
  bandwidthGBs: optional(option("--bandwidth-gbs", positiveNumber("GB/S"))),
  peakTflops: optional(option("--tflops", positiveNumber("TFLOPS"))),
  flopsUtil: optional(option("--flops-util", positiveNumber("0-1"))),
  kvLayers: optional(option("--kv-layers", positiveNumber("N"))),
  kvEmbd: optional(option("--kv-embd", positiveNumber("N"))),
  kvBytesPerElem: optional(option("--kv-bytes-per-elem", positiveNumber("BYTES"))),
  kvQuant: optional(option("--kv-quant", string({ metavar: "NAME" }))),
  ctxTokens: optional(option("--ctx", positiveNumber("TOKENS"))),
  capabilitiesUrl: optional(option("--capabilities-url", string({ metavar: "URL" }))),
});

function parseArgs(): Args {
  const parsed = runCli(ceilingOptions, { programName: "bun scripts/llm-bench/ceiling.ts" });
  const args: Args = {
    modelBytes: parsed.modelBytes,
    activeParams: parsed.activeParams,
    bandwidthGBs: parsed.bandwidthGBs,
    peakTflops: parsed.peakTflops,
    flopsUtil: parsed.flopsUtil,
    kvLayers: parsed.kvLayers,
    kvEmbd: parsed.kvEmbd,
    kvBytesPerElem: parsed.kvBytesPerElem,
    kvQuant: parsed.kvQuant,
    ctxTokens: parsed.ctxTokens,
    capabilitiesUrl: parsed.capabilitiesUrl,
  };

  if (parsed.modelFile !== undefined) {
    args.modelBytes = statSync(parsed.modelFile).size;
  }

  return args;
}

/** Capability keys the server may expose; absent keys stay undefined. */
function readCapabilities(value: unknown): Partial<Args> {
  const out: Partial<Args> = {};
  if (typeof value !== "object" || value === null) return out;

  const record = value as Record<string, unknown>;
  const device = record.device as Record<string, unknown> | undefined;
  const src = device ?? record;
  if (typeof src.memory_bandwidth_gbs === "number") out.bandwidthGBs = src.memory_bandwidth_gbs;
  if (typeof src.tflops === "number") out.peakTflops = src.tflops;
  if (typeof src.vram_bytes === "number") out.kvBudgetBytes = src.vram_bytes;
  return out;
}

async function fetchCapabilities(url: string): Promise<Partial<Args>> {
  try {
    const res = await fetch(url);
    if (!res.ok) {
      console.error("capabilities fetch failed: HTTP " + String(res.status));
      process.exit(1);
    }

    return readCapabilities(await res.json());
  } catch (err) {
    console.error("capabilities fetch failed: " + String(err));
    process.exit(1);
  }
}

async function main(): Promise<void> {
  let args: Args = parseArgs();
  // A named quant is the checked spelling; the raw byte flag stays the
  // escape hatch and wins when both are given.
  if (args.kvBytesPerElem === undefined && args.kvQuant !== undefined) {
    try {
      args.kvBytesPerElem = kvBytesPerElem(args.kvQuant);
    } catch (err) {
      console.error(String(err));
      process.exit(1);
    }
  }

  if (args.capabilitiesUrl !== undefined) {
    // Flags win: an explicit --bandwidth-gbs beats whatever the server says.
    const caps = await fetchCapabilities(args.capabilitiesUrl);
    args = { ...caps, ...withoutUndefined(args) } as Args;
  }

  if (
    args.modelBytes === undefined || args.bandwidthGBs === undefined
    || args.peakTflops === undefined
  ) {
    console.error(
      "need --model-bytes (or --model-file), --bandwidth-gbs and --tflops "
        + "(no device info is exposed by the server; measure the GPU yourself)",
    );

    process.exit(1);
  }

  const activeParams = args.activeParams ?? args.modelBytes / 2; // dense f16/f32-ish fallback: 2 bytes/param
  const ceiling = theoreticalCeiling({
    modelBytes: args.modelBytes,
    activeParams,
    bandwidthGBs: args.bandwidthGBs,
    peakTflops: args.peakTflops,
    flopsUtil: args.flopsUtil,
  });

  let kv: Record<string, number> = {};
  if (
    args.kvLayers !== undefined
    && args.kvEmbd !== undefined
    && args.kvBytesPerElem !== undefined
    && args.ctxTokens !== undefined
  ) {
    const perToken = args.kvLayers * args.kvEmbd * 2 * args.kvBytesPerElem;
    kv = {
      kv_bytes_at_ctx: kvCacheBytes(
        args.ctxTokens,
        args.kvLayers,
        args.kvEmbd,
        args.kvBytesPerElem,
      ),
      kv_bytes_per_token: perToken,
    };

    const budget = args.kvBudgetBytes;
    if (budget !== undefined) {
      kv = { ...kv, kv_max_ctx_in_budget: maxKvCtx(budget, perToken) };
    }
  }

  const report = {
    active_params: Math.round(activeParams),
    bandwidth_gbs: args.bandwidthGBs,
    bound: ceiling.bound,
    ceiling_tps: ceiling.ceilingTps,
    compute_bound_tps: ceiling.computeBoundTps,
    flops_util: args.flopsUtil ?? 0.5,
    memory_bound_tps: ceiling.memoryBoundTps,
    model_bytes: args.modelBytes,
    peak_tflops: args.peakTflops,
    ...kv,
  };

  console.log(JSON.stringify(report, Object.keys(report).sort()));
}

function withoutUndefined<T extends object>(value: T): Partial<T> {
  const out: Partial<T> = {};
  for (const [key, val] of Object.entries(value)) {
    if (val !== undefined) (out as Record<string, unknown>)[key] = val;
  }

  return out;
}

main().catch((err) => {
  console.error(String(err));
  process.exit(1);
});
