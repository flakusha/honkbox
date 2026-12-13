// Interleaved control/candidate bench (sybil bench.py semantics): N
// alternations of one identical chat-completion request against two server
// endpoints (stock vs patched build, or the same endpoint twice to measure
// stock-vs-stock noise), reports ttft/t/s medians plus a ±% noise bound and
// exits non-zero when the candidate regresses beyond the threshold.
//
// Endpoint contract: OpenAI-shaped POST /v1/chat/completions, streamed
// (SSE) so TTFT is observable; a server that answers non-streamed is
// handled too (TTFT falls back to total latency).
//
// Usage:
//   bun scripts/llm-bench/bench.ts --model <slug> --n 5
//   bun scripts/llm-bench/bench.ts --url http://127.0.0.1:8080 \
//     --candidate-url http://127.0.0.1:8081 --n 7 --threshold 10

import { object } from "@optique/core/constructs";
import { optional, withDefault } from "@optique/core/modifiers";
import { option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { maxTokensOption, modelOption, positiveNumber, runCli, urlOption } from "../lib/cli";
import { median, relNoisePct } from "./lib";

interface RunResult {
  ttftMs: number;
  totalMs: number;
  tokens: number;
}

interface BenchOptions {
  url: string;
  candidateUrl: string;
  model?: string;
  n: number;
  maxTokens: number;
  prompt: string;
  thresholdPct: number;
}

const benchOptions = object({
  url: urlOption(),
  candidateUrl: optional(option("--candidate-url", string())),
  model: modelOption(),
  n: withDefault(option("--n", positiveNumber("N")), 5),
  maxTokens: maxTokensOption(128),
  prompt: withDefault(
    option("--prompt", string()),
    "Write a stable, deterministic four-sentence paragraph about the weather.",
  ),
  thresholdPct: withDefault(option("--threshold", positiveNumber()), 10),
});

function parseOptions(): BenchOptions {
  const args = runCli(benchOptions, { programName: "bun scripts/llm-bench/bench.ts" });
  return {
    url: args.url,
    candidateUrl: args.candidateUrl ?? args.url,
    model: args.model,
    n: args.n,
    maxTokens: args.maxTokens,
    prompt: args.prompt,
    thresholdPct: args.thresholdPct,
  };
}

async function oneRun(baseUrl: string, opts: BenchOptions, apiKey?: string): Promise<RunResult> {
  const headers: Record<string, string> = { "content-type": "application/json" };
  if (apiKey !== undefined && apiKey.length > 0) headers.authorization = "Bearer " + apiKey;
  const start = performance.now();
  const res = await fetch(baseUrl + "/v1/chat/completions", {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: opts.model,
      stream: true,
      max_tokens: opts.maxTokens,
      messages: [{ role: "user", content: opts.prompt }],
    }),
  });

  if (!res.ok) {
    const reason = await res.text().catch(() => "");
    throw new Error(
      "HTTP " + String(res.status) + " from " + baseUrl + ": " + reason.slice(0, 200),
    );
  }

  let ttftMs: number | undefined;
  let tokens: number | undefined;
  // SSE: count content deltas as a token proxy when no usage chunk arrives.
  const body = res.body;
  if (body === null) throw new Error("no response body from " + baseUrl);

  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let streamed = false;
  for (;;) {
    const chunk = await reader.read();
    if (chunk.done) break;

    buffer += decoder.decode(chunk.value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      const payload = line.replace(/^data: ?/, "");
      if (payload === line || payload === "[DONE]") continue;

      let event: unknown;
      try {
        event = JSON.parse(payload);
      } catch {
        continue;
      }

      const record = event as Record<string, unknown>;
      const choices = record.choices as Array<Record<string, unknown>> | undefined;
      const delta = choices?.[0]?.delta as Record<string, unknown> | undefined;
      if (typeof delta?.content === "string") {
        streamed = true;
        if (ttftMs === undefined) ttftMs = performance.now() - start;
        tokens = (tokens ?? 0) + 1;
      }

      const usage = record.usage as Record<string, unknown> | undefined;
      if (typeof usage?.completion_tokens === "number") tokens = usage.completion_tokens;
    }
  }

  const totalMs = performance.now() - start;
  if (!streamed) {
    // Non-streaming server: the whole reply arrived at once.
    ttftMs = totalMs;
  }

  return {
    ttftMs: ttftMs ?? totalMs,
    totalMs,
    tokens: tokens ?? opts.maxTokens,
  };
}

/** Decode throughput tokens/s for one run (1.0+ floors a 0-token run). */
function tps(run: RunResult): number {
  return run.tokens / Math.max(run.totalMs, 1) * 1000;
}

async function main(): Promise<void> {
  const opts = parseOptions();
  const control: RunResult[] = [];
  const candidate: RunResult[] = [];
  // Interleaved: alternation defeats thermals/caches that plague blocked runs.
  for (let i = 0; i < opts.n; i++) {
    process.stderr.write(
      "alternation " + String(i + 1) + "/" + String(opts.n) + " (control, candidate)\n",
    );

    control.push(await oneRun(opts.url, opts, process.env.HONKBOX_BENCH_API_KEY));
    candidate.push(await oneRun(opts.candidateUrl, opts, process.env.HONKBOX_BENCH_API_KEY));
  }

  const controlTps = control.map(tps);
  const candidateTps = candidate.map(tps);
  const controlTsMedian = median(controlTps) ?? 0;
  const candidateTsMedian = median(candidateTps) ?? 0;
  const controlNoise = relNoisePct(controlTps);
  const candidateNoise = relNoisePct(candidateTps);
  const noise = Math.max(controlNoise, candidateNoise);
  const bound = Math.max(opts.thresholdPct, noise);
  const regression = candidateTsMedian < controlTsMedian * (1 - bound / 100);
  const report = {
    bound_pct: bound,
    candidate: {
      median_ts: candidateTsMedian,
      median_ttft_ms: median(candidate.map((run) => run.ttftMs)) ?? 0,
      noise_pct: candidateNoise,
      runs: candidateTps,
    },
    control: {
      median_ts: controlTsMedian,
      median_ttft_ms: median(control.map((run) => run.ttftMs)) ?? 0,
      noise_pct: controlNoise,
      runs: controlTps,
    },
    regression_beyond_noise: regression,
    threshold_pct: opts.thresholdPct,
  };
  // Keys are already declared in sorted order; a stringify replacer array here
  // would silently drop every nested field (control/candidate medians and noise).
  console.log(JSON.stringify(report));
  if (regression) {
    console.error(
      "REGRESSION: candidate median " + candidateTsMedian.toFixed(2) + " t/s vs control "
        + controlTsMedian.toFixed(2) + " t/s, bound " + bound.toFixed(1) + "%",
    );

    process.exit(1);
  }
}

main().catch((err) => {
  console.error(String(err));
  process.exit(1);
});
