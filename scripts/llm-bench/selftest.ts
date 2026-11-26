// CPU-only end-to-end check of the interleaved bench gate: two loopback mock
// SSE endpoints emit known token rates, and `bench.ts` must detect a real
// regression while staying quiet when both endpoints are identical.
//
// NO model, GPU, vendor patch or download is involved. The printed t/s are
// SYNTHETIC endpoint rates — they validate the gate, NOT llama.cpp throughput.
// The real baseline still needs an operator GPU (research §5 item 9).
//
// Usage: bun scripts/llm-bench/selftest.ts

import { spawn } from "node:child_process";
import { createServer, type Server } from "node:http";

const BENCH = new URL("./bench.ts", import.meta.url).pathname;
const N = 3;
const MAX_TOKENS = 8;
const THRESHOLD_PCT = 5;

interface Mock {
  url: string;
  close: () => Promise<void>;
}

interface Scenario {
  name: string;
  controlDelayMs: number;
  candidateDelayMs: number;
  expectRegression: boolean;
}

interface BenchReport {
  bound_pct: number;
  candidate: { median_ts: number; noise_pct: number; };
  control: { median_ts: number; noise_pct: number; };
  regression_beyond_noise: boolean;
}

interface ScenarioResult {
  name: string;
  control_tps: number;
  candidate_tps: number;
  bound_pct: number;
  expected_regression: boolean;
  observed_regression: boolean;
  exit_code: number | null;
  ok: boolean;
}

const SCENARIOS: Scenario[] = [
  { name: "identical", controlDelayMs: 20, candidateDelayMs: 20, expectRegression: false },
  { name: "slower-candidate", controlDelayMs: 20, candidateDelayMs: 32, expectRegression: true },
];

function delay(ms: number): Promise<void> {
  const { promise, resolve } = Promise.withResolvers<void>();
  setTimeout(resolve, ms);
  return promise;
}

/** One loopback SSE endpoint: one content delta every `delayMs`, then usage. */
async function mockEndpoint(delayMs: number): Promise<Mock> {
  const server: Server = createServer((_req, res) => {
    res.writeHead(200, { "content-type": "text/event-stream" });
    void (async () => {
      for (let i = 0; i < MAX_TOKENS; i++) {
        await delay(delayMs);
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: "x" } }] })}\n\n`);
      }

      res.write(`data: ${
        JSON.stringify({
          choices: [],
          usage: { completion_tokens: MAX_TOKENS },
        })
      }\n\n`);

      res.write("data: [DONE]\n\n");
      res.end();
    })();
  });

  const listening = Promise.withResolvers<void>();
  server.listen(0, "127.0.0.1", listening.resolve);
  await listening.promise;
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("no loopback port");
  return {
    url: `http://127.0.0.1:${address.port}`,
    close: () => {
      const closed = Promise.withResolvers<void>();
      server.close((err) => (err ? closed.reject(err) : closed.resolve()));
      return closed.promise;
    },
  };
}

async function runBench(controlUrl: string, candidateUrl: string): Promise<{
  report: BenchReport;
  exitCode: number | null;
}> {
  const child = spawn(process.execPath, [
    BENCH,
    "--url",
    controlUrl,
    "--candidate-url",
    candidateUrl,
    "--n",
    String(N),
    "--max-tokens",
    String(MAX_TOKENS),
    "--threshold",
    String(THRESHOLD_PCT),
  ], { stdio: ["ignore", "pipe", "pipe"] });

  if (child.stdout === null || child.stderr === null) throw new Error("no bench pipes");
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  child.stdout.on("data", (chunk: string) => {
    stdout += chunk;
  });

  child.stderr.on("data", (chunk: string) => {
    stderr += chunk;
  });

  const exited = Promise.withResolvers<number | null>();
  child.on("error", exited.reject);
  child.on("close", (code) => exited.resolve(code));
  const exitCode = await exited.promise;
  let parsed: unknown;
  try {
    parsed = JSON.parse(stdout.trim());
  } catch {
    throw new Error("bench.ts printed no JSON report: " + stderr.slice(0, 300));
  }

  const report = parsed as BenchReport;
  if (
    typeof report.regression_beyond_noise !== "boolean"
    || typeof report.bound_pct !== "number"
    || typeof report.control?.median_ts !== "number"
    || typeof report.candidate?.median_ts !== "number"
  ) {
    throw new Error("bench.ts report missing gate fields: " + stdout.slice(0, 300));
  }

  return { report, exitCode };
}

async function runScenario(scenario: Scenario): Promise<ScenarioResult> {
  const control = await mockEndpoint(scenario.controlDelayMs);
  const candidate = await mockEndpoint(scenario.candidateDelayMs);
  try {
    const { report, exitCode } = await runBench(control.url, candidate.url);
    const observed = report.regression_beyond_noise;
    return {
      name: scenario.name,
      control_tps: report.control.median_ts,
      candidate_tps: report.candidate.median_ts,
      bound_pct: report.bound_pct,
      expected_regression: scenario.expectRegression,
      observed_regression: observed,
      exit_code: exitCode,
      ok: observed === scenario.expectRegression
        && exitCode === (scenario.expectRegression ? 1 : 0),
    };
  } finally {
    await Promise.all([control.close(), candidate.close()]);
  }
}

async function main(): Promise<void> {
  const results: ScenarioResult[] = [];
  for (const scenario of SCENARIOS) results.push(await runScenario(scenario));
  const report = {
    kind: "synthetic-gate-check" as const,
    note: "mock SSE endpoints only; not a model or GPU throughput measurement",
    results,
    ok: results.every((result) => result.ok),
  };

  console.log(JSON.stringify(report));
  if (!report.ok) process.exit(1);
}

main().catch((err) => {
  console.error(String(err));
  process.exit(1);
});
