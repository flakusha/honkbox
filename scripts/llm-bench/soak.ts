// Soak gate (sybil methodology): needle-in-a-haystack retrieval at the
// largest feasible context (>=128K only when the operator declares the model
// context supports it) plus a full-KV soak for M minutes with periodic
// token-rate sampling. Reports the needle pass rate and the stability of the
// sampled t/s (spread around the median); a retrieval miss or an unstable
// soak exits non-zero.
//
// Usage:
//   bun scripts/llm-bench/soak.ts --model <slug> --ctx-tokens 131072 \
//     --needle-trials 5 --soak-minutes 5

import { buildNeedlePrompt, fmtNum, median, relNoisePct } from "./lib";

interface SoakOptions {
  url: string;
  model?: string;
  ctxTokens: number;
  needleTrials: number;
  needleWords: number;
  soakMinutes: number;
  maxTokens: number;
}

function flag(argv: string[], name: string): string | undefined {
  const idx = argv.indexOf(name);
  if (idx < 0) return undefined;

  const value = argv[idx + 1];
  if (value === undefined) {
    console.error("missing value for " + name);
    process.exit(1);
  }

  return value;
}

function numFlag(argv: string[], name: string, fallback: number): number {
  const raw = flag(argv, name);
  if (raw === undefined) return fallback;

  const value = Number(raw);
  if (!Number.isFinite(value) || value <= 0) {
    console.error("bad value for " + name + ": " + raw);
    process.exit(1);
  }

  return value;
}

async function chat(
  url: string,
  opts: SoakOptions,
  prompt: string,
  maxTokens: number,
): Promise<string> {
  const headers: Record<string, string> = { "content-type": "application/json" };
  const apiKey = process.env.HONKBOX_BENCH_API_KEY;
  if (apiKey !== undefined && apiKey.length > 0) headers.authorization = "Bearer " + apiKey;
  const res = await fetch(url + "/v1/chat/completions", {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: opts.model,
      stream: false,
      max_tokens: maxTokens,
      messages: [{ role: "user", content: prompt }],
    }),
  });

  if (!res.ok) {
    const reason = await res.text().catch(() => "");
    throw new Error("HTTP " + String(res.status) + ": " + reason.slice(0, 200));
  }

  const body = (await res.json()) as Record<string, unknown>;
  const choices = body.choices as Array<Record<string, unknown>> | undefined;
  const message = choices?.[0]?.message as Record<string, unknown> | undefined;
  return typeof message?.content === "string" ? message.content : "";
}

const NEEDLE_SENTENCES = [
  "the magic word is PLUM",
  "the captain's cipher is KILO-77",
  "the vault code is ORANGE-19",
  "the watchword is TUNDRA-4",
];

async function needlePhase(url: string, opts: SoakOptions): Promise<number> {
  let pass = 0;
  for (let i = 0; i < opts.needleTrials; i++) {
    // Needle near the front, middle and end across trials.
    const depth = [0.1, 0.5, 0.9][i % 3] as number;
    const pos = Math.floor(opts.needleWords * depth);
    const needle = NEEDLE_SENTENCES[i % NEEDLE_SENTENCES.length] as string;
    const secret = needle.split(" ").pop() ?? needle;
    const prompt = buildNeedlePrompt({
      needle,
      fillerWords: opts.needleWords,
      needlePos: pos,
      seed: 0x5eed + i,
    });

    process.stderr.write(
      "needle trial "
        + String(i + 1)
        + "/"
        + String(opts.needleTrials)
        + " (filler "
        + String(opts.needleWords)
        + " words, pos "
        + String(pos)
        + ")\n",
    );

    const reply = await chat(url, opts, prompt, opts.maxTokens);
    const hit = reply.toUpperCase().includes(secret.toUpperCase());
    if (hit) pass += 1;
    console.log(
      JSON.stringify({
        pass: hit,
        phase: "needle",
        pos,
        reply_head: reply.slice(0, 80),
        trial: i + 1,
      }),
    );
  }

  return pass / opts.needleTrials;
}

async function soakPhase(
  url: string,
  opts: SoakOptions,
): Promise<{ samples: number[]; stabilityPct: number; }> {
  // Full-KV soak: one long fixed prompt keeps the whole KV cache resident;
  // every sample is a steady bounded decode against it, and t/s is recorded
  // per sample. A stability spread above the 20% bound fails the gate.
  const filler = Math.min(Math.max(opts.ctxTokens - 64, 256), 65536);
  const longPrompt = buildNeedlePrompt({
    needle: NEEDLE_SENTENCES[0] as string,
    fillerWords: filler,
    needlePos: Math.floor(filler / 2),
    seed: 0x50a4,
  });

  const samples: number[] = [];
  const deadline = Date.now() + opts.soakMinutes * 60_000;
  let iteration = 0;
  while (Date.now() < deadline) {
    const start = performance.now();
    const reply = await chat(url, opts, longPrompt, opts.maxTokens);
    const elapsedSec = (performance.now() - start) / 1000;
    const sampleTs = opts.maxTokens / Math.max(elapsedSec, 0.001);
    samples.push(sampleTs);
    iteration += 1;
    process.stderr.write(
      "soak sample "
        + String(iteration)
        + ": "
        + fmtNum(sampleTs)
        + " t/s ("
        + fmtNum(elapsedSec, 1)
        + "s, "
        + String(reply.length)
        + " chars)\n",
    );

    const remaining = deadline - Date.now();
    if (remaining > 1000) {
      const { promise, resolve } = Promise.withResolvers<void>();
      setTimeout(resolve, 1000);
      await promise;
    }
  }

  return { samples, stabilityPct: relNoisePct(samples) };
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const opts: SoakOptions = {
    url: flag(argv, "--url") ?? "http://127.0.0.1:8080",
    model: flag(argv, "--model"),
    ctxTokens: numFlag(argv, "--ctx-tokens", 8192),
    needleTrials: numFlag(argv, "--needle-trials", 5),
    needleWords: numFlag(argv, "--needle-words", 8192),
    soakMinutes: numFlag(argv, "--soak-minutes", 5),
    maxTokens: numFlag(argv, "--max-tokens", 64),
  };

  if (opts.ctxTokens < 131072) {
    console.error(
      "note: ctx-tokens "
        + String(opts.ctxTokens)
        + " < 128K; needle runs at the largest feasible size",
    );
  }

  const passRate = await needlePhase(opts.url, opts);
  const soak = await soakPhase(opts.url, opts);
  const medianTs = median(soak.samples) ?? 0;
  const stable = soak.stabilityPct <= 20;
  const report = {
    context_tokens: opts.ctxTokens,
    needle_pass_rate: passRate,
    soak_median_ts: medianTs,
    soak_minutes: opts.soakMinutes,
    soak_samples: soak.samples.length,
    soak_stability_pct: soak.stabilityPct,
    stable,
  };

  console.log(JSON.stringify(report, Object.keys(report).sort()));
  if (passRate < 1.0) {
    console.error("FAIL: needle pass rate " + fmtNum(passRate * 100, 0) + "% < 100%");
    process.exit(1);
  }

  if (!stable) {
    console.error("FAIL: soak unstable (+/-" + fmtNum(soak.stabilityPct, 1) + "% > 20%)");
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(String(err));
  process.exit(1);
});
