#!/usr/bin/env bun
// End-to-end dogfood harness: boots `honkbox serve` against a scratch
// HONKBOX_DATA_DIR with stub backends, walks the discovery -> stub-inference
// ladder, and appends one measurement-registry row per executed leg
// (PLAN-measurement-e2e-dogfood-2026-12-19 SS4.1, SS5.4, SS7).
//
// Real-model legs are env-gated (scripts/llm-bench/fixture.md discipline,
// adopted verbatim): unset HONKBOX_BENCH_MODEL / HONKBOX_PARITY_MODEL means
// the leg is skipped with a loud stderr line naming the variable. The script
// never downloads a model.
//
// Usage:
//   bun scripts/dogfood-e2e.ts --stub-only
//   bun scripts/dogfood-e2e.ts --binary target/debug/honkbox
//
// The pure helpers (row validator, env gate, ladder planner, appender) are
// exported and unit-tested in dogfood-e2e.test.ts without a server.

import { randomUUID } from "node:crypto";
import { appendFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";

export const REGISTRY_SCHEMA = "measurement-registry-v1";

export const VERDICTS = [
  "measured",
  "no_signal",
  "regression",
  "oom",
  "refused_named",
] as const;

export type Verdict = (typeof VERDICTS)[number];

/** SS4.1 device sub-object (rows from this harness keep it minimal). */
export interface RowDevice {
  name: string;
  vendor: string;
}

/** SS4.1 model sub-object; stub legs carry a slug, real legs the env value. */
export interface RowModel {
  family: string;
  slug: string;
  path_env: string;
}

/** SS4.1 mode sub-object. */
export interface RowMode {
  backend: string;
  features: string[];
}

/** SS4.1 workload sub-object. */
export interface RowWorkload {
  lane: string;
  route: string;
}

/** Metric values: numbers or nulls only; keys follow the SS4.1 vocabulary. */
export type Metrics = Record<string, number | null>;

/** One registry row. Top-level keys are exactly the SS4.1 set. */
export interface RegistryRow {
  record_id: string;
  schema: typeof REGISTRY_SCHEMA;
  date: string;
  commit: string;
  device: RowDevice;
  model: RowModel;
  mode: RowMode;
  workload: RowWorkload;
  metrics: Metrics;
  verdict: Verdict;
  notes: string;
}

const ROW_KEYS = [
  "record_id",
  "schema",
  "date",
  "commit",
  "device",
  "model",
  "mode",
  "workload",
  "metrics",
  "verdict",
  "notes",
] as const;

/**
 * Validate one candidate registry row against the SS4.1 key set. Rejects
 * rows missing `schema`/`verdict`/`commit` (or any other required key),
 * rows with unknown top-level keys, non-SS4.1 verdicts, and metric values
 * that are neither numbers nor null; tolerates null metrics throughout.
 */
export function validateRow(
  row: unknown,
): { ok: true; row: RegistryRow; } | { ok: false; error: string; } {
  if (typeof row !== "object" || row === null || Array.isArray(row)) {
    return { ok: false, error: "row must be a JSON object" };
  }

  const candidate = row as Record<string, unknown>;
  for (const key of Object.keys(candidate)) {
    if (!ROW_KEYS.includes(key as (typeof ROW_KEYS)[number])) {
      return { ok: false, error: `unknown key: ${key}` };
    }
  }

  for (const key of ROW_KEYS) {
    if (!(key in candidate)) {
      return { ok: false, error: `missing key: ${key}` };
    }
  }

  if (candidate.schema !== REGISTRY_SCHEMA) {
    return { ok: false, error: `schema must be ${REGISTRY_SCHEMA}` };
  }

  if (typeof candidate.commit !== "string") {
    return { ok: false, error: "commit must be a string (may be empty)" };
  }

  if (
    typeof candidate.verdict !== "string"
    || !VERDICTS.includes(candidate.verdict as Verdict)
  ) {
    return { ok: false, error: `verdict must be one of ${VERDICTS.join("|")}` };
  }

  const metrics = candidate.metrics;
  if (typeof metrics !== "object" || metrics === null || Array.isArray(metrics)) {
    return { ok: false, error: "metrics must be an object" };
  }

  for (const [key, value] of Object.entries(metrics)) {
    if (typeof value !== "number" && value !== null) {
      return { ok: false, error: `metrics.${key} must be a number or null` };
    }
  }

  return { ok: true, row: candidate as unknown as RegistryRow };
}

/** The gate decision for one real-model leg. */
export type GateDecision =
  | { action: "run"; value: string; }
  | { action: "skip"; variable: string; };

/**
 * Env gate for a real-model leg, fixture.md style: unset/empty means skip
 * naming the variable; set means run with the value. Pure: values are
 * passed in as parameters so tests never touch the environment.
 */
export function gateRealModel(
  variable: string,
  value: string | undefined,
): GateDecision {
  if (value === undefined || value === "") {
    return { action: "skip", variable };
  }

  return { action: "run", value };
}

/** Quarter bucket for the registry file name: `registry-2026Q4.jsonl`. */
export function quarterFile(date: Date): string {
  const quarter = Math.floor(date.getUTCMonth() / 3) + 1;
  return `registry-${date.getUTCFullYear()}Q${quarter}.jsonl`;
}

/**
 * Append-only writer: creates `dir` and the quarter file on demand, appends
 * exactly one JSON line per call, never rewrites existing content.
 */
export async function appendRow(dir: string, row: RegistryRow): Promise<void> {
  const validated = validateRow(row);
  if (!validated.ok) {
    throw new Error(`refusing to append invalid registry row: ${validated.error}`);
  }

  await mkdir(dir, { recursive: true });
  const file = join(dir, quarterFile(new Date()));
  await appendFile(file, `${JSON.stringify(validated.row)}\n`, { flag: "a" });
}

/** One discovery entry we care about (GET /v1/models `data[]` projection). */
export interface CatalogEntry {
  slug: string;
  kind: string;
}

/**
 * Ladder planner: first slug per model kind, in the kind order the ladder
 * walks (`llm`, `sd`, `embedding`, `stt`). Kinds without an entry are
 * omitted; the runner reports them as "no model" rather than guessing.
 */
export function firstSlugPerKind(
  entries: CatalogEntry[],
  kinds: readonly string[] = ["llm", "sd", "embedding", "stt"],
): Record<string, string> {
  const picked: Record<string, string> = {};
  for (const kind of kinds) {
    const first = entries.find((entry) => entry.kind === kind);
    if (first !== undefined) {
      picked[kind] = first.slug;
    }
  }

  return picked;
}

/** Resolve the server binary: --binary flag > HONKBOX_DOGFOOD_BIN > default. */
export function resolveBinary(
  flag: string | undefined,
  env: string | undefined,
): string {
  return flag ?? env ?? "target/debug/honkbox";
}

/** `git rev-parse --short HEAD` at run time; empty string when unavailable. */
export async function gitCommit(): Promise<string> {
  const proc = Bun.spawn(["git", "rev-parse", "--short", "HEAD"], {
    stdout: "pipe",
    stderr: "ignore",
  });

  const exit = await proc.exited;
  if (exit !== 0) {
    return "";
  }

  const text = await new Response(proc.stdout).text();
  return text.trim();
}

/** A minimal valid mono 16-bit PCM WAV: `samples` silent frames at `rate`. */
export function tinyWavBytes(samples = 32, rate = 8000): Uint8Array<ArrayBuffer> {
  const dataBytes = samples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeStr = (offset: number, text: string): void => {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);
  return new Uint8Array(buffer);
}

/** One ladder step the runner executes over HTTP. */
export interface LadderStep {
  kind: string;
  route: string;
  label: string;
  request: (base: string, slug: string) => Request;
}

/**
 * The ladder steps for the given first-per-kind slugs, using the real server
 * routes (`salvo_routes/{specials,generation,models_runtime}.rs`). Each body
 * is the minimal valid payload the handler accepts.
 */
export function ladderSteps(slugs: Record<string, string>): LadderStep[] {
  const steps: LadderStep[] = [];
  if (slugs.llm !== undefined) {
    steps.push({
      kind: "llm",
      route: "/v1/chat/completions",
      label: "chat",
      request: (base, slug) =>
        new Request(`${base}/v1/chat/completions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            model: slug,
            messages: [{ role: "user", content: "dogfood ping" }],
            max_tokens: 8,
          }),
        }),
    });
  }

  if (slugs.sd !== undefined) {
    steps.push({
      kind: "sd",
      route: "/v1/images/generations",
      label: "image",
      request: (base, slug) =>
        new Request(`${base}/v1/images/generations`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model: slug, prompt: "dogfood smoke", size: "64x64" }),
        }),
    });
  }

  if (slugs.embedding !== undefined) {
    steps.push({
      kind: "embedding",
      route: "/v1/embeddings",
      label: "embedding",
      request: (base, slug) =>
        new Request(`${base}/v1/embeddings`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model: slug, input: "dogfood ping" }),
        }),
    });
  }

  if (slugs.stt !== undefined) {
    steps.push({
      kind: "stt",
      route: "/v1/audio/transcriptions",
      label: "transcription",
      request: (base, slug) => {
        const form = new FormData();
        form.append("model", slug);
        form.append("file", new Blob([tinyWavBytes()], { type: "audio/wav" }), "dogfood.wav");

        return new Request(`${base}/v1/audio/transcriptions`, {
          method: "POST",
          body: form,
        });
      },
    });
  }

  return steps;
}

interface LegOutcome {
  ok: boolean;
  status: number;
  wallMs: number;
  detail: string;
}

async function runLeg(step: LadderStep, base: string, slug: string): Promise<LegOutcome> {
  const started = performance.now();
  try {
    const res = await fetch(step.request(base, slug));
    const wallMs = Math.round(performance.now() - started);
    const text = await res.text();
    return { ok: res.ok, status: res.status, wallMs, detail: text.slice(0, 400) };
  } catch (error) {
    const wallMs = Math.round(performance.now() - started);
    return { ok: false, status: 0, wallMs, detail: String(error).slice(0, 400) };
  }
}

function rowBase(commit: string): Pick<RegistryRow, "schema" | "date" | "commit" | "device"> {
  return {
    schema: REGISTRY_SCHEMA,
    date: new Date().toISOString(),
    commit,
    device: { name: "stub", vendor: "cpu" },
  };
}

function newRecordId(): string {
  return `ev-${new Date().toISOString().slice(0, 10)}-${randomUUID().slice(0, 8)}`;
}

async function waitForHealth(base: string, proc: Bun.Subprocess, timeoutMs = 30000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`honkbox serve exited early with code ${proc.exitCode}`);
    }

    try {
      const res = await fetch(`${base}/health`);
      if (res.ok) {
        return;
      }
    } catch {
      // not up yet
    }

    await Bun.sleep(200);
  }

  throw new Error(`honkbox serve did not become healthy within ${timeoutMs}ms`);
}

async function main(): Promise<number> {
  const args = process.argv.slice(2);
  const stubOnly = args.includes("--stub-only");
  const binFlagIndex = args.indexOf("--binary");
  const binFlag = binFlagIndex >= 0 ? args[binFlagIndex + 1] : undefined;
  const binary = resolveBinary(binFlag, process.env.HONKBOX_DOGFOOD_BIN);
  const port = process.env.HONKBOX_DOGFOOD_PORT ?? "18472";
  const base = `http://127.0.0.1:${port}`;
  const repoRoot = import.meta.dir.replace(/\/scripts$/, "");
  const evidenceDir = join(repoRoot, ".tmp", "intercom", "evidence");

  const commit = await gitCommit();
  const scratch = await mkdtemp(join(repoRoot, ".tmp", "dogfood-e2e-"));
  console.error(`dogfood: binary=${binary} base=${base} data_dir=${scratch}`);
  const proc = Bun.spawn([binary, "serve", "--port", port], {
    env: { ...process.env, HONKBOX_DATA_DIR: scratch },
    stdout: "inherit",
    stderr: "inherit",
  });

  const rows: RegistryRow[] = [];
  try {
    await waitForHealth(base, proc);

    const modelsRes = await fetch(`${base}/v1/models`);
    if (!modelsRes.ok) {
      throw new Error(`GET /v1/models failed with HTTP ${modelsRes.status}`);
    }

    const models = (await modelsRes.json()) as { data?: CatalogEntry[]; };
    const entries = models.data ?? [];
    const slugs = firstSlugPerKind(entries);
    console.error(`dogfood: discovery found ${entries.length} model(s)`);

    for (const step of ladderSteps(slugs)) {
      const slug = slugs[step.kind]!;
      const outcome = await runLeg(step, base, slug);
      console.error(
        `dogfood: ${step.label} ${step.route} slug=${slug} -> HTTP ${outcome.status} ${outcome.wallMs}ms`,
      );

      rows.push({
        ...rowBase(commit),
        record_id: newRecordId(),
        model: { family: step.kind, slug, path_env: "n/a" },
        mode: { backend: "stub", features: [] },
        workload: { lane: "dogfood-stub", route: step.route },
        metrics: { wall_ms: outcome.ok ? outcome.wallMs : null },
        verdict: outcome.ok ? "measured" : "no_signal",
        notes: outcome.ok
          ? outcome.detail.slice(0, 200)
          : `HTTP ${outcome.status}: ${outcome.detail}`,
      });
    }

    if (!stubOnly) {
      const bench = gateRealModel("HONKBOX_BENCH_MODEL", process.env.HONKBOX_BENCH_MODEL);
      if (bench.action === "skip") {
        console.error(`dogfood: SKIPPING real LLM leg (set ${bench.variable} to enable)`);
      } else {
        const step = ladderSteps({ llm: bench.value })[0]!;
        const outcome = await runLeg(step, base, bench.value);
        console.error(`dogfood: real chat -> HTTP ${outcome.status} ${outcome.wallMs}ms`);
        rows.push({
          ...rowBase(commit),
          record_id: newRecordId(),
          model: { family: "llm", slug: bench.value, path_env: "HONKBOX_BENCH_MODEL" },
          mode: { backend: "server-default", features: [] },
          workload: { lane: "dogfood-real-llm", route: step.route },
          metrics: { wall_ms: outcome.ok ? outcome.wallMs : null },
          verdict: outcome.ok ? "measured" : "no_signal",
          notes: outcome.ok
            ? outcome.detail.slice(0, 200)
            : `HTTP ${outcome.status}: ${outcome.detail}`,
        });
      }

      const parity = gateRealModel("HONKBOX_PARITY_MODEL", process.env.HONKBOX_PARITY_MODEL);
      if (parity.action === "skip") {
        console.error(`dogfood: SKIPPING real SD leg (set ${parity.variable} to enable)`);
      } else {
        const step = ladderSteps({ sd: parity.value })[0]!;
        const outcome = await runLeg(step, base, parity.value);
        console.error(`dogfood: real image -> HTTP ${outcome.status} ${outcome.wallMs}ms`);
        rows.push({
          ...rowBase(commit),
          record_id: newRecordId(),
          model: { family: "sd", slug: parity.value, path_env: "HONKBOX_PARITY_MODEL" },
          mode: { backend: "server-default", features: [] },
          workload: { lane: "dogfood-real-sd", route: step.route },
          metrics: { wall_ms: outcome.ok ? outcome.wallMs : null },
          verdict: outcome.ok ? "measured" : "no_signal",
          notes: outcome.ok
            ? outcome.detail.slice(0, 200)
            : `HTTP ${outcome.status}: ${outcome.detail}`,
        });
      }
    }

    for (const row of rows) {
      await appendRow(evidenceDir, row);
    }

    console.error(`dogfood: wrote ${rows.length} registry row(s) to ${evidenceDir}`);
  } finally {
    proc.kill();
    await proc.exited;
    await rm(scratch, { recursive: true, force: true });
  }

  return 0;
}

if (import.meta.main) {
  process.exit(await main());
}
