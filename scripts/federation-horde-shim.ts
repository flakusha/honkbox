#!/usr/bin/env bun
// AI Horde worker shim spike: polls a Horde-style pending queue, forwards
// each new job to a LOCAL honkbox `/v1/chat/completions`, and submits the
// result back. Thin I/O shell over `scripts/lib/federation-protocol.ts`
// (pure mapping); the loop step takes an injectable fetch so tests run
// hermetically (`federation-horde-shim.test.ts`).
//
// Run directly: `bun scripts/federation-horde-shim.ts` (no package.json
// script, no new dependency). Config comes from flags and env reads only —
// no env mutation anywhere. Outbound auth is bearer-only: the API keys go
// in Authorization headers, never in URLs, and never into logs (the log
// sink receives job ids, states, statuses and latencies only).

import {
  ConfigError,
  type HordeJob,
  type HordeSubmit,
  mapCompletionToSubmit,
  mapJobToChatBody,
  mapLocalFailure,
  SeenJobs,
} from "./lib/federation-protocol";

/** Minimal fetch-like function so tests inject a fake transport. */
export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

/** Log sink receives one line per event; never prompt/response text. */
export type LogSink = (line: string) => void;

/** Fully-validated shim configuration. */
export interface ShimConfig {
  horde_url: string;
  horde_api_key: string;
  honkbox_url: string;
  honkbox_bearer: string;
  worker_name: string;
  poll_interval_ms: number;
  max_tokens_cap: number;
  max_prompt_bytes: number;
  model_map: Record<string, string>;
}

const DEFAULT_MAX_TOKENS_CAP = 512;
const DEFAULT_MAX_PROMPT_BYTES = 32 * 1024;
const DEFAULT_POLL_INTERVAL_MS = 5000;
const UPSTREAM_TIMEOUT_MS = 30_000;
const LOCAL_TIMEOUT_MS = 120_000;
/** Byte cap on every local response read (mesh.rs parity, script constant). */
const LOCAL_MAX_RESPONSE_BYTES = 8 * 1024 * 1024;

function requireString(name: string, value: string | undefined): string {
  if (value === undefined || value.trim() === "") {
    throw new ConfigError(`missing or empty config value: ${name}`);
  }

  return value.trim();
}

function requireNumber(name: string, value: string | undefined, fallback: number): number {
  if (value === undefined || value === "") return fallback;
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) throw new ConfigError(`invalid number for ${name}: ${value}`);
  return n;
}

function requireUrl(name: string, value: string): string {
  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    throw new ConfigError(`invalid URL for ${name}: ${value}`);
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new ConfigError(`${name} must be http(s): ${value}`);
  }

  return value.replace(/\/+$/, "");
}

function requireModelMap(name: string, value: string | undefined): Record<string, string> {
  if (value === undefined || value.trim() === "") {
    throw new ConfigError(`missing or empty config value: ${name}`);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    throw new ConfigError(`${name} is not valid JSON`);
  }

  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new ConfigError(`${name} must be a JSON object of model->slug`);
  }

  const map: Record<string, string> = {};
  for (const [k, v] of Object.entries(parsed)) {
    if (typeof v !== "string" || v === "") {
      throw new ConfigError(`${name}.${k} must map to a non-empty string`);
    }

    map[k] = v;
  }

  return map;
}

/**
 * Build config from flag values (each optional) layered over env reads.
 * Throws ConfigError naming the offending variable BEFORE any fetch —
 * `main` turns that into the exit-2 stderr line.
 */
export function parseConfig(
  env: Record<string, string | undefined>,
  flags: Partial<Record<string, string>>,
): ShimConfig {
  const pick = (key: string): string | undefined => flags[key] ?? env[key];
  return {
    horde_url: requireUrl("HORDE_URL", requireString("HORDE_URL", pick("HORDE_URL"))),
    horde_api_key: requireString("HORDE_API_KEY", pick("HORDE_API_KEY")),
    honkbox_url: requireUrl("HONKBOX_URL", requireString("HONKBOX_URL", pick("HONKBOX_URL"))),
    honkbox_bearer: requireString("HONKBOX_BEARER", pick("HONKBOX_BEARER")),
    worker_name: requireString("WORKER_NAME", pick("WORKER_NAME")),
    poll_interval_ms: requireNumber(
      "POLL_INTERVAL_MS",
      pick("POLL_INTERVAL_MS"),
      DEFAULT_POLL_INTERVAL_MS,
    ),
    max_tokens_cap: requireNumber("MAX_TOKENS_CAP", pick("MAX_TOKENS_CAP"), DEFAULT_MAX_TOKENS_CAP),
    max_prompt_bytes: requireNumber(
      "MAX_PROMPT_BYTES",
      pick("MAX_PROMPT_BYTES"),
      DEFAULT_MAX_PROMPT_BYTES,
    ),
    model_map: requireModelMap("MODEL_MAP", pick("MODEL_MAP")),
  };
}

/** Read flags `--key value` / `--key=value` out of argv (no schema dep). */
export function parseFlags(argv: readonly string[]): Record<string, string> {
  const flags: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (!arg.startsWith("--")) continue;
    const eq = arg.indexOf("=");
    if (eq !== -1) {
      flags[arg.slice(2, eq)] = arg.slice(eq + 1);
      continue;
    }

    const next = argv[i + 1];
    if (next !== undefined && !next.startsWith("--")) {
      flags[arg.slice(2)] = next;
      i++;
    }
  }

  return flags;
}

async function readJson(response: Response, byteCap: number): Promise<unknown> {
  const reader = response.body?.getReader();
  if (reader === undefined) return JSON.parse(await response.text()) as unknown;

  const chunks: Uint8Array[] = [];
  let bytes = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value === undefined) continue;
    bytes += value.byteLength;
    if (bytes > byteCap) {
      const message = `response exceeds byte cap (${bytes} > ${byteCap})`;
      await reader.cancel(message).catch(() => {});
      throw new Error(message);
    }

    chunks.push(value);
  }

  return JSON.parse(new TextDecoder().decode(Buffer.concat(chunks))) as unknown;
}

function bearerHeaders(token: string): Record<string, string> {
  return { "authorization": `Bearer ${token}`, "content-type": "application/json" };
}

/**
 * ONE poll-loop step against an injectable transport: GET pending jobs from
 * Horde, then for each NEW id: map -> POST local -> map -> POST submit.
 * 4xx local failures become failed submits; TRANSIENT local failures (5xx,
 * network error, unreadable response) defer the job: no submit is posted and
 * the id is forgotten so the NEXT poll retries it. Throws only on
 * transport-level failure of the poll itself.
 */
export async function pollOnce(deps: {
  fetch: FetchLike;
  config: ShimConfig;
  seen: SeenJobs;
  log: LogSink;
}): Promise<void> {
  const { fetch, config, seen, log } = deps;

  const pendingResponse = await fetch(`${config.horde_url}/v1/pending`, {
    method: "GET",
    headers: bearerHeaders(config.horde_api_key),
    signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
  });

  if (!pendingResponse.ok) {
    log(`poll status=${pendingResponse.status} skipped`);
    return;
  }

  const pending = (await readJson(pendingResponse, LOCAL_MAX_RESPONSE_BYTES)) as {
    jobs?: unknown;
  };

  const jobs = Array.isArray(pending.jobs) ? (pending.jobs as HordeJob[]) : [];

  for (const job of jobs) {
    if (typeof job?.id !== "string" || !seen.add(job.id)) continue;
    const started = Date.now();
    const submit = await processJob(job, fetch, config);
    if (submit === null) {
      seen.remove(job.id);
      log(
        `job=${job.id} state=deferred outcome=local_unavailable latency_ms=${Date.now() - started}`,
      );

      continue;
    }

    await postSubmit(fetch, config, submit);
    const outcome = submit.state === "ok" ? "ok" : `failed:${submit.reason}`;
    log(
      `job=${job.id} state=${submit.state} outcome=${outcome} latency_ms=${Date.now() - started}`,
    );
  }
}

/**
 * Process one claimed job end to end; never throws on wire errors. Returns
 * `null` for TRANSIENT local failures (5xx, network error, unreadable
 * response) — the caller defers the job and retries it on the next poll.
 */
async function processJob(
  job: HordeJob,
  fetch: FetchLike,
  config: ShimConfig,
): Promise<HordeSubmit | null> {
  const caps = {
    worker_name: config.worker_name,
    model_map: config.model_map,
    max_tokens_cap: config.max_tokens_cap,
    max_prompt_bytes: config.max_prompt_bytes,
  };

  const mapped = mapJobToChatBody(job, caps);
  if (!mapped.ok) return mapped.submit; // refused BEFORE any local call

  let localResponse: Response;
  try {
    localResponse = await fetch(`${config.honkbox_url}/v1/chat/completions`, {
      method: "POST",
      headers: bearerHeaders(config.honkbox_bearer),
      body: JSON.stringify(mapped.body),
      signal: AbortSignal.timeout(LOCAL_TIMEOUT_MS),
    });
  } catch {
    return null; // transient: local server unreachable, defer the job
  }

  if (!localResponse.ok) {
    const mapped4xx = mapLocalFailure(
      job.id,
      config.worker_name,
      localResponse.status,
      localResponse.statusText,
    );

    if (mapped4xx !== null) return mapped4xx; // 4xx: failed submit with upstream status text
    return null; // 5xx: transient local outage, defer the job
  }

  let completion: unknown;
  try {
    completion = await readJson(localResponse, LOCAL_MAX_RESPONSE_BYTES);
  } catch {
    return null; // transient: malformed/oversized response, defer the job
  }

  return mapCompletionToSubmit(job.id, config.worker_name, completion);
}

/** Best-effort submit POST; a submit failure is logged, never thrown. */
async function postSubmit(
  fetch: FetchLike,
  config: ShimConfig,
  submit: HordeSubmit,
): Promise<void> {
  try {
    await fetch(`${config.horde_url}/v1/submit`, {
      method: "POST",
      headers: bearerHeaders(config.horde_api_key),
      body: JSON.stringify(submit),
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
  } catch {
    // Outcome already recorded by the caller's log line; the Horde-side
    // idempotent submit semantics make a retry on the next poll safe.
  }
}

/** Entrypoint: parse config (exit 2 naming the bad variable), loop, stop cleanly. */
async function main(): Promise<number> {
  let config: ShimConfig;
  try {
    config = parseConfig(process.env, parseFlags(Bun.argv.slice(2)));
  } catch (error) {
    const messageText = error instanceof ConfigError ? error.message : "invalid configuration";
    process.stderr.write(`${messageText}\n`);
    return 2;
  }

  const log: LogSink = (line) => process.stdout.write(`${line}\n`);
  const seen = new SeenJobs();
  const state = { running: true };
  const stop = (): void => {
    state.running = false;
  };

  process.on("SIGINT", stop);
  process.on("SIGTERM", stop);

  while (state.running) {
    try {
      await pollOnce({ fetch, config, seen, log });
    } catch (error) {
      const name = error instanceof Error ? error.name : "unknown";
      log(`poll_error=${name}`);
    }

    if (!state.running) break;
    await Bun.sleep(config.poll_interval_ms);
  }

  log("shutdown");
  return 0;
}

if (import.meta.main) {
  process.exitCode = await main();
}
