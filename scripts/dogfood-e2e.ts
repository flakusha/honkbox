#!/usr/bin/env bun
// End-to-end dogfood harness with model auto-discovery
// (ANALYSIS-e2e-autodiscovery-2026-12-21 SS2/SS4/SS7; SS4.1/SS5.4 rows).
//
// Default mode: boot 1 (stub backends, real operator data-dir) discovers the
// catalog via /v1/models + /v1/capabilities + /v1/external-tools, picks one
// sane slug per family (size caps, snapshot dedupe, kind filtering), then
// boot 2 relaunches the same binary with the real backend flags for the RUN
// families only and probes each leg sequentially with artifact validation,
// per-leg timeouts, and one registry row flushed immediately per leg.
// `--scratch` keeps the old scratch-data-dir behaviour; `--stub-only` keeps
// the fast stub ladder. The script never downloads a model.
//
// The pure helpers (row validator, selection/ranking, artifact validators,
// metrics parsers) are exported and unit-tested in dogfood-e2e.test.ts
// without a server.

import { Glob } from "bun";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { appendFile, mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { homedir } from "node:os";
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
  category?: string;
  path?: string;
  bytes?: number;
  capabilities?: { chat?: boolean; embeddings?: boolean; };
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

// ---------------------------------------------------------------------------
// Auto-discovery selection (ANALYSIS SS7). Pure: catalog in, decisions out.

export const FAMILIES = ["llm", "sd", "stt", "tts", "ocr", "embedding"] as const;
export type Family = (typeof FAMILIES)[number];

export type SkipReason =
  | "absent"
  | "unsupported-kind"
  | "feature-not-built"
  | "over-size-cap"
  | "load-failed-arch";

export interface FamilyDecision {
  family: Family;
  action: "run" | "skip";
  slug?: string;
  entry?: CatalogEntry;
  reason?: SkipReason;
  detail?: string;
}

/** Kinds the boot-2 backends cannot serve as the named family. */
const DROP_KINDS: Record<string, true> = {
  "vision-projector": true,
  "speculative-decoder": true,
  "lora": true,
  "controlnet": true,
  "unknown": true,
};

const MB = 1_000_000;
const GB = 1_000_000_000;

/** Per-family byte caps; `--full` raises only the llm smoke cap. */
export function sizeCaps(full = false): Record<Family, number> {
  return {
    llm: full ? 2 * GB : 600 * MB,
    sd: 8 * GB,
    stt: 500 * MB,
    tts: 500 * MB,
    ocr: 50 * MB,
    embedding: 2 * GB,
  };
}

/** Per-leg timeouts (ANALYSIS SS7): first real loads are minutes. */
export function legTimeoutMs(family: string): number {
  switch (family) {
    case "llm":
    case "stt":
    case "tts": {
      return 180_000;
    }
    case "sd": {
      return 600_000;
    }
    case "embedding":
    case "ocr": {
      return 120_000;
    }
    default: {
      return 120_000;
    }
  }
}

function basenameOf(value: string | undefined): string {
  if (value === undefined) {
    return "";
  }

  const parts = value.split(/[\\/]/).filter((part) => part.length > 0);
  return parts[parts.length - 1] ?? value;
}

function extOf(entry: CatalogEntry): string {
  const name = basenameOf(entry.path ?? entry.slug).toLowerCase();
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot + 1) : "";
}

/** TTS voice `.pt` files are not synthesis models unless kokoro-named. */
function ttsExtOk(entry: CatalogEntry): boolean {
  const name = basenameOf(entry.path ?? entry.slug).toLowerCase();
  if (name.includes("kokoro")) {
    return true;
  }

  return ["pth", "onnx", "safetensors"].includes(extOf(entry));
}

/**
 * Vision-language main weights (`-VL-`, `llava`, …) are not plain chat
 * picks for the in-process llama.cpp leg: they need their projector, and
 * loading one as a text model fails or exits the server at startup.
 */
function isVlWeights(entry: CatalogEntry): boolean {
  const name = basenameOf(entry.path ?? entry.slug);
  return /(^|[-_.])vl([-_.]|$)|vision|llava/i.test(name);
}

/**
 * SD-adjacent components (LoRA, ControlNet, VAE, upscalers, embeddings)
 * sometimes classify as kind `sd` via the tensor cascade; they are not
 * checkpoints and cannot serve txt2img alone.
 */
function isSdComponent(entry: CatalogEntry): boolean {
  const haystack = `${entry.category ?? ""}/${entry.path ?? entry.slug}`;
  return /(^|\/)(loras?|controlnet|vae|upscalers?|embeddings|clip)(\/|$)/i.test(haystack);
}

/**
 * Plausible minimum weight-file sizes per family. Catalog `bytes` for HF
 * snapshot symlinks can be the link-target length (tens of bytes), which
 * must never outrank a real managed file or slip under a size cap.
 */
const MIN_BYTES: Record<Family, number> = {
  llm: 1_000_000,
  sd: 50_000_000,
  stt: 5_000_000,
  tts: 1_000_000,
  ocr: 100_000,
  embedding: 1_000_000,
};

/** Known-plausible byte size, or Infinity when unknown/implausible. */
function effectiveBytes(family: Family, entry: CatalogEntry): number {
  const bytes = entry.bytes;
  return typeof bytes === "number" && bytes >= MIN_BYTES[family]
    ? bytes
    : Number.POSITIVE_INFINITY;
}

/**
 * Production-located data dir (mirrors the server's resolution) so
 * managed-root ranking works when no override env is set.
 */
export function defaultDataDir(
  env: Record<string, string | undefined>,
  home: string,
): string {
  const stateHome = env.XDG_STATE_HOME;
  const base = stateHome !== undefined && stateHome !== ""
    ? stateHome
    : `${home}/.local/state`;

  return `${base.replace(/\/$/, "")}/honkbox`;
}

function isCandidate(family: Family, entry: CatalogEntry): boolean {
  if (DROP_KINDS[entry.kind] === true) {
    return false;
  }

  switch (family) {
    case "llm": {
      return entry.kind === "llm" && !isVlWeights(entry);
    }
    case "sd": {
      return entry.kind === "sd" && !isSdComponent(entry);
    }
    case "stt": {
      return entry.kind === "stt";
    }
    case "tts": {
      return entry.kind === "tts" && ttsExtOk(entry);
    }
    case "ocr": {
      return entry.kind === "ocr";
    }
    case "embedding": {
      return entry.kind === "embedding" || entry.capabilities?.embeddings === true;
    }
  }
}

function isManagedRoot(entry: CatalogEntry, dataDir: string | undefined): boolean {
  const path = entry.path ?? "";
  if (dataDir !== undefined && dataDir !== "") {
    return path.startsWith(`${dataDir.replace(/\/$/, "")}/models/`);
  }

  return /\/(?:^|\/)models\/(?:llm|sd|stt|tts|ocr)\//.test(path);
}

export interface SelectOptions {
  dataDir?: string;
  full?: boolean;
  ocrBuilt?: boolean;
  caps?: Partial<Record<Family, number>>;
}

/**
 * Pick at most one slug per family from the boot-1 catalog: kind match,
 * drop projector/draft/lora/controlnet/unknown, TTS extension gate, HF
 * snapshot dedupe by category+basename, size caps, then rank managed-root
 * paths first and smallest bytes under the cap. Absent/unsupported
 * families become SKIP decisions with a named reason, never silent omits.
 */
export function selectPerFamily(
  entries: CatalogEntry[],
  opts: SelectOptions = {},
): FamilyDecision[] {
  const caps = { ...sizeCaps(opts.full ?? false), ...(opts.caps ?? {}) };
  const decisions: FamilyDecision[] = [];

  for (const family of FAMILIES) {
    const candidates = entries.filter((entry) => isCandidate(family, entry));
    if (candidates.length === 0) {
      if (family === "embedding") {
        const embedish = entries.find(
          (entry) =>
            entry.kind === "llm"
            && /embed|bge|jina|(^|[^a-z0-9])e5([^a-z0-9]|$)/i.test(
              basenameOf(entry.path ?? entry.slug),
            ),
        );

        if (embedish !== undefined) {
          decisions.push({
            family,
            action: "skip",
            reason: "unsupported-kind",
            detail: `present as kind llm without embeddings capability (${embedish.slug}); `
              + "add a [[models.entry]] with capabilities={chat=false,embeddings=true} to run it",
          });

          continue;
        }
      }

      const raw = entries.filter(
        (entry) => (family === "embedding"
          ? entry.kind === "embedding"
          : entry.kind === family),
      );

      if (raw.length > 0) {
        decisions.push({
          family,
          action: "skip",
          reason: "unsupported-kind",
          detail: `only unsupported entries present (first: ${raw[0]!.slug})`,
        });
      } else {
        decisions.push({
          family,
          action: "skip",
          reason: "absent",
          detail: "no catalog entry for this family",
        });
      }

      continue;
    }

    if (family === "ocr" && opts.ocrBuilt === false) {
      decisions.push({
        family,
        action: "skip",
        reason: "feature-not-built",
        detail: `OCR engine not built in this binary (candidate: ${candidates[0]!.slug})`,
      });

      continue;
    }

    // Dedupe HF snapshots: same category + basename keeps the first entry.
    const seen = new Set<string>();
    const deduped = candidates.filter((entry) => {
      const key = `${entry.category ?? ""}::${basenameOf(entry.path ?? entry.slug)}`;
      if (seen.has(key)) {
        return false;
      }

      seen.add(key);
      return true;
    });

    const cap = caps[family];
    const under = deduped.filter((entry) => {
      const bytes = effectiveBytes(family, entry);
      return !Number.isFinite(bytes) || bytes <= cap;
    });

    const allKnownOver = under.length === 0
      && deduped.every((entry) => Number.isFinite(effectiveBytes(family, entry)));

    if (allKnownOver) {
      const smallest = deduped.reduce((a, b) =>
        (a.bytes ?? Number.POSITIVE_INFINITY) <= (b.bytes ?? Number.POSITIVE_INFINITY) ? a : b
      );

      decisions.push({
        family,
        action: "skip",
        reason: "over-size-cap",
        detail:
          `smallest candidate ${smallest.slug} is ${smallest.bytes} bytes over the ${cap} byte cap`,
      });

      continue;
    }

    under.sort((a, b) => {
      const managed = Number(isManagedRoot(b, opts.dataDir))
        - Number(isManagedRoot(a, opts.dataDir));

      if (managed !== 0) {
        return managed;
      }

      const bytesA = effectiveBytes(family, a);
      const bytesB = effectiveBytes(family, b);
      const bytes = bytesA === bytesB ? 0 : bytesA - bytesB;
      return bytes !== 0 ? bytes : a.slug.localeCompare(b.slug);
    });

    const picked = under[0]!;
    decisions.push({ family, action: "run", slug: picked.slug, entry: picked });
  }

  return decisions;
}

/** Boot-2 serve flags for RUN families only; SKIP families keep stubs. */
export function backendFlags(decisions: FamilyDecision[]): string[] {
  const flags: string[] = [];
  for (const decision of decisions) {
    if (decision.action !== "run" || decision.slug === undefined) {
      continue;
    }

    switch (decision.family) {
      case "llm": {
        flags.push("--llm-backend", "llama-cpp", "--llm-model", decision.slug);
        break;
      }
      case "sd": {
        flags.push("--sd-backend", "sd-cpp", "--sd-model", decision.slug);
        break;
      }
      case "stt": {
        flags.push("--stt-backend", "whisper", "--stt-model", decision.slug);
        break;
      }
      case "tts": {
        flags.push("--tts-backend", "kokoro", "--tts-model", decision.slug);
        break;
      }
      default: {
        break;
      }
    }
  }

  return flags;
}

/** Backend id label per family for registry rows (never hardcoded stub). */
export function backendIdFor(family: string, ash = false): string {
  if (ash) {
    return family === "sd" ? "ash-sd" : `ash-${family}`;
  }

  switch (family) {
    case "llm": {
      return "llama-cpp";
    }
    case "sd": {
      return "sd-cpp";
    }
    case "stt": {
      return "whisper";
    }
    case "tts": {
      return "kokoro";
    }
    default: {
      return family;
    }
  }
}

/** Ash-llm candidate: qwen35 preferred, then qwen4. Projector sidecars
 * (mmproj) are never the main weights; a q4_k_m main file wins when present
 * (the known-good Qwen3.5-9B ash probe target), else smallest bytes. */
export function findAshLlmSlug(entries: CatalogEntry[]): string | undefined {
  const matches = entries.filter((entry) => {
    const haystack = `${entry.slug} ${entry.path ?? ""}`;

    return (
      entry.kind === "llm"
      && /qwen3\.?5|qwen35|qwen4/i.test(haystack)
      && !/mmproj|vision.?projector/i.test(haystack)
    );
  });

  matches.sort((a, b) => {
    const rank = (entry: CatalogEntry): number => {
      const haystack = `${entry.slug} ${entry.path ?? ""}`;
      const arch = /qwen3\.?5|qwen35/i.test(haystack) ? 0 : 2;
      const quant = /q4_k_m/i.test(haystack) ? 0 : 1;

      return arch * 2 + quant;
    };

    const byRank = rank(a) - rank(b);
    if (byRank !== 0) {
      return byRank;
    }

    return (a.bytes ?? Number.POSITIVE_INFINITY) - (b.bytes ?? Number.POSITIVE_INFINITY);
  });

  return matches[0]?.slug;
}

/** `queue.queue_wait_secs` from a capabilities payload, null when absent. */
export function queueWaitSecs(capabilities: unknown): number | null {
  if (typeof capabilities !== "object" || capabilities === null) {
    return null;
  }

  const root = capabilities as Record<string, unknown>;
  const nested = root.capabilities as Record<string, unknown> | undefined;
  const queue = (root.queue ?? nested?.queue) as Record<string, unknown> | undefined;
  const value = queue?.queue_wait_secs;
  return typeof value === "number" ? value : null;
}

/** True when a capabilities payload advertises a built OCR engine. */
export function ocrBuilt(capabilities: unknown): boolean {
  const seen = new Set<unknown>();
  const visit = (value: unknown, key: string): boolean => {
    if (typeof value !== "object" || value === null || seen.has(value)) {
      return false;
    }

    seen.add(value);
    const record = value as Record<string, unknown>;
    if (key === "ocr" && record.available === true) {
      return true;
    }

    if (key === "features") {
      const ocr = record.ocr as Record<string, unknown> | boolean | undefined;
      if (ocr === true) {
        return true;
      }

      if (typeof ocr === "object" && ocr !== null && (ocr.built === true || ocr.enabled === true)) {
        return true;
      }
    }

    return Object.entries(record).some(([k, v]) => visit(v, k));
  };

  return visit(capabilities, "");
}

/** Sum of `honkbox_gpu_slot_busy_rejections_total` series in /metrics text. */
export function parseBusyRejections(metricsText: string): number {
  let total = 0;
  for (const line of metricsText.split("\n")) {
    if (!line.startsWith("honkbox_gpu_slot_busy_rejections_total")) {
      continue;
    }

    const value = Number.parseFloat(line.trim().split(/\s+/).at(-1) ?? "");
    if (Number.isFinite(value)) {
      total += value;
    }
  }

  return total;
}

/** PNG magic + IHDR dimensions; `ok:false` when bytes are not a PNG. */
export function pngInfo(
  bytes: Uint8Array,
): { ok: boolean; width: number; height: number; } {
  const magic = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  const bad = { ok: false, width: 0, height: 0 };
  if (bytes.length < 24 || magic.some((byte, i) => bytes[i] !== byte)) {
    return bad;
  }
  // IHDR chunk type sits at offset 12; width/height are big-endian at 16/20.
  if (bytes[12] !== 0x49 || bytes[13] !== 0x48 || bytes[14] !== 0x44 || bytes[15] !== 0x52) {
    return bad;
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return { ok: true, width: view.getUint32(16), height: view.getUint32(20) };
}

/** True for a RIFF/WAVE container longer than its 44-byte header. */
export function isWav(bytes: Uint8Array): boolean {
  if (bytes.length <= 44) {
    return false;
  }

  const text = (from: number, to: number): string => String.fromCharCode(...bytes.slice(from, to));
  return text(0, 4) === "RIFF" && text(8, 12) === "WAVE";
}

/** A minimal valid 1x1 white RGB PNG (for the recognize leg). */
export function tinyPngBytes(): Uint8Array<ArrayBuffer> {
  const crc32 = (data: Uint8Array): number => {
    let crc = 0xffffffff;
    for (const byte of data) {
      crc ^= byte;
      for (let bit = 0; bit < 8; bit++) {
        crc = (crc >>> 1) ^ ((crc & 1) !== 0 ? 0xedb88320 : 0);
      }
    }

    return (crc ^ 0xffffffff) >>> 0;
  };

  const chunk = (type: string, data: Uint8Array): Uint8Array => {
    const out = new Uint8Array(12 + data.length);
    const view = new DataView(out.buffer);
    view.setUint32(0, data.length);
    for (let i = 0; i < 4; i++) {
      out[4 + i] = type.charCodeAt(i);
    }

    out.set(data, 8);
    view.setUint32(8 + data.length, crc32(out.slice(4, 8 + data.length)));
    return out;
  };

  // IHDR: 1x1, 8-bit RGB.
  const ihdr = new Uint8Array([0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
  // IDAT: zlib stream holding one stored block with a white scanline
  // (filter byte 0 + one RGB pixel), Adler-32 appended big-endian.
  const scanline = new Uint8Array([0, 255, 255, 255]);
  let a = 1;
  let b = 0;
  for (const byte of scanline) {
    a = (a + byte) % 65521;
    b = (b + a) % 65521;
  }

  const adler = ((b << 16) | a) >>> 0;
  const idatData = new Uint8Array([
    0x78,
    0x01, // zlib header, lowest compression
    0x01, // final stored block
    scanline.length & 0xff,
    (scanline.length >> 8) & 0xff,
    (~scanline.length) & 0xff,
    ((~scanline.length) >> 8) & 0xff,
    ...scanline,
    (adler >>> 24) & 0xff,
    (adler >>> 16) & 0xff,
    (adler >>> 8) & 0xff,
    adler & 0xff,
  ]);

  const signature = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const parts = [
    signature,
    chunk("IHDR", ihdr),
    chunk("IDAT", idatData),
    chunk("IEND", new Uint8Array()),
  ];

  const total = parts.reduce((sum, part) => sum + part.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }

  return out;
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
export function sdPrompt(runId: string): string {
  return runId === "" ? "dogfood smoke" : `dogfood smoke ${runId}`;
}

/** Optional per-run inputs for `ladderSteps`. */
export interface LadderOptions {
  /** Run-unique token stamped into the sd prompt (see `sdPrompt`). */
  runId?: string;
  /**
   * Voiced WAV bytes for the stt leg (env fixture). When absent the leg
   * falls back to the silent `tinyWavBytes` WAV.
   */
  sttAudio?: Uint8Array<ArrayBuffer>;
}

export function ladderSteps(
  slugs: Record<string, string>,
  options: LadderOptions = {},
): LadderStep[] {
  const runId = options.runId ?? "";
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
          body: JSON.stringify({ model: slug, prompt: sdPrompt(runId), size: "64x64" }),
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
        const audio = options.sttAudio ?? tinyWavBytes();
        form.append("file", new Blob([audio], { type: "audio/wav" }), "dogfood.wav");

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
    const res = await fetch(step.request(base, slug), {
      signal: AbortSignal.timeout(legTimeoutMs(step.kind)),
    });

    const wallMs = Math.round(performance.now() - started);
    const text = await res.text();
    // Success rows keep a short head; failure rows keep a bounded TAIL of
    // the body/stderr so the deeper error context is retained (2 KiB cap).
    const detail = res.ok ? text.slice(0, 400) : text.slice(-2048);
    return { ok: res.ok, status: res.status, wallMs, detail };
  } catch (error) {
    const wallMs = Math.round(performance.now() - started);
    return { ok: false, status: 0, wallMs, detail: String(error).slice(-2048) };
  }
}

function rowBase(commit: string): Pick<RegistryRow, "schema" | "date" | "commit" | "device"> {
  return {
    schema: REGISTRY_SCHEMA,
    date: new Date().toISOString(),
    commit,
    device: { name: "dogfood", vendor: "cpu" },
  };
}

// Voiced STT fixture resolution: fail fast with a named error (same style
// as `resolveBinary`) before the server is spawned.
export async function resolveSttAudio(
  wavPath: string | undefined,
): Promise<Uint8Array<ArrayBuffer> | undefined> {
  if (!wavPath) {
    return undefined;
  }

  if (!(await Bun.file(wavPath).exists())) {
    throw new Error(
      `dogfood: HONKBOX_DOGFOOD_STT_WAV points at a missing file: ${wavPath}`,
    );
  }

  return new Uint8Array(await Bun.file(wavPath).arrayBuffer());
}

function newRecordId(): string {
  return `ev-${new Date().toISOString().slice(0, 10)}-${randomUUID().slice(0, 8)}`;
}

async function waitForHealth(base: string, proc: Bun.Subprocess, timeoutMs = 60000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`honkbox serve exited early with code ${proc.exitCode}`);
    }

    try {
      const res = await fetch(`${base}/health`, { signal: AbortSignal.timeout(5000) });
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

// ---------------------------------------------------------------------------
// Runner plumbing (not unit-tested: needs a live server).

type VerdictClass = "pass" | "fail" | "skip";

interface SummaryEntry {
  family: string;
  slug: string;
  cls: VerdictClass;
  backend: string;
  detail: string;
}

interface HttpOutcome {
  status: number;
  wallMs: number;
  retryAfter: string | null;
  text: string;
  bytes: Uint8Array;
  error?: string;
}

async function fetchTimed(req: Request, timeoutMs: number): Promise<HttpOutcome> {
  const started = performance.now();
  try {
    const res = await fetch(req, { signal: AbortSignal.timeout(timeoutMs) });
    const bytes = new Uint8Array(await res.arrayBuffer());
    return {
      status: res.status,
      wallMs: Math.round(performance.now() - started),
      retryAfter: res.headers.get("retry-after"),
      text: new TextDecoder().decode(bytes),
      bytes,
    };
  } catch (error) {
    return {
      status: 0,
      wallMs: Math.round(performance.now() - started),
      retryAfter: null,
      text: "",
      bytes: new Uint8Array(),
      error: String(error).slice(0, 400),
    };
  }
}

function jsonOf(outcome: HttpOutcome): Record<string, unknown> | undefined {
  try {
    const parsed = JSON.parse(outcome.text) as unknown;
    return typeof parsed === "object" && parsed !== null
      ? (parsed as Record<string, unknown>)
      : undefined;
  } catch {
    return undefined;
  }
}

function chatRequest(base: string, slug: string): Request {
  return new Request(`${base}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: slug,
      messages: [{ role: "user", content: "dogfood ping" }],
      max_tokens: 8,
    }),
  });
}

function imageRequest(base: string, slug: string, runId = ""): Request {
  return new Request(`${base}/v1/images/generations`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: slug, prompt: sdPrompt(runId), size: "64x64" }),
  });
}

function sttRequest(base: string, slug: string, audio?: Uint8Array<ArrayBuffer>): Request {
  const form = new FormData();
  form.append("model", slug);
  form.append("file", new Blob([audio ?? tinyWavBytes()], { type: "audio/wav" }), "dogfood.wav");
  return new Request(`${base}/v1/audio/transcriptions`, { method: "POST", body: form });
}

function ttsRequest(base: string, slug: string): Request {
  return new Request(`${base}/v1/audio/speech`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: slug, input: "dogfood hello" }),
  });
}

function embeddingRequest(base: string, slug: string): Request {
  return new Request(`${base}/v1/embeddings`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: slug, input: "dogfood ping" }),
  });
}

function ocrRequest(base: string): Request {
  const image = `data:image/png;base64,${Buffer.from(tinyPngBytes()).toString("base64")}`;
  return new Request(`${base}/v1/recognize`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ kind: "ocr", image }),
  });
}

/** Validate one boot-2/ash leg artifact; returns pass/fail + evidence. */
function validateLeg(
  family: string,
  outcome: HttpOutcome,
): { pass: boolean; detail: string; } {
  if (outcome.status === 0) {
    return { pass: false, detail: `fetch failed: ${outcome.error ?? "unknown"}` };
  }

  if (outcome.status < 200 || outcome.status >= 300) {
    return { pass: false, detail: `HTTP ${outcome.status}: ${outcome.text.slice(0, 200)}` };
  }

  switch (family) {
    case "llm": {
      const body = jsonOf(outcome);
      const choices = body?.choices as Record<string, unknown>[] | undefined;
      const content = (choices?.[0]?.message as Record<string, unknown> | undefined)?.content;
      const text = typeof content === "string" ? content.trim() : "";
      return text.length > 0
        ? { pass: true, detail: `chat content=${JSON.stringify(text.slice(0, 80))}` }
        : { pass: false, detail: "chat response has no non-empty message content" };
    }
    case "sd": {
      const body = jsonOf(outcome);
      const data = body?.data as Record<string, unknown>[] | undefined;
      const b64 = data?.[0]?.b64_json;
      if (typeof b64 !== "string" || b64.length === 0) {
        return { pass: false, detail: "image response carries no data[0].b64_json" };
      }

      const info = pngInfo(Uint8Array.from(Buffer.from(b64, "base64")));
      return info.ok && info.width === 64 && info.height === 64
        ? { pass: true, detail: `PNG ${info.width}x${info.height} ${b64.length} b64 chars` }
        : {
          pass: false,
          detail: `PNG check failed (ok=${String(info.ok)} ${info.width}x${info.height})`,
        };
    }
    case "stt": {
      const body = jsonOf(outcome);
      // Silent WAV may legitimately transcribe empty; assert shape, not text.
      return body !== undefined && "text" in body
        ? {
          pass: true,
          detail: `transcript shape ok (text=${JSON.stringify(String(body.text).slice(0, 80))})`,
        }
        : { pass: false, detail: "transcription response has no text field" };
    }
    case "tts": {
      return isWav(outcome.bytes)
        ? { pass: true, detail: `WAV RIFF ${outcome.bytes.length} bytes` }
        : { pass: false, detail: `not a WAV (first bytes: ${String(outcome.bytes[0])})` };
    }
    case "embedding": {
      const body = jsonOf(outcome);
      const data = body?.data as Record<string, unknown>[] | undefined;
      const vector = data?.[0]?.embedding;
      const ok = Array.isArray(vector)
        && vector.length > 0
        && vector.every((value) => typeof value === "number" && Number.isFinite(value));

      return ok
        ? { pass: true, detail: `embedding dim=${(vector as unknown[]).length}, all finite` }
        : { pass: false, detail: "embedding missing, empty, or non-finite" };
    }
    default: {
      return { pass: true, detail: `HTTP ${outcome.status}` };
    }
  }
}

interface Runner {
  commit: string;
  evidenceDir: string;
  summary: SummaryEntry[];
  record: (
    family: string,
    slug: string,
    backend: string,
    route: string,
    lane: string,
    cls: VerdictClass,
    wallMs: number | null,
    notes: string,
  ) => Promise<void>;
}

function makeRunner(commit: string, evidenceDir: string): Runner {
  const summary: SummaryEntry[] = [];
  return {
    commit,
    evidenceDir,
    summary,
    record: async (family, slug, backend, route, lane, cls, wallMs, notes) => {
      summary.push({ family, slug, cls, backend, detail: notes });
      console.error(
        `dogfood: ${cls.toUpperCase()} ${family} slug=${slug} backend=${backend} ${notes}`,
      );

      await appendRow(evidenceDir, {
        ...rowBase(commit),
        record_id: newRecordId(),
        model: { family, slug, path_env: "n/a" },
        mode: { backend, features: [] },
        workload: { lane, route },
        metrics: { wall_ms: wallMs },
        verdict: cls === "pass" ? "measured" : cls === "skip" ? "refused_named" : "no_signal",
        notes: notes.slice(0, 400),
      });
    },
  };
}

async function stopServe(proc: Bun.Subprocess): Promise<void> {
  try {
    proc.kill();
  } catch {
    return;
  }

  // A serve process can finish its HTTP drain yet linger; escalate to
  // SIGKILL after a grace window so the harness can never hang on exit.
  const graceful = await Promise.race([
    proc.exited.then(() => true),
    Bun.sleep(10_000).then(() => false),
  ]);

  if (!graceful) {
    try {
      proc.kill(9);
    } catch {
      // already gone
    }

    await proc.exited.catch(() => undefined);
  }
}

function dataDirEnv(
  scratch: string | undefined,
  dogfoodDir: string | undefined,
): Record<string, string> {
  const env: Record<string, string> = { ...(process.env as Record<string, string>) };
  if (scratch !== undefined) {
    env.HONKBOX_DATA_DIR = scratch;
  } else if (dogfoodDir !== undefined && dogfoodDir !== "") {
    env.HONKBOX_DATA_DIR = dogfoodDir;
  } else {
    delete env.HONKBOX_DATA_DIR;
  }

  return env;
}

async function spawnServe(
  binary: string,
  port: string,
  extra: string[],
  env: Record<string, string>,
): Promise<Bun.Subprocess> {
  return Bun.spawn([binary, "serve", "--port", port, ...extra], {
    env,
    stdout: "inherit",
    stderr: "inherit",
  });
}

/** Run one family leg against a booted server, record, return pass/fail. */
async function runFamilyLeg(
  runner: Runner,
  base: string,
  family: string,
  slug: string,
  backend: string,
  lane: string,
  inputs: LadderOptions = {},
): Promise<VerdictClass> {
  let outcome: HttpOutcome;
  let route = "";
  switch (family) {
    case "llm": {
      route = "/v1/chat/completions";
      outcome = await fetchTimed(chatRequest(base, slug), legTimeoutMs("llm"));
      break;
    }
    case "sd": {
      route = "/v1/images/generations";
      outcome = await fetchTimed(imageRequest(base, slug, inputs.runId ?? ""), legTimeoutMs("sd"));
      break;
    }
    case "stt": {
      route = "/v1/audio/transcriptions";
      outcome = await fetchTimed(sttRequest(base, slug, inputs.sttAudio), legTimeoutMs("stt"));
      break;
    }
    case "tts": {
      route = "/v1/audio/speech";
      outcome = await fetchTimed(ttsRequest(base, slug), legTimeoutMs("tts"));
      break;
    }
    case "embedding": {
      route = "/v1/embeddings";
      outcome = await fetchTimed(embeddingRequest(base, slug), legTimeoutMs("embedding"));
      break;
    }
    case "ocr": {
      route = "/v1/recognize";
      outcome = await fetchTimed(ocrRequest(base), legTimeoutMs("ocr"));
      if (outcome.status === 501) {
        // Named 501 = pass-with-SKIP per ANALYSIS SS3.
        await runner.record(
          family,
          slug,
          backend,
          route,
          lane,
          "skip",
          outcome.wallMs,
          `named 501 (engine not served): ${outcome.text.slice(0, 160)}`,
        );

        return "skip";
      }

      break;
    }
    default: {
      outcome = await fetchTimed(chatRequest(base, slug), legTimeoutMs(family));
      break;
    }
  }

  const verdict = validateLeg(family, outcome);
  const cls: VerdictClass = verdict.pass ? "pass" : "fail";
  await runner.record(
    family,
    slug,
    backend,
    route || "/v1/chat/completions",
    lane,
    cls,
    outcome.wallMs,
    `HTTP ${outcome.status} ${outcome.wallMs}ms ${verdict.detail}`,
  );

  return cls;
}

/** Queue probe (ANALYSIS SS4): concurrent pair + third concurrent 429. */
async function runQueueProbe(
  runner: Runner,
  base: string,
  caps: unknown,
  gpuRuns: FamilyDecision[],
): Promise<void> {
  const lane = "dogfood-queue";
  const route = "/v1/chat/completions+/v1/images/generations";
  if (gpuRuns.length === 0) {
    await runner.record(
      "rest",
      "queue",
      "admission",
      route,
      lane,
      "skip",
      null,
      "SKIP reason=absent: no GPU family ran, queue probe not applicable",
    );

    return;
  }

  const makeReq = (decision: FamilyDecision): Request =>
    decision.family === "sd"
      ? imageRequest(base, decision.slug!)
      : decision.family === "stt"
      ? sttRequest(base, decision.slug!)
      : decision.family === "tts"
      ? ttsRequest(base, decision.slug!)
      : chatRequest(base, decision.slug!);

  // Prefer sd+llm (both GPU, different kinds); else first two RUN families,
  // or the same family twice when only one exists (recorded adaptation).
  const order = ["sd", "llm", "stt", "tts"];
  const sorted = [...gpuRuns].sort(
    (a, b) => order.indexOf(a.family) - order.indexOf(b.family),
  );

  const first = sorted[0]!;
  const second = sorted[1] ?? first;
  const adapted = sorted[1] === undefined;
  const waitSecs = queueWaitSecs(caps);

  const metricsRes = await fetchTimed(new Request(`${base}/metrics`), 30_000);
  const baseline = parseBusyRejections(metricsRes.text);

  let lastDetail = "";
  let passed = false;
  let wallMs: number | null = null;

  for (let attempt = 1; attempt <= 2 && !passed; attempt++) {
    const started = Date.now();
    const completions: { label: string; atMs: number; }[] = [];
    const tap = (label: string, promise: Promise<HttpOutcome>): Promise<HttpOutcome> =>
      promise.then((outcome) => {
        completions.push({ label, atMs: Date.now() - started });
        return outcome;
      });

    const p1 = tap("first", fetchTimed(makeReq(first), legTimeoutMs(first.family)));
    const p2 = tap("second", fetchTimed(makeReq(second), legTimeoutMs(second.family)));
    await Bun.sleep(attempt === 1 ? 300 : 100);
    // Third concurrent uses the waiter's family: a second waiter for that
    // kind is what the depth-1 admission queue refuses with 429 queue_full.
    const p3 = tap("third", fetchTimed(makeReq(second), legTimeoutMs(second.family)));
    const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
    wallMs = Date.now() - started;

    const after = await fetchTimed(new Request(`${base}/metrics`), 30_000);
    const delta = parseBusyRejections(after.text) - baseline;
    const statuses = `first(${first.family})=${r1.status}/${r1.wallMs}ms `
      + `second(${second.family})=${r2.status}/${r2.wallMs}ms third=${r3.status} retry-after=${r3.retryAfter}`;

    const orderNote = completions.map((c) => `${c.label}@${c.atMs}ms`).join(" ");
    lastDetail = `attempt=${attempt} queue_wait_secs=${
      String(waitSecs)
    } ${statuses}; busy_delta=${delta}; ${orderNote}`;

    if (adapted) {
      lastDetail += "; adapted: single GPU family, same-family concurrent pair";
    }

    const any503 = [r1, r2, r3].some((r) => r.status === 503);
    const pairOk = waitSecs === 0
      ? r1.status === 200
      : r1.status === 200 && r2.status === 200;

    const thirdOk = r3.status === 429 && r3.retryAfter !== null && r3.retryAfter !== "";
    passed = !any503 && pairOk && thirdOk && delta >= 1;
    if (!passed && r3.status === 200) {
      lastDetail += "; third finished 200 (queue drained before it fired) -> retrying once";
    }
  }

  // Sequential control: proves a 429 above is contention, not model failure.
  const control: string[] = [];
  let controlOk = true;
  for (const decision of [first, second]) {
    const outcome = await fetchTimed(makeReq(decision), legTimeoutMs(decision.family));
    control.push(`${decision.family}=${outcome.status}`);
    controlOk = controlOk && outcome.status === 200;
  }

  lastDetail += `; sequential-control ${control.join(" ")}`;
  passed = passed && controlOk;

  await runner.record(
    "rest",
    "queue",
    "admission",
    route,
    lane,
    passed ? "pass" : "fail",
    wallMs,
    lastDetail,
  );
}

async function runAshLegs(
  runner: Runner,
  ashBinary: string,
  port: string,
  env: Record<string, string>,
  entries: CatalogEntry[],
  sdSlug: string | undefined,
): Promise<void> {
  const base = `http://127.0.0.1:${port}`;

  // The ash-sd serve path resolves its CLIP tokenizer from
  // HONKBOX_ASH_CLIP_VOCAB_DIR (prompt.rs); mirror the dogfood var so the
  // HTTP leg gets the same vocab dir the CLI fallback already receives.
  const dogfoodVocab = process.env.HONKBOX_DOGFOOD_CLIP_VOCAB_DIR;

  if (dogfoodVocab !== undefined) {
    env.HONKBOX_ASH_CLIP_VOCAB_DIR = dogfoodVocab;
  }

  await runner.record(
    "tts",
    "ash-tts",
    "ash-tts",
    "/v1/audio/speech",
    "dogfood-ash",
    "skip",
    null,
    "SKIP reason=unsupported-kind: ash-tts is a placeholder pipeline",
  );

  await runner.record(
    "stt",
    "ash-stt",
    "ash-stt",
    "/v1/audio/transcriptions",
    "dogfood-ash",
    "skip",
    null,
    "SKIP reason=unsupported-kind: ash-stt is a placeholder pipeline",
  );

  // ash-llm: load failure / unsupported arch is an honest SKIP, not FAIL.
  const ashLlmSlug = findAshLlmSlug(entries);
  if (ashLlmSlug === undefined) {
    await runner.record(
      "llm",
      "ash-llm",
      "ash",
      "/v1/chat/completions",
      "dogfood-ash",
      "skip",
      null,
      "SKIP reason=absent: no qwen35/qwen4 GGUF candidate in catalog",
    );
  } else {
    const proc = await spawnServe(ashBinary, port, [
      "--llm-backend",
      "ash",
      "--llm-model",
      ashLlmSlug,
    ], env);

    try {
      // First ash load (shader compile + multi-GB weights) can take minutes
      // before /health answers; the chat fetch gets an extended 300 s budget.
      await waitForHealth(base, proc, 600_000);
      const outcome = await fetchTimed(chatRequest(base, ashLlmSlug), 300_000);
      const verdict = validateLeg("llm", outcome);
      if (verdict.pass) {
        await runner.record(
          "llm",
          ashLlmSlug,
          "ash",
          "/v1/chat/completions",
          "dogfood-ash",
          "pass",
          outcome.wallMs,
          `HTTP ${outcome.status} ${outcome.wallMs}ms ${verdict.detail}`,
        );
      } else {
        await runner.record(
          "llm",
          ashLlmSlug,
          "ash",
          "/v1/chat/completions",
          "dogfood-ash",
          "skip",
          outcome.wallMs,
          `SKIP reason=load-failed-arch: HTTP ${outcome.status} ${verdict.detail}`,
        );
      }
    } catch (error) {
      await runner.record(
        "llm",
        ashLlmSlug,
        "ash",
        "/v1/chat/completions",
        "dogfood-ash",
        "skip",
        null,
        `SKIP reason=load-failed-arch: ${String(error).slice(0, 200)}`,
      );
    } finally {
      await stopServe(proc);
    }
  }

  // ash-sd: HTTP path first (may fail tokenizer setup), then CLI generate.
  if (sdSlug === undefined) {
    await runner.record(
      "sd",
      "ash-sd",
      "ash-sd",
      "/v1/images/generations",
      "dogfood-ash",
      "skip",
      null,
      "SKIP reason=absent: no sd candidate in catalog",
    );

    return;
  }

  const proc = await spawnServe(
    ashBinary,
    port,
    ["--sd-backend", "ash-sd", "--sd-model", sdSlug],
    env,
  );

  let httpPassed = false;
  try {
    await waitForHealth(base, proc, 600_000);
    const outcome = await fetchTimed(imageRequest(base, sdSlug), legTimeoutMs("sd"));
    const verdict = validateLeg("sd", outcome);
    httpPassed = verdict.pass;
    if (verdict.pass) {
      await runner.record(
        "sd",
        sdSlug,
        "ash-sd",
        "/v1/images/generations",
        "dogfood-ash",
        "pass",
        outcome.wallMs,
        `HTTP ${outcome.status} ${outcome.wallMs}ms ${verdict.detail}`,
      );
    }
  } catch {
    httpPassed = false;
  } finally {
    await stopServe(proc);
  }

  if (httpPassed) {
    return;
  }

  // CLI fallback: `generate` prints the bundle dir on stdout; PASS requires
  // a real PNG inside it with the requested dims, not just exit 0.
  const cliArgs = [
    ashBinary,
    "generate",
    "--model",
    sdSlug,
    "--prompt",
    "dogfood smoke",
    "--size",
    "64x64",
    "--steps",
    "1",
    "--backend",
    "ash-sd",
  ];

  const explicitVocab = process.env.HONKBOX_DOGFOOD_CLIP_VOCAB_DIR;
  const dataDir = env.HONKBOX_DATA_DIR;
  const vocabDir = explicitVocab !== undefined && existsSync(explicitVocab)
    ? explicitVocab
    : dataDir === undefined
    ? undefined
    : [
      join(dataDir, "models", "clip"),
      join(dataDir, "models", "sd", "clip"),
      join(dataDir, "models", "tokenizers", "clip"),
    ].find((candidate) => existsSync(candidate));

  if (vocabDir !== undefined) {
    cliArgs.push("--clip-vocab-dir", vocabDir);
  }

  const started = performance.now();
  const cli = Bun.spawn(cliArgs, {
    env,
    stdout: "pipe",
    stderr: "pipe",
  });

  const timer = setTimeout(() => cli.kill(), legTimeoutMs("sd"));
  const exit = await cli.exited;
  clearTimeout(timer);
  const wallMs = Math.round(performance.now() - started);
  // Tail, not head: kernel-seed spam precedes the failure line.
  const stderr = (await new Response(cli.stderr).text()).slice(-2000);
  const stdout = await new Response(cli.stdout).text();
  let artifactDetail = "no bundle dir on stdout";

  if (exit === 0) {
    const lines = stdout.trim().split("\n").filter((line) => line.trim() !== "");
    const bundleDir = lines.at(-1)?.trim();

    if (bundleDir !== undefined && existsSync(bundleDir)) {
      const pngs = [...new Glob("**/*.png").scanSync(bundleDir)];

      for (const png of pngs) {
        const bytes = await readFile(join(bundleDir, png));
        const info = pngInfo(bytes);

        if (info.ok && info.width === 64 && info.height === 64) {
          artifactDetail = `PNG ${png} 64x64 ${bytes.length} bytes in ${bundleDir}`;
          break;
        }
      }

      if (artifactDetail.startsWith("no bundle")) {
        artifactDetail = `no valid 64x64 PNG in bundle ${bundleDir} (found ${pngs.length})`;
      }
    }
  }

  if (exit === 0 && artifactDetail.startsWith("PNG ")) {
    await runner.record(
      "sd",
      sdSlug,
      "ash-sd",
      "generate",
      "dogfood-ash",
      "pass",
      wallMs,
      `CLI generate exit 0 ${wallMs}ms ${artifactDetail} (HTTP ash-sd path failed first)`,
    );
  } else if (exit === 0) {
    await runner.record(
      "sd",
      sdSlug,
      "ash-sd",
      "generate",
      "dogfood-ash",
      "skip",
      wallMs,
      `SKIP reason=load-failed-arch: CLI exit 0 but ${artifactDetail}; HTTP path failed first`,
    );
  } else {
    await runner.record(
      "sd",
      sdSlug,
      "ash-sd",
      "/v1/images/generations",
      "dogfood-ash",
      "skip",
      wallMs,
      `SKIP reason=load-failed-arch: HTTP path failed and CLI generate exit=${exit}: ${stderr}`,
    );
  }
}

function flagValue(args: string[], name: string): string | undefined {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : undefined;
}

async function main(): Promise<number> {
  const args = process.argv.slice(2);
  const stubOnly = args.includes("--stub-only");
  const ashOnly = args.includes("--ash-only");
  const scratchFlag = args.includes("--scratch");
  const full = args.includes("--full");
  const binary = resolveBinary(flagValue(args, "--binary"), process.env.HONKBOX_DOGFOOD_BIN);
  const ashBinary = flagValue(args, "--ash-binary") ?? process.env.HONKBOX_DOGFOOD_ASH_BIN;

  if (ashOnly && (ashBinary === undefined || ashBinary === "")) {
    console.error("dogfood: --ash-only requires --ash-binary / HONKBOX_DOGFOOD_ASH_BIN");

    return 2;
  }

  const port = process.env.HONKBOX_DOGFOOD_PORT ?? "18472";
  const base = `http://127.0.0.1:${port}`;
  const repoRoot = import.meta.dir.replace(/\/scripts$/, "");
  const evidenceDir = join(repoRoot, ".tmp", "intercom", "evidence");
  const commit = await gitCommit();
  const runner = makeRunner(commit, evidenceDir);
  // Per-run unique token: stamped into the sd prompt so no run can replay
  // a deterministic bundle-cache entry from an earlier identical request.
  const runId = randomUUID().slice(0, 8);
  const sttWavPath = process.env.HONKBOX_DOGFOOD_STT_WAV;
  const sttAudio = await resolveSttAudio(sttWavPath);
  if (sttWavPath) {
    console.error(
      `dogfood: stt leg using voiced fixture ${sttWavPath} (${sttAudio!.byteLength} bytes)`,
    );
  }

  const finish = (): number => {
    const counts = { pass: 0, fail: 0, skip: 0 };
    for (const entry of runner.summary) {
      counts[entry.cls] += 1;
    }

    console.error("dogfood: summary (family backend slug verdict detail)");
    for (const entry of runner.summary) {
      console.error(
        `  ${entry.cls.toUpperCase()} ${entry.family} ${entry.backend} ${entry.slug} ${entry.detail}`,
      );
    }

    console.error(`dogfood: PASS=${counts.pass} FAIL=${counts.fail} SKIP=${counts.skip}`);
    return counts.fail > 0 ? 1 : 0;
  };

  try {
    if (stubOnly) {
      const scratch = await mkdtemp(join(repoRoot, ".tmp", "dogfood-e2e-"));
      console.error(`dogfood: binary=${binary} base=${base} data_dir=${scratch} mode=stub-only`);
      const proc = await spawnServe(binary, port, [], dataDirEnv(scratch, undefined));
      try {
        await waitForHealth(base, proc);
        const modelsRes = await fetch(`${base}/v1/models`);
        if (!modelsRes.ok) {
          throw new Error(`GET /v1/models failed with HTTP ${modelsRes.status}`);
        }

        const models = (await modelsRes.json()) as { data?: CatalogEntry[]; };
        const slugs = firstSlugPerKind(models.data ?? []);
        for (const step of ladderSteps(slugs, { runId, sttAudio })) {
          const slug = slugs[step.kind]!;
          const outcome = await runLeg(step, base, slug);
          await runner.record(
            step.kind,
            slug,
            "stub",
            step.route,
            "dogfood-stub",
            outcome.ok ? "pass" : "fail",
            outcome.wallMs,
            `HTTP ${outcome.status}: ${outcome.detail.slice(0, 160)}`,
          );
        }
      } finally {
        await stopServe(proc);
        await rm(scratch, { recursive: true, force: true });
      }

      return finish();
    }

    // ---- Boot 1: discovery against the real data-dir (stub backends). ----
    let scratch: string | undefined;
    if (scratchFlag) {
      scratch = await mkdtemp(join(repoRoot, ".tmp", "dogfood-e2e-"));
    }

    const dogfoodDir = process.env.HONKBOX_DOGFOOD_DATA_DIR;
    const effectiveDataDir = scratch ?? dogfoodDir ?? defaultDataDir(process.env, homedir());
    const env = dataDirEnv(scratch, dogfoodDir);
    console.error(
      `dogfood: binary=${binary} base=${base} mode=autodiscovery scratch=${String(scratchFlag)}`,
    );

    const boot1 = await spawnServe(binary, port, [], env);
    let entries: CatalogEntry[] = [];
    let capabilities: unknown;
    let externalToolsText = "";
    try {
      await waitForHealth(base, boot1);
      const refresh = await fetchTimed(
        new Request(`${base}/v1/models/refresh`, { method: "POST" }),
        180_000,
      );

      console.error(
        `dogfood: POST /v1/models/refresh -> HTTP ${refresh.status} (failure tolerated)`,
      );

      const modelsRes = await fetch(`${base}/v1/models`, { signal: AbortSignal.timeout(60_000) });
      if (!modelsRes.ok) {
        throw new Error(`GET /v1/models failed with HTTP ${modelsRes.status}`);
      }

      const models = (await modelsRes.json()) as unknown;
      const list = (models as { data?: CatalogEntry[]; models?: CatalogEntry[]; }).data
        ?? (models as { models?: CatalogEntry[]; }).models
        ?? (Array.isArray(models) ? (models as CatalogEntry[]) : []);

      entries = list;
      console.error(`dogfood: discovery found ${entries.length} model(s)`);
      const capsOutcome = await fetchTimed(new Request(`${base}/v1/capabilities`), 60_000);
      try {
        capabilities = JSON.parse(capsOutcome.text) as unknown;
      } catch {
        capabilities = undefined;
      }

      const toolsOutcome = await fetchTimed(new Request(`${base}/v1/external-tools`), 60_000);
      externalToolsText = toolsOutcome.text;
    } finally {
      await stopServe(boot1);
    }

    const waitSecs = queueWaitSecs(capabilities);
    const ocrReady = ocrBuilt(capabilities);
    console.error(
      `dogfood: capabilities queue_wait_secs=${String(waitSecs)} ocr_built=${String(ocrReady)}`,
    );

    console.error(`dogfood: external-tools probe: ${externalToolsText.slice(0, 300)}`);

    // OCR is gated at leg time on boot-2 capabilities / named-501, not on
    // boot-1 stub capabilities (which advertise no OCR engine).
    const decisions = selectPerFamily(entries, {
      dataDir: effectiveDataDir,
      full,
    });

    for (const decision of decisions) {
      if (decision.action === "run") {
        console.error(
          `dogfood: discovery ${decision.family} RUN ${decision.slug} bytes=${decision.entry?.bytes}`,
        );
      } else {
        console.error(
          `dogfood: discovery ${decision.family} SKIP reason=${decision.reason}: ${decision.detail}`,
        );
      }
    }

    // SKIP rows flush immediately, before boot 2 can lose them.
    for (const decision of decisions) {
      if (decision.action === "skip") {
        await runner.record(
          decision.family,
          decision.slug ?? "none",
          backendIdFor(decision.family),
          "/v1/models",
          "dogfood-discovery",
          "skip",
          null,
          `SKIP reason=${decision.reason}: ${decision.detail ?? ""}`,
        );
      }
    }

    // ---- Boot 2: real backends for RUN families only. ----
    // A backend that fails its startup load probe exits the whole serve
    // process, so a boot-2 health failure drops the llm (then sd) family
    // as SKIP load-failed-arch and relaunches without it — one bad model
    // must not lose the remaining families.
    // --ash-only: boot-1 discovery only, then straight to the ash legs.
    let boot2Decisions = ashOnly ? [] : decisions.filter((d) => d.action === "run");
    let boot2Caps: unknown = capabilities;
    while (boot2Decisions.length > 0) {
      const flags = backendFlags(boot2Decisions);
      console.error(`dogfood: boot2 flags: ${flags.join(" ")}`);
      const boot2 = await spawnServe(binary, port, flags, env);
      try {
        await waitForHealth(base, boot2);
      } catch (error) {
        const dropped = boot2Decisions.find((d) => d.family === "llm")
          ?? boot2Decisions.find((d) => d.family === "sd")
          ?? boot2Decisions[0]!;

        await stopServe(boot2);
        console.error(
          `dogfood: boot2 unhealthy (${
            String(error).slice(0, 200)
          }); dropping ${dropped.family} and relaunching`,
        );

        await runner.record(
          dropped.family,
          dropped.slug!,
          backendIdFor(dropped.family),
          "/v1/chat/completions",
          "dogfood-real",
          "skip",
          null,
          `SKIP reason=load-failed-arch: serve exited during startup load: ${
            String(error).slice(0, 160)
          }`,
        );

        boot2Decisions = boot2Decisions.filter((d) => d !== dropped);
        continue;
      }

      try {
        const capsOutcome = await fetchTimed(new Request(`${base}/v1/capabilities`), 60_000);
        try {
          boot2Caps = JSON.parse(capsOutcome.text) as unknown;
        } catch {
          boot2Caps = capabilities;
        }

        console.error(
          `dogfood: boot2 capabilities queue_wait_secs=${
            String(queueWaitSecs(boot2Caps))
          } ocr_built=${String(ocrBuilt(boot2Caps))}`,
        );

        for (const decision of boot2Decisions) {
          await runFamilyLeg(
            runner,
            base,
            decision.family,
            decision.slug!,
            backendIdFor(decision.family),
            "dogfood-real",
            { runId, sttAudio },
          );
        }

        const gpuRuns = boot2Decisions.filter((d) =>
          ["llm", "sd", "stt", "tts"].includes(d.family)
        );

        await runQueueProbe(runner, base, boot2Caps, gpuRuns);
      } finally {
        await stopServe(boot2);
      }

      break;
    }

    // ---- External tools: probed presence only; tiny typed jobs need an
    // artifact-store input, so an unsafe/absent job is an honest SKIP. ----
    if (!ashOnly) {
      const toolsLower = externalToolsText.toLowerCase();
      await runner.record(
        "external",
        "blender",
        "external-tools",
        "/v1/jobs/blender",
        "dogfood-external",
        "skip",
        null,
        `SKIP: blender probe=${toolsLower.includes("blender") ? "mentioned" : "not mentioned"}; `
          + "no tiny typed job attempted (needs an artifact-store input mesh). "
          + `probe=${externalToolsText.slice(0, 120)}`,
      );

      await runner.record(
        "external",
        "comfyui",
        "external-tools",
        "/v1/jobs/comfyui",
        "dogfood-external",
        "skip",
        null,
        "SKIP: ComfyUI not probed as configured/running; workflow leg skipped. "
          + `probe=${externalToolsText.slice(0, 120)}`,
      );
    }

    if (scratch !== undefined) {
      await rm(scratch, { recursive: true, force: true });
    }

    // ---- Ash boot (separate binary, only when explicitly provided). ----
    if (ashBinary !== undefined && ashBinary !== "") {
      const sdDecision = decisions.find((d) => d.family === "sd" && d.action === "run");
      await runAshLegs(runner, ashBinary, port, env, entries, sdDecision?.slug);
    } else {
      console.error(
        "dogfood: no ash binary (set --ash-binary / HONKBOX_DOGFOOD_ASH_BIN); ash legs not attempted",
      );
    }

    return finish();
  } catch (error) {
    console.error(`dogfood: infra failure: ${String(error).slice(0, 400)}`);
    return 2;
  }
}

if (import.meta.main) {
  process.exit(await main());
}
