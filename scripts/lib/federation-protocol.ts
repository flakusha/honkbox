// Pure AI-Horde-worker <-> local honkbox mapping layer for the federation
// worker shim (`federation-horde-shim.ts`). No I/O of any kind lives here:
// no fetch, no env, no clock — every function takes its inputs as values so
// the unit tests (`federation-protocol.test.ts`) stay hermetic.
//
// Wire shapes:
// - Horde pending job (inbound): the subset of the popped job the shim
//   consumes — `id`, `prompt`, `model`, `max_tokens`, `temperature`. Every
//   other key on the wire object is IGNORED, never forwarded (unknown-field
//   hygiene: the local body below is built field by field, not spread).
// - Local request (outbound): honkbox `POST /v1/chat/completions` body
//   (VERIFIED `crates/api-types/src/api/chat_openai.rs:212-319`
//   `OpenAiChatRequest`): `model` is REQUIRED on this route (omitted/empty
//   is a local 400), `messages` are string-content turns, `stream: false`
//   selects the single-JSON response (`OpenAiChatCompletion`,
//   chat_openai.rs:358-373) whose text we read from
//   `choices[0].message.content`.
// - Horde submit (outbound): `{id, worker_name, state, output|reason}`
//   shaped per the lane brief (`state: "ok"` + `output.text` on success,
//   `state: "failed"` + stable `reason` on refusal/failure). ASSUMED field
//   names — see .tmp/research/ReviewedFederationHordeShim-2026-12-20.md.

/** Thrown for shim configuration problems, BEFORE any network call. */
export class ConfigError extends Error {}

/** One Horde-style pending job as the shim consumes it. */
export interface HordeJob {
  // Wire objects carry other keys; the mapper ignores them (see header).
  [extra: string]: unknown;
  id: string;
  prompt?: unknown;
  model?: unknown;
  max_tokens?: unknown;
  temperature?: unknown;
}

/** The exact local `/v1/chat/completions` body the shim sends. */
export interface ChatRequestBody {
  model: string;
  messages: Array<{ role: "user"; content: string; }>;
  max_tokens: number;
  temperature: number;
  stream: false;
}

/** Successful Horde submit: result text under `output.text`. */
export interface HordeSubmitOk {
  id: string;
  worker_name: string;
  state: "ok";
  output: { text: string; };
}

/** Failed Horde submit: stable machine-readable `reason`. */
export interface HordeSubmitFailed {
  id: string;
  worker_name: string;
  state: "failed";
  reason: string;
}

export type HordeSubmit = HordeSubmitOk | HordeSubmitFailed;

/** Operator-owned caps and mapping the protocol layer needs. */
export interface ProtocolCaps {
  worker_name: string;
  /** Horde model name -> honkbox model slug/alias. */
  model_map: Record<string, string>;
  /** Refuse jobs asking for more than this many tokens (before local call). */
  max_tokens_cap: number;
  /** Refuse prompts larger than this many UTF-8 bytes (before local call). */
  max_prompt_bytes: number;
}

/** Stable oversize reasons (never prose; tests and operators key on these). */
export const REASON_OVERSIZE_MAX_TOKENS = "oversize_max_tokens";
export const REASON_OVERSIZE_PROMPT = "oversize_prompt";
export const REASON_UNKNOWN_MODEL = "unknown_model";
export const REASON_INVALID_PROMPT = "invalid_prompt";
export const REASON_INVALID_MAX_TOKENS = "invalid_max_tokens";

/**
 * Map a popped Horde job to the local chat body, or to a failed submit when
 * the job must be refused WITHOUT a local call (unknown model, oversize
 * caps, non-string prompt). Unknown job fields are never forwarded.
 */
export function mapJobToChatBody(
  job: HordeJob,
  caps: ProtocolCaps,
): { ok: true; body: ChatRequestBody; } | { ok: false; submit: HordeSubmitFailed; } {
  const fail = (reason: string): { ok: false; submit: HordeSubmitFailed; } => ({
    ok: false,
    submit: { id: job.id, worker_name: caps.worker_name, state: "failed", reason },
  });

  const slug = typeof job.model === "string" && Object.hasOwn(caps.model_map, job.model)
    ? caps.model_map[job.model]
    : undefined;

  if (slug === undefined) return fail(REASON_UNKNOWN_MODEL);

  if (typeof job.prompt !== "string" || job.prompt.length === 0) return fail(REASON_INVALID_PROMPT);
  if (Buffer.byteLength(job.prompt, "utf8") > caps.max_prompt_bytes) {
    return fail(REASON_OVERSIZE_PROMPT);
  }

  if (job.max_tokens !== undefined && typeof job.max_tokens !== "number") {
    return fail(REASON_INVALID_MAX_TOKENS);
  }

  const maxTokens = job.max_tokens ?? 256;
  if (maxTokens > caps.max_tokens_cap) return fail(REASON_OVERSIZE_MAX_TOKENS);

  const temperature = typeof job.temperature === "number" ? job.temperature : 0.7;

  return {
    ok: true,
    body: {
      model: slug,
      messages: [{ role: "user", content: job.prompt }],
      max_tokens: maxTokens,
      temperature,
      stream: false,
    },
  };
}

/**
 * Map a local honkbox `OpenAiChatCompletion` response to a successful Horde
 * submit. Reads only `choices[0].message.content`; empty choices yield a
 * failed submit (`empty_completion`) rather than an empty ok payload.
 */
export function mapCompletionToSubmit(
  jobId: string,
  workerName: string,
  completion: unknown,
): HordeSubmit {
  const choices = (completion as { choices?: unknown; } | null)?.choices;
  const first = Array.isArray(choices) ? choices[0] : undefined;
  const content = (first as { message?: { content?: unknown; }; } | undefined)?.message?.content;
  if (typeof content !== "string") {
    return { id: jobId, worker_name: workerName, state: "failed", reason: "empty_completion" };
  }

  return { id: jobId, worker_name: workerName, state: "ok", output: { text: content } };
}

/**
 * Map a failed local call to a Horde submit: 4xx becomes a failed submit
 * carrying the upstream status text; 5xx and network errors return `null`
 * so the caller leaves the job unsubmitted (retried on the next poll).
 */
export function mapLocalFailure(
  jobId: string,
  workerName: string,
  status: number | null,
  statusText: string,
): HordeSubmitFailed | null {
  if (status === null || status >= 500) return null;
  const reason = `local_${status}${statusText === "" ? "" : `_${statusText}`}`
    .toLowerCase()
    .replace(/[^a-z0-9_.-]+/g, "_");

  return { id: jobId, worker_name: workerName, state: "failed", reason };
}

/**
 * Bounded FIFO set of remote job ids: `add` reports whether the id is new
 * and remembers it; once `max` ids are held the oldest is evicted. Same id
 * is therefore never processed twice across polls (in-memory only; restart
 * re-dedupe relies on the Horde-side idempotent submit semantics).
 */
export class SeenJobs {
  private readonly seen = new Set<string>();
  private readonly queue: string[] = [];

  constructor(private readonly max = 4096) {
    if (!Number.isInteger(max) || max < 1) {
      throw new ConfigError("SeenJobs max must be a positive integer");
    }
  }

  /** True (and records the id) only on first sight of `id`. */
  add(id: string): boolean {
    if (this.seen.has(id)) return false;
    this.seen.add(id);
    this.queue.push(id);
    if (this.queue.length > this.max) {
      const oldest = this.queue.shift();
      if (oldest !== undefined) this.seen.delete(oldest);
    }

    return true;
  }

  /**
   * Forget a deferred job id: dropped from the set and from the FIFO
   * order; a later add(id) returns true again and re-enters at the tail.
   */
  remove(id: string): void {
    if (!this.seen.delete(id)) return;
    const at = this.queue.indexOf(id);
    if (at !== -1) this.queue.splice(at, 1);
  }

  get size(): number {
    return this.seen.size;
  }
}
