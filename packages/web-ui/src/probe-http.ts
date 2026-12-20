// The probe's transport: bounded fetches. A probe must never hang the
// panel, so every request runs under a deadline and a timeout is reported
// as a timeout - not as whatever the aborted fetch happens to raise.
// The pure values (the deadline, its format, the binary content-type check)
// live in probe-core.ts; this module depends on them, not the other way round.

import {
  DEFAULT_PROBE_TIMEOUT_MS,
  isBinaryContentType,
  ProbeCancelledError,
  ProbeTimeoutError,
} from "./probe-core";

export type ProbeResponse = {
  status: number;
  contentType: string;
  bodyBytes: number;
  body: string;
};

// The largest probe body the panel will buffer. A hostile or broken endpoint
// can stream an unbounded body; the deadline bounds the wait, this bounds the
// memory. A body over the cap fails the probe through the ordinary error path.
export const PROBE_BODY_CAP_BYTES = 8 * 1024 * 1024;

// Read the response body under the byte cap. Chunks are summed as they arrive;
// the moment the cap would be exceeded the stream is cancelled and the probe
// fails. A body without a stream (null) reads as empty. Under-cap bodies come
// back byte-identical to an unbounded read.
async function readBodyUnderCap(res: Response): Promise<Uint8Array> {
  const reader = res.body?.getReader();
  if (reader === undefined) return new Uint8Array(0);

  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done === true) break;
    if (value === undefined) continue;
    total += value.byteLength;
    if (total > PROBE_BODY_CAP_BYTES) {
      await reader.cancel("probe body cap exceeded");
      throw new Error("response exceeded the 8 MiB probe body cap");
    }

    chunks.push(value);
  }

  const buffer = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, offset);
    offset += chunk.byteLength;
  }

  return buffer;
}

// Run `run` under a bounded deadline. The deadline settles before the
// abort, so a timed-out request reports the timeout instead of the abort
// error a real fetch raises. An external signal (the operator's Cancel)
// settles it as a cancellation and aborts the request underneath.
async function withDeadline<T>(
  timeoutMs: number,
  run: (signal: AbortSignal) => Promise<T>,
  external?: AbortSignal,
): Promise<T> {
  if (external?.aborted === true) throw new ProbeCancelledError();

  const controller = new AbortController();
  let rejectDeadline: (reason: unknown) => void = () => {};
  const deadline = new Promise<never>((_, reject) => {
    rejectDeadline = reject;
  });

  let rejectCancel: (reason: unknown) => void = () => {};
  const cancelled = new Promise<never>((_, reject) => {
    rejectCancel = reject;
  });

  const timer = setTimeout(() => {
    rejectDeadline(new ProbeTimeoutError(timeoutMs));
    controller.abort();
  }, timeoutMs);

  const onAbort = () => {
    // The cancellation settles first, so a stopped request is never reported
    // as a timeout.
    rejectCancel(new ProbeCancelledError());
    controller.abort();
  };

  external?.addEventListener("abort", onAbort, { once: true });

  try {
    return await Promise.race([run(controller.signal), deadline, cancelled]);
  } finally {
    clearTimeout(timer);
    external?.removeEventListener("abort", onAbort);
  }
}

// Issue the probe request under a bounded deadline. The race is what bounds
// the panel: an SSE body never ends, so the read would otherwise hang for
// as long as the stream runs.
export async function probeRequest(
  url: string,
  init: RequestInit,
  timeoutMs: number = DEFAULT_PROBE_TIMEOUT_MS,
  external?: AbortSignal,
): Promise<ProbeResponse> {
  return await withDeadline(timeoutMs, async (signal) => {
    const res = await fetch(url, { ...init, signal });
    const bytes = await readBodyUnderCap(res);
    const contentType = res.headers.get("content-type") ?? "";
    return {
      status: res.status,
      contentType,
      bodyBytes: bytes.byteLength,
      body: isBinaryContentType(contentType) ? "" : new TextDecoder().decode(bytes),
    };
  }, external);
}

// The OpenAPI document is fetched under the same deadline as a probe: a hung
// document must not leave the panel on "loading…" forever.
export async function fetchDocument(
  url: string,
  timeoutMs: number = DEFAULT_PROBE_TIMEOUT_MS,
  external?: AbortSignal,
): Promise<{ status: number; body: string; }> {
  return await withDeadline(timeoutMs, async (signal) => {
    const res = await fetch(url, { signal });
    const bytes = await readBodyUnderCap(res);
    return { status: res.status, body: new TextDecoder().decode(bytes) };
  }, external);
}
