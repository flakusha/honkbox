// Byte selection for `scripts/vendor-patches.ts`: which bytes of a patch
// file are handed to `git apply`. A sibling module (the shape
// `plan-index-parse.ts` has) because the sync script runs its whole main
// body at import time, so a test cannot import it directly.

export interface GitResult {
  rc: number;
  out: string;
  err: string;
}

/** `git apply <flags>` bound to one working tree; the argument is the patch. */
export type GitApply = (patch: Buffer) => GitResult;

export interface PatchBytes {
  /** The patch file exactly as read. */
  raw: Buffer;
  /** LF-normalized copy; present only when `raw` carries CR. */
  lf?: Buffer;
  /** CRLF-normalized copy; present only when `raw` is LF-only. */
  crlf?: Buffer;
}

/**
 * The forms a patch file takes in the wild, tried in order. A patch written
 * against CRLF vendor bytes (crates.io tarballs such as audio-cpp-sys ship
 * CRLF sources) only matches as-is. A patch file checked out on Windows with
 * core.autocrlf=true carries CRLF context lines, which `git apply` matches
 * literally against LF vendor bytes and rejects (e.g. build.rs:3287) — that
 * one needs the LF-normalized copy. The mirror case also exists: an LF patch
 * against CRLF vendor bytes (audio-cpp-sys 0.9.0's build.rs ships CRLF while
 * the 1220/1230 patches are LF) needs the CRLF-normalized copy. So `raw` is
 * tried first and the opposite-ending copy exists only as the fallback.
 */
export function patchCandidates(bytes: Buffer): PatchBytes {
  if (bytes.includes(0x0d)) {
    return {
      raw: bytes,
      lf: Buffer.from(bytes.toString("binary").replace(/\r\n/g, "\n"), "binary"),
    };
  }

  return {
    raw: bytes,
    crlf: Buffer.from(bytes.toString("binary").replace(/\n/g, "\r\n"), "binary"),
  };
}

/**
 * `git apply` with the first candidate the tree accepts. Every caller — the
 * forward `--check`, the real apply and the `--check --reverse` already-applied
 * probe — goes through here, so all three pick the same bytes for the same
 * tree: `git apply` matches identically with and without `--check`, and a
 * refused apply writes nothing, so a failed first attempt leaves the tree as
 * it was for the fallback. When both are refused the result carries the raw
 * error plus one note line naming the fallback.
 */
export function applyPatchBytes(apply: GitApply, bytes: Buffer): GitResult {
  const { raw, lf, crlf } = patchCandidates(bytes);
  const first = apply(raw);
  const fallback = lf ?? crlf;
  if (first.rc === 0 || fallback === undefined) return first;
  const alt = apply(fallback);
  if (alt.rc === 0) return alt;
  const note = lf !== undefined
    ? "the LF-normalized copy was refused too"
    : "the CRLF-normalized copy was refused too";

  return {
    rc: first.rc,
    out: first.out,
    err: `${first.err || first.out}\nnote: ${note}`,
  };
}

/** What a crate-stack patch should do on this sweep. */
export type CratePatchAction = "defer" | "skip" | "apply";

export interface CratePatchPlan {
  action: CratePatchAction;
}

/**
 * Order-aware decision for one patch of a crate's stack (importable for
 * tests; `vendor-patches.ts` consumes it per patch). A patch whose target
 * files do not exist yet is deferred, never failed — its target tree (e.g.
 * the nested audio.cpp checkout) may land later in the same sync, and a
 * second sweep picks it up. A patch the tree already carries (reverse
 * `--check` passes) is skipped. A not-applied, ready patch whose forward
 * `--check` passes is applied. `inAppliedPrefix` trusts the stack's
 * largest-reverse-applying-prefix scan: inside it, a patch that neither
 * reverse- nor forward-checks has applied context shadowed by later
 * patches and is skipped; one that forward-checks was missed by the
 * prefix (its target tree landed late) and is applied. Outside it, a
 * refused forward check is a refusal the caller surfaces by name.
 */
export function planCratePatch(
  reverse: () => GitResult,
  forward: () => GitResult,
  targetsExist: boolean,
  inAppliedPrefix: boolean,
): CratePatchPlan {
  if (!targetsExist) return { action: "defer" };
  if (reverse().rc === 0) return { action: "skip" };
  if (forward().rc === 0) return { action: "apply" };
  return { action: inAppliedPrefix ? "skip" : "apply" };
}
