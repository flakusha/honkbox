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
}

/**
 * The two forms a CR-bearing patch file takes in the wild. A patch written
 * against CRLF vendor bytes (crates.io tarballs such as audio-cpp-sys ship
 * CRLF sources) only matches as-is. A patch file checked out on Windows with
 * core.autocrlf=true carries CRLF context lines, which `git apply` matches
 * literally against LF vendor bytes and rejects (e.g. build.rs:3287) — that
 * one needs the LF-normalized copy. So `raw` is tried first and `lf` exists
 * only as the fallback.
 */
export function patchCandidates(bytes: Buffer): PatchBytes {
  if (!bytes.includes(0x0d)) return { raw: bytes };
  return {
    raw: bytes,
    lf: Buffer.from(bytes.toString("binary").replace(/\r\n/g, "\n"), "binary"),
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
  const { raw, lf } = patchCandidates(bytes);
  const first = apply(raw);
  if (first.rc === 0 || lf === undefined) return first;
  const fallback = apply(lf);
  if (fallback.rc === 0) return fallback;
  return {
    rc: first.rc,
    out: first.out,
    err: `${first.err || first.out}\nnote: the LF-normalized copy was refused too`,
  };
}
