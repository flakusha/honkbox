// Cross-process lock serializing `vendor-patches.ts sync` runs.
//
// Two syncs in one checkout repopulate the shared vendor/ scratch tree under
// each other (rmSync/renameSync/extract all over it) while a build reads it.
// The lock is an exclusively-created file (O_EXCL via the "wx" flag, which is
// portable: Windows and macOS enforce it too, unlike Unix-only flock), kept
// OUTSIDE vendor/ under the machine temp root and keyed by the resolved vendor
// path, so unrelated checkouts never contend. Waiting is bounded and polls;
// a lock whose owner pid is no longer alive is reclaimed after a crash.
//
// Release is registered on process exit plus SIGINT/SIGTERM rather than a
// caller-side try/finally: sync reports failures through fail() ->
// process.exit(), which does not unwind the stack, so a finally block would
// be skipped exactly on the failure paths that matter.

import { createHash } from "node:crypto";
import { closeSync, mkdirSync, openSync, readFileSync, unlinkSync, writeSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { honkboxTmpRoot } from "./tmp-root";

const DEFAULT_TIMEOUT_MS = 10 * 60_000;
const DEFAULT_POLL_MS = 250;

interface LockOwner {
  pid: number;
}

export interface VendorLockOptions {
  /** How long to wait for a live holder before failing. */
  timeoutMs?: number;
  /** Poll interval while waiting. */
  pollMs?: number;
  /** Called once when the first wait on another holder begins. */
  log?: (message: string) => void;
}

/**
 * Deterministic lock path for a vendor directory: under the honkbox temp root,
 * named by a hash of the resolved path (lowercased on Windows, where paths are
 * case-insensitive). Pure; creates nothing.
 */
export function vendorLockPath(vendorDir: string): string {
  const resolved = resolve(vendorDir);
  const key = process.platform === "win32" ? resolved.toLowerCase() : resolved;
  const digest = createHash("sha256").update(key).digest("hex").slice(0, 16);
  return join(honkboxTmpRoot(), "locks", `vendor-sync-${digest}.lock`);
}

function readOwner(path: string): LockOwner | null {
  try {
    const raw = JSON.parse(readFileSync(path, "utf8")) as Partial<LockOwner>;
    return typeof raw.pid === "number" && Number.isInteger(raw.pid) && raw.pid > 0
      ? { pid: raw.pid }
      : null;
  } catch {
    return null;
  }
}

/** Signal 0 probes existence only: ESRCH means gone, EPERM means alive. */
function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === "EPERM";
  }
}

function sleep(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

function unlinkQuiet(path: string): void {
  try {
    unlinkSync(path);
  } catch {
    // Already gone (or reclaimed by a peer): nothing to release.
  }
}

function installRelease(lockPath: string): () => void {
  let released = false;
  const release = (): void => {
    if (released) return;
    released = true;
    process.removeListener("exit", release);
    process.removeListener("SIGINT", onSigint);
    process.removeListener("SIGTERM", onSigterm);
    unlinkQuiet(lockPath);
  };

  const onSigint = (): void => {
    release();
    process.exit(130);
  };

  const onSigterm = (): void => {
    release();
    process.exit(143);
  };

  process.once("exit", release);
  process.once("SIGINT", onSigint);
  process.once("SIGTERM", onSigterm);
  return release;
}

/**
 * Acquire the sync lock for `vendorDir`, waiting up to `timeoutMs` for a live
 * holder. Returns an idempotent release function; release is also wired to
 * process exit and SIGINT/SIGTERM.
 */
export function acquireVendorLock(
  vendorDir: string,
  options: VendorLockOptions = {},
): () => void {
  const lockPath = vendorLockPath(vendorDir);
  mkdirSync(dirname(lockPath), { recursive: true });
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const pollMs = options.pollMs ?? DEFAULT_POLL_MS;
  const deadline = Date.now() + timeoutMs;
  let announced = false;

  for (;;) {
    try {
      const fd = openSync(lockPath, "wx");
      try {
        writeSync(fd, JSON.stringify({ pid: process.pid, at: new Date().toISOString() }));
      } finally {
        closeSync(fd);
      }

      return installRelease(lockPath);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    }

    let owner = readOwner(lockPath);
    if (owner === null) {
      // A holder writes its pid right after creating the file; one re-read
      // covers that window before unparsable content is treated as a crash.
      sleep(pollMs);
      owner = readOwner(lockPath);
      if (owner === null) {
        // ponytail: concurrent reclaimers can unlink a peer's fresh lock in
        // this window; harmless enough (the loser just retries), revisit with
        // an atomic compare-and-delete if sync ever becomes frequent.
        unlinkQuiet(lockPath);
        continue;
      }
    }

    if (!pidAlive(owner.pid)) {
      unlinkQuiet(lockPath);
      continue;
    }

    if (Date.now() >= deadline) {
      throw new Error(
        `timed out after ${timeoutMs}ms waiting for the vendor sync lock ${lockPath} `
          + `held by pid ${owner.pid}; another sync may still be running`,
      );
    }

    if (!announced) {
      announced = true;
      options.log?.(`waiting for the vendor sync lock held by pid ${owner.pid}`);
    }

    sleep(pollMs);
  }
}
