import { closeSync, openSync, readFileSync, unlinkSync, writeSync } from "node:fs";
import { join } from "node:path";

export const VENDOR_SYNC_LOCK_PATH = (root: string): string => join(root, ".vendor-sync.lock");

function isAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code !== "ESRCH";
  }
}

export interface VendorSyncLock {
  path: string;
  release(): void;
}

export interface AcquireOptions {
  timeoutMs?: number;
}

export function acquireVendorSyncLock(
  root: string,
  options: AcquireOptions = {},
): VendorSyncLock {
  const lockPath = VENDOR_SYNC_LOCK_PATH(root);
  const timeoutMs = options.timeoutMs ?? 30_000;
  const deadline = Date.now() + timeoutMs;

  while (true) {
    let fd: number;
    try {
      fd = openSync(lockPath, "wx");
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== "EEXIST") throw error;

      let ownerPid: number | null = null;
      try {
        const raw = readFileSync(lockPath, "utf8").trim();
        const parsed = Number(raw);
        if (Number.isInteger(parsed)) ownerPid = parsed;
      } catch {
        // unreadable lock file: treat as live to avoid races
      }

      if (ownerPid !== null && !isAlive(ownerPid)) {
        try {
          unlinkSync(lockPath);
        } catch {
          // another process may have removed it; retry loop handles it
        }

        continue;
      }

      if (Date.now() >= deadline) {
        throw new Error(`vendor sync lock: timed out waiting for ${lockPath}`, { cause: error });
      }

      const wait = Math.min(50, Math.max(1, deadline - Date.now()));
      Bun.sleepSync(wait);
      continue;
    }

    try {
      writeSync(fd, String(process.pid));
    } finally {
      closeSync(fd);
    }

    let released = false;
    const release = (): void => {
      if (released) return;
      released = true;
      try {
        unlinkSync(lockPath);
      } catch {
        // already removed (stale recovery or another owner); ignore
      }
    };

    process.on("exit", release);
    return { path: lockPath, release };
  }
}
