import { afterEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, sep } from "node:path";
import { acquireVendorLock, vendorLockPath } from "./vendor-lock";

// Throwaway vendor dirs under the in-root .tmp; the lock itself lands in the
// machine temp root, keyed by each dir's resolved path.
const SCRATCH = join(import.meta.dir, "..", "..", ".tmp", `vendor-lock-test-${process.pid}`);
const created: string[] = [];

function scratchVendor(name: string): string {
  const dir = join(SCRATCH, name, "vendor");
  mkdirSync(dir, { recursive: true });
  created.push(join(SCRATCH, name));
  return dir;
}

afterEach(() => {
  for (const dir of created.splice(0)) rmSync(dir, { recursive: true, force: true });
});

test("acquire locks outside vendor and release removes the lock", () => {
  const vendor = scratchVendor("basic");
  const lockPath = vendorLockPath(vendor);
  expect(lockPath.startsWith(vendor + sep)).toBe(false);

  const release = acquireVendorLock(vendor, { timeoutMs: 1000, pollMs: 10 });
  expect(existsSync(lockPath)).toBe(true);
  expect(JSON.parse(readFileSync(lockPath, "utf8")).pid).toBe(process.pid);

  release();
  expect(existsSync(lockPath)).toBe(false);
  release();
});

test("a live holder blocks the next acquire until the bounded wait expires", () => {
  const vendor = scratchVendor("held");
  const release = acquireVendorLock(vendor, { timeoutMs: 1000, pollMs: 10 });
  const started = Date.now();
  expect(() => acquireVendorLock(vendor, { timeoutMs: 120, pollMs: 10 })).toThrow(
    /timed out/,
  );
  expect(Date.now() - started).toBeGreaterThanOrEqual(120);
  release();
});

test("a lock owned by a dead pid is reclaimed instead of blocking", () => {
  const vendor = scratchVendor("stale");
  const lockPath = vendorLockPath(vendor);
  mkdirSync(dirname(lockPath), { recursive: true });
  const dead = Bun.spawnSync([process.execPath, "-e", "0"]).pid;
  writeFileSync(lockPath, JSON.stringify({ pid: dead }));

  const release = acquireVendorLock(vendor, { timeoutMs: 1000, pollMs: 10 });
  expect(JSON.parse(readFileSync(lockPath, "utf8")).pid).toBe(process.pid);
  release();
});

test("an unparsable lock is reclaimed after the re-read grace", () => {
  const vendor = scratchVendor("garbage");
  const lockPath = vendorLockPath(vendor);
  mkdirSync(dirname(lockPath), { recursive: true });
  writeFileSync(lockPath, "");

  const release = acquireVendorLock(vendor, { timeoutMs: 1000, pollMs: 10 });
  expect(JSON.parse(readFileSync(lockPath, "utf8")).pid).toBe(process.pid);
  release();
});

test("different vendor paths get independent locks", () => {
  const releaseA = acquireVendorLock(scratchVendor("a"), { timeoutMs: 1000, pollMs: 10 });
  const releaseB = acquireVendorLock(scratchVendor("b"), { timeoutMs: 1000, pollMs: 10 });
  releaseA();
  releaseB();
});
