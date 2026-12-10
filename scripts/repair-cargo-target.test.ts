import { afterEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { repairTarget } from "./repair-cargo-target";

const REPO_DIR = resolve(import.meta.dir, "..");
const SCRIPT = join(import.meta.dir, "repair-cargo-target.ts");

// Synthetic Cargo target fixture: a consistent crate (build dir present) and a stale
// crate (build dir pruned, fingerprint + deps left behind). Cleans up per test.

let fixture: string | null = null;

function makeFixture(): string {
  const root = mkdtempSync(join(REPO_DIR, ".tmp", "repair-fixture-"));
  writeFileSync(join(root, "CACHEDIR.TAG"), "Sig=42\n");
  const fp = join(root, "debug", ".fingerprint");
  const build = join(root, "debug", "build");
  const deps = join(root, "debug", "deps");
  // Consistent: build/<crate>/<hash> present.
  mkdirSync(join(fp, "syn-0123456789abcdef"), { recursive: true });
  writeFileSync(join(fp, "syn-0123456789abcdef", "dep-lib-syn"), "x");
  mkdirSync(join(build, "syn", "0123456789abcdef", "out"), { recursive: true });
  // Stale: build/<crate>/<hash> pruned, fingerprint + deps remain.
  mkdirSync(join(fp, "quote-fedcba9876543210"), { recursive: true });
  writeFileSync(join(fp, "quote-fedcba9876543210", "dep-lib-quote"), "yy");
  mkdirSync(deps, { recursive: true });
  writeFileSync(join(deps, "quote-fedcba9876543210.rlib"), "rlib");
  writeFileSync(join(deps, "quote-fedcba9876543210.d"), "dep");
  writeFileSync(join(deps, "syn-0123456789abcdef.rlib"), "keep");
  return root;
}

afterEach(() => {
  if (fixture) rmSync(fixture, { recursive: true, force: true });
  fixture = null;
});

test("dry-run reports stale without deleting", () => {
  fixture = makeFixture();
  const counts = repairTarget(fixture, false);
  expect(counts.scanned).toBe(2);
  expect(counts.kept).toBe(1);
  expect(counts.stale).toBe(1);
  expect(counts.depsDeleted).toBe(2);
  expect(counts.bytesFreed).toBeGreaterThan(0);
  expect(existsSync(join(fixture, "debug/.fingerprint/quote-fedcba9876543210"))).toBe(true);
  expect(existsSync(join(fixture, "debug/deps/quote-fedcba9876543210.rlib"))).toBe(true);
});

test("apply deletes stale fingerprint and deps, keeps consistent crate", () => {
  fixture = makeFixture();
  const counts = repairTarget(fixture, true);
  expect(counts.stale).toBe(1);
  expect(counts.kept).toBe(1);
  expect(existsSync(join(fixture, "debug/.fingerprint/quote-fedcba9876543210"))).toBe(false);
  expect(existsSync(join(fixture, "debug/deps/quote-fedcba9876543210.rlib"))).toBe(false);
  expect(existsSync(join(fixture, "debug/deps/quote-fedcba9876543210.d"))).toBe(false);
  expect(existsSync(join(fixture, "debug/.fingerprint/syn-0123456789abcdef"))).toBe(true);
  expect(existsSync(join(fixture, "debug/deps/syn-0123456789abcdef.rlib"))).toBe(true);
});

test("apply is idempotent", () => {
  fixture = makeFixture();
  repairTarget(fixture, true);
  const again = repairTarget(fixture, true);
  expect(again.stale).toBe(0);
  expect(again.scanned).toBe(1);
  expect(again.kept).toBe(1);
});

test("CLI dry-run via --target reports counts and deletes nothing", () => {
  fixture = makeFixture();
  const run = Bun.spawnSync(["bun", SCRIPT, "--target", fixture, "--force-active"], {
    cwd: REPO_DIR,
  });
  expect(run.exitCode).toBe(0);
  expect(run.stdout.toString()).toContain("scanned=2 kept=1 stale=1 depsDeleted=2");
  expect(existsSync(join(fixture, "debug/.fingerprint/quote-fedcba9876543210"))).toBe(true);
});

test("CLI rejects relative --target and missing target dir", () => {
  const rel = Bun.spawnSync(["bun", SCRIPT, "--target", "relative/path"], { cwd: REPO_DIR });
  expect(rel.exitCode).not.toBe(0);

  const missing = Bun.spawnSync([
    "bun",
    SCRIPT,
    "--target",
    join(REPO_DIR, ".tmp", "no-such-target-xyz"),
  ], {
    cwd: REPO_DIR,
  });
  expect(missing.exitCode).not.toBe(0);
  expect(missing.stderr.toString()).toContain("target dir missing");
});
