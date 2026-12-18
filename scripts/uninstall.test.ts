// Uninstall CLI contract tests: spawn the script with a temp HOME so the real
// parser runs, while every filesystem effect stays inside the temp dir.
import { afterEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpBucket } from "./lib/tmp-root";

const BIN = process.platform === "win32" ? "honkbox.exe" : "honkbox";
const SCRIPT = join(import.meta.dir, "uninstall.ts");
const temps: string[] = [];

// A temp HOME with a managed link in place: <home>/bin/<BIN> -> prefix bin copy.
function sandbox(): { home: string; prefix: string; state: string; link: string; } {
  const home = mkdtempSync(join(tmpBucket("uninstall-tests"), "honkbox-uninstall-"));
  temps.push(home);
  const prefix = join(home, "share/honkbox");
  const binary = join(prefix, "bin", BIN);
  mkdirSync(join(prefix, "bin"), { recursive: true });
  writeFileSync(binary, "#!/bin/sh\n");
  const state = join(home, ".local/state/honkbox");
  mkdirSync(state, { recursive: true });
  const link = join(home, ".local/bin", BIN);
  mkdirSync(join(home, ".local/bin"), { recursive: true });
  symlinkSync(binary, link);
  return { home, prefix, state, link };
}

function run(home: string, args: string[]): { code: number; out: string; } {
  const res = Bun.spawnSync([process.execPath, SCRIPT, ...args], {
    cwd: import.meta.dir,
    env: { ...process.env, HOME: home },
    stdout: "pipe",
    stderr: "pipe",
  });

  const out = `${new TextDecoder().decode(res.stdout)}${new TextDecoder().decode(res.stderr)}`;
  return { code: res.exitCode, out };
}

afterEach(() => {
  for (const dir of temps.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("dry run suppresses the uninstalled log and keeps every path", () => {
  const { home, prefix, state, link } = sandbox();
  const res = run(home, ["--prefix", prefix, "--dry-run"]);
  expect(res.code).toBe(0);
  expect(res.out).not.toContain(`uninstalled ${link}`);
  expect(res.out).toContain(`[dry-run] remove ${link}`);
  expect(existsSync(link)).toBe(true);
  expect(existsSync(prefix)).toBe(true);
  expect(existsSync(state)).toBe(true);
});

test("--purge reaches the uninstall routine and removes the install prefix", () => {
  const { home, prefix, state, link } = sandbox();
  const res = run(home, ["--prefix", prefix, "--purge"]);
  expect(res.code).toBe(0);
  expect(res.out).toContain(`uninstalled ${link}`);
  expect(existsSync(link)).toBe(false);
  expect(existsSync(prefix)).toBe(false);
  expect(existsSync(state)).toBe(true);
});

test("default run keeps the install prefix (runtime state is never touched)", () => {
  const { home, prefix, state, link } = sandbox();
  const res = run(home, ["--prefix", prefix]);
  expect(res.code).toBe(0);
  expect(res.out).toContain(`uninstalled ${link}`);
  expect(existsSync(link)).toBe(false);
  expect(existsSync(prefix)).toBe(true);
  expect(existsSync(state)).toBe(true);
});
