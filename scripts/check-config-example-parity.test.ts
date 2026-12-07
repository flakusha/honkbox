import { expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const SCRIPT = join(import.meta.dir, "check-config-example-parity.ts");
const SCRATCH = join(import.meta.dir, "..", ".tmp");

function withRepo(run: (root: string) => void): void {
  mkdirSync(SCRATCH, { recursive: true });
  const root = mkdtempSync(join(SCRATCH, "honkbox-config-example-"));
  try {
    run(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

function runGate(root: string): { code: number; stdout: string; stderr: string; } {
  const result = spawnSync("bun", [SCRIPT, root], { encoding: "utf8" });
  return { code: result.status ?? -1, stdout: result.stdout ?? "", stderr: result.stderr ?? "" };
}

const ALL = [
  "core",
  "server",
  "ledger",
  "auth",
  "safety",
  "python",
  "models",
  "discovery",
  "jobs",
  "swap",
  "artifacts",
  "mesh",
  "apps",
  "tools",
  "licenses",
  "llm",
  "vision",
];

test("accepts an example with every FileConfig section", () => {
  withRepo((root) => {
    writeFileSync(join(root, "honkbox.example.toml"), ALL.map((s) => `[${s}]\n`).join(""));
    const result = runGate(root);
    expect(result.code).toBe(0);
  });
});

test("fails when a FileConfig section is missing", () => {
  withRepo((root) => {
    const subset = ALL.filter((s) => s !== "ledger");
    writeFileSync(join(root, "honkbox.example.toml"), subset.map((s) => `[${s}]\n`).join(""));
    const result = runGate(root);
    expect(result.code).toBe(1);
    expect(result.stderr).toContain("MISSING SECTION: [ledger]");
  });
});
