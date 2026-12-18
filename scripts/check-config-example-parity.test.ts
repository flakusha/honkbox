import { expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const SCRIPT = join(import.meta.dir, "check-config-example-parity.ts");
const FILE_RS = join(import.meta.dir, "..", "crates", "server", "src", "config", "file.rs");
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

// Source of truth: the fields `serde` accepts on `FileConfig` (each field is
// one top-level TOML table, named after the field).
function loaderSections(): string[] {
  const source = readFileSync(FILE_RS, "utf8");
  const body = /struct FileConfig \{([\s\S]*?)\n\}/.exec(source)?.[1];
  if (body === undefined) throw new Error("FileConfig struct not found in config/file.rs");
  return [...body.matchAll(/^\s*pub\(super\)\s+([a-z0-9_]+)\s*:/gm)].map((m) => m[1]!);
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
  "downloads",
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

test("gates every table declared by FileConfig in crates/server/src/config/file.rs", () => {
  const loader = loaderSections();
  expect(loader.length).toBeGreaterThan(0);
  withRepo((root) => {
    writeFileSync(join(root, "honkbox.example.toml"), loader.map((s) => `[${s}]\n`).join(""));
    expect(runGate(root).code).toBe(0);

    for (const section of loader) {
      const subset = loader.filter((s) => s !== section);
      writeFileSync(join(root, "honkbox.example.toml"), subset.map((s) => `[${s}]\n`).join(""));
      const result = runGate(root);
      expect(result.code).toBe(1);
      expect(result.stderr).toContain(`MISSING SECTION: [${section}]`);
    }
  });
});

test("fails when the example has a table FileConfig does not accept", () => {
  withRepo((root) => {
    const tables = [...ALL, "not_a_file_config_table"];
    writeFileSync(join(root, "honkbox.example.toml"), tables.map((s) => `[${s}]\n`).join(""));
    const result = runGate(root);
    expect(result.code).toBe(1);
    expect(result.stderr).toContain("UNKNOWN SECTION: [not_a_file_config_table]");
  });
});
