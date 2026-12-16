import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// scripts/check-job-journal-includes.ts has no exports: it scans the
// relative path `crates/server/tests` from its working directory at import
// time and exits. Each case therefore gets a throwaway `.tmp/` fixture with
// that shape and drives the script through a child process with `cwd` set to
// the fixture root. No repo files are read or modified.

const SCRIPT = join(import.meta.dir, "check-job-journal-includes.ts");
const ROOT = mkdtempSync(join(import.meta.dir, "..", ".tmp", "journal-includes-"));

const ROUTES = "#[path = \"../src/routes.rs\"]";
const JOURNAL = "#[path = \"../src/job_journal.rs\"]";

/** Create `<root>/crates/server/tests/<name>` with the given text. */
function harness(name: string, text: string): void {
  const dir = join(ROOT, "crates", "server", "tests");
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, name), text);
}

function run(): { exitCode: number; stdout: string; stderr: string; } {
  const res = Bun.spawnSync(["bun", SCRIPT], { cwd: ROOT });
  return {
    exitCode: res.exitCode,
    stdout: res.stdout.toString(),
    stderr: res.stderr.toString(),
  };
}

beforeEach(() => {
  rmSync(join(ROOT, "crates", "server", "tests"), {
    recursive: true,
    force: true,
  });
});

afterEach(() => {
  rmSync(join(ROOT, "crates", "server", "tests"), {
    recursive: true,
    force: true,
  });
});

test("a harness declaring routes.rs once with the journal include passes", () => {
  harness(
    "routes_harness.rs",
    `mod routes { ${ROUTES}; }\nmod job_journal { ${JOURNAL}; }\n`,
  );
  const res = run();
  expect(res.exitCode).toBe(0);
  expect(res.stdout).toContain("1 server harnesses declare");
});

test("a routes harness without the journal include fails naming the file", () => {
  harness("routes_only.rs", `mod routes { ${ROUTES}; }\n`);
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("routes_only.rs");
  expect(res.stderr).toContain("found 0");
});

test("a duplicate journal include fails with count 2", () => {
  harness(
    "routes_dup.rs",
    `mod routes { ${ROUTES}; }\n${JOURNAL}\n${JOURNAL}\n`,
  );
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("routes_dup.rs");
  expect(res.stderr).toContain("found 2");
});

test("files without routes.rs are skipped entirely", () => {
  harness(
    "routes_harness.rs",
    `mod routes { ${ROUTES}; }\nmod job_journal { ${JOURNAL}; }\n`,
  );
  harness("unrelated.rs", "fn main() {}\n");
  const res = run();
  expect(res.exitCode).toBe(0);
  expect(res.stderr).not.toContain("unrelated.rs");
});

test("empty tests dir fails with the no-harnesses message", () => {
  mkdirSync(join(ROOT, "crates", "server", "tests"), { recursive: true });
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("no routes.rs harnesses found");
});

test("missing tests dir fails via readdir error", () => {
  const res = run();
  expect(res.exitCode).not.toBe(0);
});

test("--help exits 0 with a usage line", () => {
  const res = Bun.spawnSync(["bun", SCRIPT, "--help"], { cwd: ROOT });
  expect(res.exitCode).toBe(0);
  expect(res.stdout.toString()).toContain("Usage");
});

test("an unknown flag is a usage error with exit 2", () => {
  harness(
    "routes_harness.rs",
    `mod routes { ${ROUTES}; }\nmod job_journal { ${JOURNAL}; }\n`,
  );
  const res = Bun.spawnSync(["bun", SCRIPT, "--nope"], { cwd: ROOT });
  expect(res.exitCode).toBe(2);
});
