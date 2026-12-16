import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

// scripts/audit-gpu-slot.ts derives its GPU routes from the RELATIVE paths
// `crates/server/src/routes.rs`, `routes/`, `salvo_routes/` and audits
// `crates/server/tests` from its working directory at import time. Each case
// therefore gets a throwaway `.tmp/` fixture with that shape and drives the
// script through a child process with `cwd` set to the fixture root. No repo
// files are read or modified.

const SCRIPT = join(import.meta.dir, "audit-gpu-slot.ts");
const ROOT = mkdtempSync(join(import.meta.dir, "..", ".tmp", "gpu-slot-"));

/** Create `<root>/<rel>` with the given text (parent dirs included). */
function file(rel: string, text: string): void {
  const full = join(ROOT, rel);
  mkdirSync(dirname(full), { recursive: true });
  writeFileSync(full, text);
}

/** Minimal server tree whose salvo chain maps /v1/generate to a GPU handler. */
function fixture(routesRs: string, testRs: string): void {
  file("crates/server/src/routes.rs", routesRs);
  mkdirSync(join(ROOT, "crates/server/src/routes"), { recursive: true });
  file(
    "crates/server/src/salvo_routes/gpu.rs",
    "pub fn gpu_router() -> Router {\n    Router::with_path(\"/v1/generate\").post(routes::post_generate)\n}\n",
  );
  file("crates/server/tests/api.rs", testRs);
}

function run(args: string[] = []): { exitCode: number; stdout: string; stderr: string; } {
  const res = Bun.spawnSync(["bun", SCRIPT, ...args], { cwd: ROOT });
  return {
    exitCode: res.exitCode,
    stdout: res.stdout.toString(),
    stderr: res.stderr.toString(),
  };
}

beforeEach(() => {
  rmSync(join(ROOT, "crates"), { recursive: true, force: true });
});

afterEach(() => {
  rmSync(join(ROOT, "crates"), { recursive: true, force: true });
});

const GPU_HANDLER =
  "pub fn post_generate() {\n    admission::acquire(honkbox_residency::ResourceKind::Llm);\n}\n";

test("every GPU-requesting test holding a lock passes with exit 0", () => {
  fixture(
    GPU_HANDLER,
    "#[tokio::test]\nasync fn generate_is_serialized() {\n    let _g = SLOT_LOCK.lock();\n    let res = raw_post(app, \"/v1/generate\", \"{}\");\n}\n",
  );
  const res = run();
  expect(res.exitCode).toBe(0);
  expect(res.stdout).toContain("/v1/generate (routes::post_generate)");
  expect(res.stdout).toContain("OK: every GPU-requesting test is serialized by a lock");
});

test("an unserialized GPU request is a finding with exit 1", () => {
  fixture(
    GPU_HANDLER,
    "#[tokio::test]\nasync fn generate_without_lock_races() {\n    let res = raw_post(app, \"/v1/generate\", \"{}\");\n}\n",
  );
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("GPU-SLOT SERIALIZATION FINDINGS:");
  expect(res.stderr).toContain("api.rs:generate_without_lock_races — unserialized GPU request");
});

test("--help exits 0 with a usage line", () => {
  const res = run(["--help"]);
  expect(res.exitCode).toBe(0);
  expect(res.stdout).toContain("Usage");
});

test("an unknown flag is a usage error with exit 2", () => {
  const res = run(["--nope"]);
  expect(res.exitCode).toBe(2);
});
