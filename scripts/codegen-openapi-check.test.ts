// Tests for scripts/codegen-openapi-check.ts. The script has no exports: it
// runs its checks at import time, so every test dynamically imports a
// cache-busted copy — this test intentionally exercises the module-loading
// boundary, which a static import cannot do — with mocked boundaries
// (node:fs readdirSync, Bun.spawn for the cargo codegen subprocess, Bun.file
// for the salvo route sources) and a scratch cwd so the generated
// openapi.json lands in a temp dir. Deterministic, isolated, no network, no
// cargo.
import { afterEach, beforeEach, describe, expect, mock, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import * as realFs from "node:fs";
import { join } from "node:path";
import { tmpBucket } from "./lib/tmp-root";

// eslint-disable-next-line no-underscore-dangle -- read only via the ++ below
let _caseCounter = 0;
let captured: { logs: string[]; errors: string[]; exitCode: number | null; } = {
  logs: [],
  errors: [],
  exitCode: null,
};
let saved: {
  log: typeof console.log;
  error: typeof console.error;
  exit: typeof process.exit;
  spawn: typeof Bun.spawn;
  file: typeof Bun.file;
  cwd: string;
} | null = null;

async function runScript(routerSrc: string, payload: object): Promise<void> {
  const state = { logs: [] as string[], errors: [] as string[], exitCode: null as number | null };
  captured = state;
  saved = {
    log: console.log,
    error: console.error,
    exit: process.exit,
    spawn: Bun.spawn,
    file: Bun.file,
    cwd: process.cwd(),
  };
  console.log = (msg) => state.logs.push(String(msg));
  console.error = (msg) => state.errors.push(String(msg));
  process.exit = ((code?: number) => {
    state.exitCode = code ?? 0;
    throw new Error(`__exit_${code ?? 0}`);
  }) as typeof process.exit;
  (Bun as Record<string, unknown>).spawn = () => ({
    stdout: new Response(JSON.stringify(payload)).body,
    exited: Promise.resolve(0),
  });
  (Bun as Record<string, unknown>).file = () => ({ text: async () => routerSrc });
  // Only readdirSync is overridden; every other fs binding stays real so the
  // script's own Bun.write keeps working.
  mock.module("node:fs", () => ({ ...realFs, readdirSync: () => ["routes.rs"] }));
  try {
    await import(`./codegen-openapi-check.ts?case=${++_caseCounter}`);
  } catch (error) {
    if (!(error instanceof Error) || !error.message.startsWith("__exit_")) throw error;
  }
}

const doc = (paths: string[]) => ({
  utoipa: JSON.stringify({
    paths: Object.fromEntries(paths.map((p) => [p, {}])),
    components: { schemas: {} },
  }),
  salvo: JSON.stringify({ paths: {}, components: { schemas: {} } }),
});

// Fixtures must carry a `.push(salvo_routes::…::router())` mount line: the
// script derives the router files to scan from mounts in salvo_app.rs, and
// the Bun.file mock serves fixture text for every path (app + router files).
describe("codegen-openapi-check", () => {
  beforeEach(() => {
    process.chdir(mkdtempSync(join(tmpBucket("codegen-check-tests"), "cwd-")));
  });

  afterEach(() => {
    if (saved) {
      console.log = saved.log;
      console.error = saved.error;
      process.exit = saved.exit;
      Bun.spawn = saved.spawn;
      Bun.file = saved.file;
      // mock.module is process-global and outlives the describe block: without
      // this rebinding, the overridden readdirSync leaks into later test files
      // in the same non-isolated bun test run.
      mock.module("node:fs", () => realFs);
      process.chdir(saved.cwd);
    }
  });

  test("mounted literal route missing from the OpenAPI doc fails the gate", async () => {
    await runScript(
      `.push(salvo_routes::fixture::router())
let r = Router::with_path("/v1/missing");`,
      doc([]),
    );
    expect(captured.exitCode).toBe(1);
    expect(captured.errors.join("\n")).toContain(
      "1 mounted route(s) missing from the OpenAPI document",
    );
    expect(captured.errors.join("\n")).toContain("/v1/missing");
  });

  test("mounted literal route present in the OpenAPI doc passes", async () => {
    await runScript(
      `.push(salvo_routes::fixture::router())
let r = Router::with_path("/v1/present");`,
      doc(["/v1/present"]),
    );
    expect(captured.exitCode).toBeNull();
    expect(captured.logs.join("\n")).toContain("openapi covers all 1 mounted routes");
  });

  test("tail-wildcard mount matches the documented single-param path", async () => {
    await runScript(
      `.push(salvo_routes::fixture::router())
let r = Router::with_path("/v1/x/{**id}");`,
      doc(["/v1/x/{id}"]),
    );
    expect(captured.exitCode).toBeNull();
    expect(captured.logs.join("\n")).toContain("openapi covers all 1 mounted routes");
  });

  test("const mount with no resolvable const fails loudly", async () => {
    // scanMountedRoutes resolves `Router::with_path(SOME_CONST)` only via a
    // `const SOME_CONST: &str = "…"` under crates/server/src; the mocked
    // scratch cwd has none, so the mount is unresolved and the gate exits 1
    // instead of silently dropping the route (previous known-gap behavior).
    await runScript(
      `.push(salvo_routes::fixture::router())
let r = Router::with_path(SOME_CONST);`,
      doc([]),
    );
    expect(captured.exitCode).toBe(1);
    expect(captured.errors.join("\n")).toContain(
      "mounted route(s) not resolvable to a path: SOME_CONST",
    );
  });
});
