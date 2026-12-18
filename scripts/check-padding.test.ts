// Tests for scripts/check-padding.ts. The script has no exports and scans
// fixed ROOTS ("scripts", "packages/web-ui/src") relative to cwd, so each
// test dynamically imports a cache-busted copy — this test intentionally
// exercises the module-loading boundary, which a static import cannot do —
// with cwd pointed at a temp dir containing its own scripts/ tree and argv
// pointed at that tree. The /tmp isolation is deliberate: cwd-relative
// scanning would otherwise read (and with --fix, rewrite) repo files.
// Deterministic and isolated; never touches repo files.
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpBucket } from "./lib/tmp-root";

// eslint-disable-next-line no-underscore-dangle -- read only via the ++ below
let _runCounter = 0;
let captured: { logs: string[]; errors: string[]; exitCode: number | null; } = {
  logs: [],
  errors: [],
  exitCode: null,
};
let saved: {
  log: typeof console.log;
  error: typeof console.error;
  exit: typeof process.exit;
  cwd: string;
  argv: string[];
} | null = null;

async function runPadding(args: string[] = []): Promise<string> {
  const state = { logs: [] as string[], errors: [] as string[], exitCode: null as number | null };
  captured = state;
  saved = {
    log: console.log,
    error: console.error,
    exit: process.exit,
    cwd: process.cwd(),
    argv: process.argv,
  };
  console.log = (msg) => state.logs.push(String(msg));
  console.error = (msg) => state.errors.push(String(msg));
  process.exit = ((code?: number) => {
    state.exitCode = code ?? 0;
    throw new Error(`__exit_${code ?? 0}`);
  }) as typeof process.exit;
  process.argv = ["bun", "check-padding", ...args];
  process.chdir(worktree);
  try {
    await import(`./check-padding.ts?run=${++_runCounter}`);
  } catch (error) {
    if (!(error instanceof Error) || !error.message.startsWith("__exit_")) throw error;
  }
  return state.logs.join("\n");
}

let worktree = "";

const BAD = `const a = [
  1,
  2,
];
const b = 3;
`;
const GOOD = `const a = [
  1,
  2,
];

const b = 3;
`;

describe("check-padding", () => {
  beforeEach(() => {
    worktree = mkdtempSync(join(tmpBucket("check-padding-tests"), "wt-"));
  });

  afterEach(() => {
    if (saved) {
      console.log = saved.log;
      console.error = saved.error;
      process.exit = saved.exit;
      process.chdir(saved.cwd);
      process.argv = saved.argv;
    }
  });

  test("multiline statement without a trailing blank line is reported and exits 1", async () => {
    mkdirSync(join(worktree, "scripts"), { recursive: true });
    writeFileSync(join(worktree, "scripts", "bad.ts"), BAD);
    const logs = await runPadding();
    expect(captured.exitCode).toBe(1);
    expect(logs).toContain(join("scripts", "bad.ts"));
    expect(logs).toContain("missing blank line after multiline statement");
    expect(logs).toContain("1 padding site(s) need a blank line");
  });

  test("multiline statement followed by a blank line passes", async () => {
    mkdirSync(join(worktree, "scripts"), { recursive: true });
    writeFileSync(join(worktree, "scripts", "good.ts"), GOOD);
    await runPadding();
    expect(captured.exitCode).toBeNull();
    expect(captured.logs.join("\n")).toContain("0 padding site(s) need a blank line");
  });

  test("blank and comment-only lines after a multiline statement are free", async () => {
    mkdirSync(join(worktree, "scripts"), { recursive: true });
    writeFileSync(
      join(worktree, "scripts", "comments.ts"),
      `const a = [
  1,
];
// a comment

const b = 3;
`,
    );
    await runPadding();
    expect(captured.exitCode).toBeNull();
    expect(captured.logs.join("\n")).toContain("0 padding site(s) need a blank line");
  });

  test("--fix inserts the missing blank line in a temp file", async () => {
    mkdirSync(join(worktree, "scripts"), { recursive: true });
    const target = join(worktree, "scripts", "fixable.ts");
    writeFileSync(target, BAD);
    const logs = await runPadding(["--fix"]);
    expect(captured.exitCode).toBeNull();
    expect(logs).toContain("fixed 1 padding site(s)");
    expect(readFileSync(target, "utf8")).toContain("];\n\nconst b = 3;");
  });
});
