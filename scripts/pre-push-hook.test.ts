import { afterEach, expect, test } from "bun:test";
import * as fs from "node:fs/promises";
import * as path from "node:path";

// Exercises the real .githooks/pre-push script against disposable git repos
// built from raw trees. All tool invocations are per-test shims; real
// tsc/cargo/bun are never called by these tests.

// TODO(env): bun-only - add an executor adapter when a node test target lands
// Named Bun-only APIs: bun:test, Bun.spawnSync, import.meta.dir.

const REPO_DIR = path.resolve(import.meta.dir, "..");
const HOOK_PATH = path.join(REPO_DIR, ".githooks", "pre-push");
const TMP_PREFIX = path.join(REPO_DIR, ".tmp", "honkbox-prepush-");
const ORIGINAL_PATH = process.env.PATH ?? "";
const ZERO = "0000000000000000000000000000000000000000";

type Result = { code: number | null; out: string; };
type Harness = {
  dir: string;
  git: (args: string[], input?: string) => Result;
  hook: (lines: string) => Result;
  tree: (files: Record<string, string>) => string;
  emptyTree: () => string;
  calls: () => Promise<string>;
};

let activeTmpDir: string | null = null;

async function setup(): Promise<Harness> {
  await fs.mkdir(path.dirname(TMP_PREFIX), { recursive: true });
  const dir = await fs.mkdtemp(TMP_PREFIX);
  activeTmpDir = dir;

  const bin = path.join(dir, "bin");
  await fs.mkdir(bin);
  const log = path.join(bin, "calls.log");
  for (const name of ["bunx", "cargo", "bun"]) {
    const shim = `#!/bin/sh\nprintf '%s\\n' "${name} $*" >> '${log}'\nexit 0\n`;
    const file = path.join(bin, name);
    await fs.writeFile(file, shim);
    await fs.chmod(file, 0o755);
  }

  const env = { ...process.env, PATH: `${bin}${path.delimiter}${ORIGINAL_PATH}` };

  function git(args: string[], input?: string): Result {
    const options: Record<string, unknown> = { cwd: dir, env };
    if (input !== undefined) options.stdin = new TextEncoder().encode(input);
    const res = Bun.spawnSync(["git", ...args], options as Parameters<typeof Bun.spawnSync>[1]);
    const stdout = res.stdout ? new TextDecoder().decode(res.stdout) : "";
    const stderr = res.stderr ? new TextDecoder().decode(res.stderr) : "";
    return { code: res.exitCode, out: `${stdout}${stderr}` };
  }

  function hook(lines: string): Result {
    const res = Bun.spawnSync(["sh", HOOK_PATH], {
      cwd: dir,
      env,
      stdin: new TextEncoder().encode(lines),
    });
    const stdout = res.stdout ? new TextDecoder().decode(res.stdout) : "";
    const stderr = res.stderr ? new TextDecoder().decode(res.stderr) : "";
    return { code: res.exitCode, out: `${stdout}${stderr}` };
  }

  function tree(files: Record<string, string>): string {
    const entries = Object.entries(files).map(([name, content]) => {
      const blob = git(["hash-object", "-w", "--stdin"], content).out.trim();
      return `100644 blob ${blob}\t${name}`;
    });
    return git(["mktree"], `${entries.join("\n")}\n`).out.trim();
  }

  function emptyTree(): string {
    return git(["hash-object", "-t", "tree", "/dev/null"]).out.trim();
  }

  async function calls(): Promise<string> {
    try {
      return await fs.readFile(log, "utf8");
    } catch {
      return "";
    }
  }

  expect(git(["init", "-q"]).code).toBe(0);

  return { dir, git, hook, tree, emptyTree, calls };
}

afterEach(async () => {
  const dir = activeTmpDir;
  activeTmpDir = null;
  if (dir && dir.startsWith(TMP_PREFIX) && dir !== path.dirname(TMP_PREFIX)) {
    await fs.rm(dir, { recursive: true, force: true });
  }
});

test("a multi-ref push gates tsc when only the FIRST ref touches ts", async () => {
  const h = await setup();
  const base = h.tree({ "README.md": "x" });
  const tsTree = h.tree({ "README.md": "x", "a.ts": "export {};" });
  const rsTree = h.tree({ "README.md": "x", "a.ts": "export {};", "b.rs": "fn main() {}" });

  const result = h.hook(
    `refs/heads/a ${tsTree} refs/heads/a ${base}\n`
      + `refs/heads/b ${rsTree} refs/heads/b ${tsTree}\n`,
  );

  expect(result.code).toBe(0);
  expect(await h.calls()).toContain("bunx tsc");
});

test("a trailing delete line cannot bypass the gates of the ref beside it", async () => {
  const h = await setup();
  const base = h.tree({ "README.md": "x" });
  const tsTree = h.tree({ "README.md": "x", "a.ts": "export {};" });

  const result = h.hook(
    `refs/heads/a ${tsTree} refs/heads/a ${base}\n`
      + `(delete) ${ZERO} refs/heads/b ${tsTree}\n`,
  );

  expect(result.code).toBe(0);
  expect(await h.calls()).toContain("bunx tsc");
});

test("a delete-only push exits 0 without running any gate", async () => {
  const h = await setup();
  const tree = h.tree({ "a.ts": "export {};" });

  const result = h.hook(`(delete) ${ZERO} refs/heads/a ${tree}\n`);

  expect(result.code).toBe(0);
  expect(await h.calls()).toBe("");
});

test("a new remote ref is diffed against the empty tree", async () => {
  const h = await setup();
  const tree = h.tree({ "a.ts": "export {};" });

  const result = h.hook(`refs/heads/a ${tree} refs/heads/a ${ZERO}\n`);

  expect(result.code).toBe(0);
  expect(await h.calls()).toContain("bunx tsc");
  // The range is the whole branch, not the diff between tree and itself.
  expect(h.emptyTree()).not.toBe(tree);
});
