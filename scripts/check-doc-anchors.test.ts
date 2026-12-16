// Tests for scripts/check-doc-anchors.ts. The scan is a pure directory walk
// over explicit paths, so each test builds a small fixture docs/ tree in a
// gitignored in-repo scratch dir (.tmp/, never committed) and asserts on the
// returned AnchorScan. Deterministic and isolated; never touches repo files.
import { describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// Query-string import keeps the module-loading boundary explicit (matching
// check-padding.test.ts) while tsc cannot statically resolve the .ts path.
let runCounter = 0;
type Scan = typeof import("./check-doc-anchors.ts");
async function loadScan(): Promise<Scan["scanDocsAnchors"]> {
  const mod = await import(`./check-doc-anchors.ts?scan=${runCounter++}`);
  return mod.scanDocsAnchors;
}

let worktree = "";

function makeFixture(docs: Record<string, string>, targets: Record<string, string>): string {
  worktree = mkdtempSync(join(import.meta.dir, "..", ".tmp", "doc-anchors-test-"));
  const docsDir = join(worktree, "docs");
  mkdirSync(docsDir, { recursive: true });
  for (const [name, text] of Object.entries(docs)) writeFileSync(join(docsDir, name), text);
  for (const [name, text] of Object.entries(targets)) {
    const full = join(worktree, name);
    mkdirSync(join(full, ".."), { recursive: true });
    writeFileSync(full, text);
  }
  return docsDir;
}

const THREE_LINES = "alpha\nbeta\ngamma\n";

describe("check-doc-anchors", () => {
  test("ok: existing file, single line and non-empty range count as ok", async () => {
    const docsDir = makeFixture(
      { "a.md": "see `crates/x/lib.rs:2` and `crates/x/lib.rs:2-3`.\n" },
      { "crates/x/lib.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan).toEqual({ checked: 2, ok: 2, stale: [], skippedAmbiguous: 0 });
  });

  test("stale: range overrun past the end of the target file", async () => {
    const docsDir = makeFixture(
      { "a.md": "see `crates/x/lib.rs:2-99`.\n" },
      { "crates/x/lib.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan.checked).toBe(1);
    expect(scan.ok).toBe(0);
    expect(scan.stale.length).toBe(1);
    expect(scan.stale[0]?.anchor).toBe("crates/x/lib.rs:2-99");
    expect(scan.stale[0]?.reason).toContain("99 > 3 lines");
  });

  test("stale: inverted range is empty, and a missing checked path is stale", async () => {
    const docsDir = makeFixture(
      { "a.md": "bad `crates/x/lib.rs:3-2` and gone `crates/y/main.rs:1-2`.\n" },
      { "crates/x/lib.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan.checked).toBe(2);
    expect(scan.ok).toBe(0);
    expect(scan.stale.map((s) => s.reason).sort()).toEqual(["empty range", "file missing"]);
  });

  test("shorthand: unique basename under crates/ resolves and is checked", async () => {
    const docsDir = makeFixture(
      { "a.md": "see `util.rs:2` and `util.rs:2-3`.\n" },
      { "crates/x/routes/util.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan).toEqual({ checked: 2, ok: 2, stale: [], skippedAmbiguous: 0 });
  });

  test("shorthand: duplicate basename in two dirs is skipped as ambiguous", async () => {
    const docsDir = makeFixture(
      { "a.md": "see `util.rs:2`.\n" },
      { "crates/a/util.rs": THREE_LINES, "scripts/b/util.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan.checked).toBe(0);
    expect(scan.ok).toBe(0);
    expect(scan.stale).toEqual([]);
    expect(scan.skippedAmbiguous).toBe(1);
  });

  test("shorthand: zero-hit basename is skipped as ambiguous", async () => {
    const docsDir = makeFixture(
      { "a.md": "see `nowhere.rs:2`.\n" },
      { "crates/other/thing.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan.checked).toBe(0);
    expect(scan.skippedAmbiguous).toBe(1);
    expect(scan.stale).toEqual([]);
  });

  test("shorthand: resolved basename with line overrun is stale", async () => {
    const docsDir = makeFixture(
      { "a.md": "see `util.rs:2-99`.\n" },
      { "scripts/util.rs": THREE_LINES },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan.checked).toBe(1);
    expect(scan.ok).toBe(0);
    expect(scan.skippedAmbiguous).toBe(0);
    expect(scan.stale.length).toBe(1);
    expect(scan.stale[0]?.anchor).toBe("util.rs:2-99");
    expect(scan.stale[0]?.reason).toContain("99 > 3 lines");
  });

  test("skip rules: scratch/vendor/generated/URL/bare-basename/continuation anchors are skipped", async () => {
    const docsDir = makeFixture(
      {
        "a.md": [
          "skip `.tmp/research/x.md:5` `vendor/v.rs:1-2` `gen/types.ts:3`.",
          "skip `https://example.com/a.md:1` `gone.rs:1` `:2-3`.",
          "check `AGENTS.md:1` once.",
        ].join("\n"),
      },
      { "AGENTS.md": "root file\n" },
    );
    const scan = (await loadScan())(docsDir, worktree);
    expect(scan.checked).toBe(1);
    expect(scan.ok).toBe(1);
    expect(scan.stale).toEqual([]);
    expect(scan.skippedAmbiguous).toBe(1);
  });

  test("fixture scratch dirs are removed afterwards", () => {
    expect(worktree).not.toBe("");
    rmSync(worktree, { recursive: true, force: true });
  });
});
