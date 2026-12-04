import { expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { canonicalizeStatus, readPlanSnapshot } from "./plan-index-parse";
import { buildPlanArtifacts, writeArtifactsAtomically } from "./plan-index-render";

// Exercises `scripts/plan-index.ts`, its parser and its renderer against
// disposable fixture trees under `.tmp/` (no shared cache, index, or worktree).

const SCRIPT = join(import.meta.dir, "plan-index.ts");
const SCRATCH = join(import.meta.dir, "..", ".tmp");

function withFixture(run: (root: string) => void): void {
  mkdirSync(SCRATCH, { recursive: true });
  const root = mkdtempSync(join(SCRATCH, "honkbox-plan-index-"));
  try {
    mkdirSync(join(root, ".plan", "epics"), { recursive: true });
    mkdirSync(join(root, ".plan", "tickets"), { recursive: true });
    writeFileSync(
      join(root, ".plan", "epics", "epic-salvo-migration.md"),
      [
        "# EPIC: Salvo migration",
        "",
        "Status: proposed",
        "Priority: P1",
        "Owner: unassigned",
        "",
        "Links: `crates/server/src/salvo_app.rs`",
      ].join("\n"),
    );
    writeFileSync(
      join(root, ".plan", "epics", "epic-llm-expansion.md"),
      [
        "# EPIC: LLM expansion",
        "",
        "Status: in progress (wave 2)",
        "Priority: P1",
        "Owner: llm-lane",
      ].join("\n"),
    );
    writeFileSync(
      join(root, ".plan", "tickets", "TASK-swap-cache.md"),
      [
        "# TASK: Swap cache",
        "",
        "Status: done (2026-11-25)",
        "Priority: P0",
        "Epic: epic-llm-expansion",
        "Owner: perf-lane",
        "Links: `crates/server/src/swap.rs:10-40`, `packages/web-ui/src/App.tsx`",
      ].join("\n"),
    );
    writeFileSync(
      join(root, ".plan", "tickets", "FEAT-salvo-router.md"),
      [
        "# FEAT: Salvo router",
        "",
        "Status: proposed",
        "Priority: P1",
        "Epic: epic-salvo-migration",
        "Owner: unassigned",
        "Links: `crates/server/src/salvo_app.rs`, `scripts/check-file-size.ts`",
      ].join("\n"),
    );
    run(root);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

function runCli(args: string[]): { code: number; stdout: string; stderr: string; } {
  const result = spawnSync("bun", [SCRIPT, ...args], { encoding: "utf8" });
  return {
    code: result.status ?? -1,
    stdout: result.stdout ?? "",
    stderr: result.stderr ?? "",
  };
}

test("regenerates all seven artifacts with exact counts, suffixes, and crates/ paths", () => {
  withFixture((root) => {
    const gen = runCli(["--root", root]);
    expect(gen.code).toBe(0);

    const epicsIndex = readFileSync(join(root, ".plan", "epics-index.md"), "utf8");
    expect(epicsIndex).toContain("Total epics: 2 | Total tickets: 2");
    expect(epicsIndex.split("epic-salvo-migration.md").length - 1).toBe(1);
    expect(epicsIndex).toContain("| `epic-salvo-migration.md` | proposed | proposed |");

    const matrix = readFileSync(join(root, ".plan", "feature-matrix.md"), "utf8");
    expect(matrix).toContain("| Epics | 2 | 1 | 1 | 0 | 0 | 0 | 0 |");
    expect(matrix).toContain("| Tickets | 2 | 1 | 0 | 1 | 0 | 0 | 0 |");
    expect(matrix).toContain(
      "| `TASK-swap-cache.md` | TASK | `epic-llm-expansion` | P0 | done | done (2026-11-25) |",
    );

    const codeMap = JSON.parse(readFileSync(join(root, ".plan", "code-map.json"), "utf8"));
    expect(codeMap.paths["crates/server/src/swap.rs"]).toEqual({
      tickets: ["TASK-swap-cache"],
      epics: [],
    });
    expect(Object.keys(codeMap.paths).some((k) => k.startsWith("src/"))).toBe(false);
  });
});

test("repeated generation is byte-identical and --check fails on stale or missing output", () => {
  withFixture((root) => {
    expect(runCli(["--root", root]).code).toBe(0);
    const first = readFileSync(join(root, ".plan", "interconnect.json"), "utf8");
    const firstStamp = readFileSync(join(root, ".plan", "tickets", "index.json.stamp"), "utf8");

    expect(runCli(["--root", root]).code).toBe(0);
    expect(readFileSync(join(root, ".plan", "interconnect.json"), "utf8")).toBe(first);
    expect(readFileSync(join(root, ".plan", "tickets", "index.json.stamp"), "utf8")).toBe(
      firstStamp,
    );

    expect(runCli(["--check", "--root", root]).code).toBe(0);

    writeFileSync(join(root, ".plan", "epics-index.md"), "hand-edited\n");
    const stale = runCli(["--check", "--root", root]);
    expect(stale.code).toBe(1);
    expect(stale.stderr).toContain(".plan/epics-index.md (stale)");
  });
});

test("--find returns owning tickets for crates/ paths and exits 1 for unknown paths", () => {
  withFixture((root) => {
    const found = runCli(["--find", "crates/server/src/swap.rs", "--root", root]);
    expect(found.code).toBe(0);
    const parsed = JSON.parse(found.stdout);
    expect(parsed.tickets).toEqual(["TASK-swap-cache"]);

    const missing = runCli(["--find", "crates/server/src/nonexistent.rs", "--root", root]);
    expect(missing.code).toBe(1);
  });
});

test("interrupted atomic write leaves previous complete artifact set intact", () => {
  withFixture((root) => {
    const snapshot = readPlanSnapshot(root);
    const initial = buildPlanArtifacts(snapshot);
    writeArtifactsAtomically(root, initial);
    const prevEpics = readFileSync(join(root, ".plan", "epics-index.md"), "utf8");

    const updated = initial.map((a) => ({ ...a, content: `${a.content}\n<!-- v2 -->\n` }));
    expect(() => writeArtifactsAtomically(root, updated, ".plan/code-map.json")).toThrow(
      "simulated staging interruption",
    );

    // Previous complete artifact set must remain untouched on disk.
    expect(readFileSync(join(root, ".plan", "epics-index.md"), "utf8")).toBe(prevEpics);
    expect(runCli(["--check", "--root", root]).code).toBe(0);
  });
});

test("canonicalizes underscore and implemented status spellings", () => {
  expect(canonicalizeStatus("in_progress")).toBe("in-progress");
  expect(canonicalizeStatus("implemented (verification bounded; see Verification)")).toBe("done");
});
