#!/usr/bin/env bun
// Honkbox-owned `.plan/` index generator, freshness gate, and code-map query
// (`TASK-plan-index-generator`).
//
// Reads `.plan/epics/epic-*.md` and `.plan/tickets/(TASK|FEAT|BUG)-*.md` in a
// single snapshot using honkbox's plain `Status:`/`Priority:`/`Epic:` headers
// and real repo paths (`crates/`, `packages/`, `scripts/`, `vendor_patches/`,
// `docs/`, `.githooks/`), then atomically writes or checks all seven generated
// `.plan/` artifacts (gitignored, never hand-edited).
//
// Usage:
//   bun scripts/plan-index.ts [--root <dir>]              # regenerate atomically
//   bun scripts/plan-index.ts --check [--root <dir>]      # verify fresh & byte-identical
//   bun scripts/plan-index.ts --validate [--root <dir>]   # validate headers & epic links
//   bun scripts/plan-index.ts --find <path> [--root <dir>]# query owning tickets/epics

import { resolve } from "node:path";
import { readPlanSnapshot, validateSnapshot } from "./plan-index-parse";
import {
  buildPlanArtifacts,
  checkArtifacts,
  findCodeOwners,
  writeArtifactsAtomically,
} from "./plan-index-render";

interface CliArgs {
  mode: "write" | "check" | "validate" | "find";
  root: string;
  findPath: string | null;
}

function parseArgs(argv: string[]): CliArgs {
  let mode: CliArgs["mode"] = "write";
  let root = resolve(import.meta.dir, "..");
  let findPath: string | null = null;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--check") {
      mode = "check";
    } else if (arg === "--validate") {
      mode = "validate";
    } else if (arg === "--find") {
      mode = "find";
      findPath = argv[i + 1] ?? null;
      i++;
    } else if (arg === "--root") {
      const next = argv[i + 1];
      if (!next) throw new Error("--root requires a directory path");
      root = resolve(next);
      i++;
    } else if (arg === "-h" || arg === "--help") {
      console.log(
        "Usage: bun scripts/plan-index.ts [--check | --validate | --find <path>] [--root <dir>]",
      );

      process.exit(0);
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }

  if (mode === "find" && !findPath) {
    throw new Error("--find requires a repository path (e.g. crates/server/src/swap.rs)");
  }

  return { mode, root, findPath };
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  const snapshot = readPlanSnapshot(args.root);

  if (args.mode === "find") {
    const result = findCodeOwners(snapshot, args.findPath ?? "");
    const owners = [...result.epics, ...result.tickets];
    if (owners.length === 0) {
      console.error(`${result.path}: not referenced by any .plan ticket or epic`);
      process.exit(1);
    }

    console.log(JSON.stringify(result, null, 2));
    return;
  }

  if (args.mode === "validate") {
    const issues = validateSnapshot(snapshot);
    if (issues.length > 0) {
      for (const issue of issues) {
        console.error(`${issue.file}: ${issue.message}`);
      }

      process.exit(1);
    }

    console.log(
      `ok: validated ${snapshot.epics.length} epics and ${snapshot.tickets.length} tickets`,
    );

    return;
  }

  const artifacts = buildPlanArtifacts(snapshot);
  if (args.mode === "check") {
    const stale = checkArtifacts(args.root, artifacts);
    if (stale.length > 0) {
      for (const item of stale) {
        console.error(`stale plan artifact: ${item}`);
      }

      console.error("Run `bun run plan:index` to regenerate.");
      process.exit(1);
    }

    console.log(
      `ok: ${artifacts.length} plan artifacts fresh (${snapshot.epics.length} epics, ${snapshot.tickets.length} tickets)`,
    );

    return;
  }

  writeArtifactsAtomically(args.root, artifacts);
  console.log(
    `generated ${artifacts.length} plan artifacts (${snapshot.epics.length} epics, ${snapshot.tickets.length} tickets, sha256=${
      snapshot.inputDigest.slice(0, 12)
    })`,
  );
}

main();
