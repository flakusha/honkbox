#!/usr/bin/env bun
// Gate: `path:NN` / `path:NN-NN` line anchors in docs/**/*.md point at real lines.
//
// Numeric line anchors drift silently whenever the pinned source file changes;
// this gate fails on any anchor whose target lines no longer exist.
//
// Conservative check rule (kept deliberately narrow to avoid false positives):
// an anchor `` `path:NN` `` / `` `path:NN-NN` `` is checked only when
//   (a) the path has a `/` (repo-relative like `crates/server/src/main.rs`)
//       and its first path segment exists at the repo root, OR the path is a
//       file directly under the repo root (e.g. `AGENTS.md`);
//   (a2) the path is a bare basename shorthand (`routes/apps.rs:1-9`,
//       `auth.rs:126-148`). It resolves via a basename->paths index over
//       `crates/**` + `scripts/**` (fs walk; `target/`, `gen/`, `vendor/`
//       skipped): exactly one hit -> checked like a repo-relative anchor;
//       zero or several hits -> skipped, never guessed, counted in
//       `skipped_ambiguous` in the summary line.
//   (b) the path is not inside `.tmp/`, `vendor/`, or `gen/` (scratch,
//       vendored, and generated trees churn for reasons docs never pin);
//   (c) the path is not a URL;
//   (d) the path is not empty (a bare `` `:66-109` `` is a same-document
//       continuation reference to the previous anchor file).
// An anchor that is checked but names a missing file is stale, not skipped:
// it looks like a real repo path that should exist.
//
// Usage: bun scripts/check-doc-anchors.ts [repo-root]
// Exit 0 = all checked anchors ok, 1 = at least one stale, 2 = bad usage.

import { object } from "@optique/core/constructs";
import { optional } from "@optique/core/modifiers";
import { argument } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { runCli } from "./lib/cli";

const ANCHOR_RE = /`([^`\s]+):(\d+)(?:-(\d+))?`/g;
const SKIP_PREFIXES = [".tmp/", "vendor/", "gen/"];
const URL_PREFIXES = ["http://", "https://"];
const INDEX_DIRS = ["crates", "scripts"];
const INDEX_SKIP_DIRS: Record<string, true> = {
  target: true,
  gen: true,
  vendor: true,
  node_modules: true,
  ".tmp": true,
};

export interface StaleAnchor {
  doc: string;
  line: number;
  anchor: string;
  reason: string;
}

export interface AnchorScan {
  checked: number;
  ok: number;
  stale: StaleAnchor[];
  skippedAmbiguous: number;
}

function listMarkdownDocs(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) listMarkdownDocs(full, out);
    else if (entry.endsWith(".md")) out.push(full);
  }

  return out;
}

function buildBasenameIndex(root: string): Map<string, string[]> {
  const index = new Map<string, string[]>();
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir)) {
      if (INDEX_SKIP_DIRS[entry]) continue;
      const full = join(dir, entry);
      if (statSync(full).isDirectory()) {
        walk(full);
        continue;
      }

      const hits = index.get(entry);
      if (hits) hits.push(full);
      else index.set(entry, [full]);
    }
  };

  for (const dir of INDEX_DIRS) {
    const full = join(root, dir);
    if (existsSync(full)) walk(full);
  }

  return index;
}

type Resolution =
  | { checked: true; target: string | null; }
  | { checked: false; ambiguous: boolean; };

function resolveAnchor(
  path: string,
  root: string,
  index: Map<string, string[]>,
): Resolution {
  if (URL_PREFIXES.some((p) => path.startsWith(p))) return { checked: false, ambiguous: false };
  if (SKIP_PREFIXES.some((p) => path.startsWith(p))) return { checked: false, ambiguous: false };
  if (!path.includes("/")) {
    const rootFile = join(root, path);
    if (existsSync(rootFile)) return { checked: true, target: rootFile };
    const hits = index.get(path);
    if (hits === undefined || hits.length !== 1) return { checked: false, ambiguous: true };
    return { checked: true, target: hits[0]! };
  }

  if (!existsSync(join(root, path.split("/")[0]!))) return { checked: false, ambiguous: false };
  return { checked: true, target: join(root, path) };
}

export function scanDocsAnchors(docsDir: string, root: string): AnchorScan {
  const index = buildBasenameIndex(root);
  const scan: AnchorScan = { checked: 0, ok: 0, stale: [], skippedAmbiguous: 0 };
  for (const doc of listMarkdownDocs(docsDir)) {
    const lines = readFileSync(doc, "utf8").split("\n");
    for (let i = 0; i < lines.length; i++) {
      for (const m of lines[i]!.matchAll(ANCHOR_RE)) {
        const [, rawPath, startRaw, endRaw] = m;
        const path = rawPath!;
        const start = Number(startRaw);
        const end = endRaw === undefined ? start : Number(endRaw);
        const res = resolveAnchor(path, root, index);
        if (!res.checked) {
          if (res.ambiguous) scan.skippedAmbiguous++;
          continue;
        }

        scan.checked++;
        const rel = `${doc.slice(root.length + 1)}:${i + 1}`;
        const anchor = endRaw === undefined
          ? `${path}:${startRaw}`
          : `${path}:${startRaw}-${endRaw}`;

        if (res.target === null || !existsSync(res.target)) {
          scan.stale.push({ doc: rel, line: i + 1, anchor, reason: "file missing" });
          continue;
        }

        const targetLines = readFileSync(res.target, "utf8").replace(/\n$/, "").split("\n");

        if (end < start) {
          scan.stale.push({ doc: rel, line: i + 1, anchor, reason: "empty range" });
        } else if (end > targetLines.length) {
          scan.stale.push({
            doc: rel,
            line: i + 1,
            anchor,
            reason: `end line ${end} > ${targetLines.length} lines`,
          });
        } else {
          scan.ok++;
        }
      }
    }
  }

  return scan;
}

if (import.meta.main) {
  const { root: rootArg } = runCli(
    object({ root: optional(argument(string({ metavar: "ROOT" }))) }),
    { programName: "bun scripts/check-doc-anchors.ts" },
  );

  const root = resolve(rootArg ?? join(import.meta.dir, ".."));
  const docsDir = join(root, "docs");
  if (!existsSync(docsDir)) {
    console.error(`missing ${docsDir}`);
    process.exit(2);
  }

  const scan = scanDocsAnchors(docsDir, root);
  console.log(
    `doc_anchors=${scan.checked} ok=${scan.ok} stale=${scan.stale.length}`
      + ` skipped_ambiguous=${scan.skippedAmbiguous}`,
  );

  if (scan.stale.length > 0) {
    for (const s of scan.stale) console.error(`STALE ${s.doc} -> ${s.anchor} (${s.reason})`);
    console.error(`${scan.stale.length} stale doc line anchor(s)`);
    process.exit(1);
  }

  console.log("all checked doc line anchors point at existing lines");
}
