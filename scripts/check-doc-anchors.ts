#!/usr/bin/env bun
// Gate: `path:NN` / `path:NN-NN` line anchors in docs/**/*.md point at real lines.
//
// Numeric line anchors drift silently whenever the pinned source file changes;
// this gate fails on any anchor whose target lines no longer exist.
//
// Conservative check rule (kept deliberately narrow to avoid false positives):
// an anchor `` `path:NN` `` / `` `path:NN-NN` `` is checked only when
//   (a) the path has a `/` (repo-relative like `crates/server/src/main.rs`)
//       or resolves to a file directly under the repo root (e.g. `AGENTS.md`),
//       AND its first path segment exists at the repo root. Docs also use
//       file-basename shorthand (`routes/apps.rs:1-9`, relative to the source
//       file s own directory); those are ambiguous and skipped.
//   (b) the path is not inside `.tmp/`, `vendor/`, or `gen/` (scratch,
//       vendored, and generated trees churn for reasons docs never pin);
//   (c) the path is not a URL;
//   (d) the path is not empty (a bare `` `:66-109` `` is a same-document
//       continuation reference to the previous anchor file).
// Bare-basename anchors like `auth.rs:126-148` are ambiguous (resolved
// relative to the doc, not the repo) and are skipped. An anchor that passes
// the rule but names a missing file is stale, not skipped: per (a) it looks
// like a real repo path that should exist.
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
}

function listMarkdownDocs(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) listMarkdownDocs(full, out);
    else if (entry.endsWith(".md")) out.push(full);
  }

  return out;
}

function anchorIsChecked(path: string, root: string): boolean {
  if (URL_PREFIXES.some((p) => path.startsWith(p))) return false;
  if (SKIP_PREFIXES.some((p) => path.startsWith(p))) return false;
  return existsSync(join(root, path.split("/")[0]!));
}

export function scanDocsAnchors(docsDir: string, root: string): AnchorScan {
  const scan: AnchorScan = { checked: 0, ok: 0, stale: [] };
  for (const doc of listMarkdownDocs(docsDir)) {
    const lines = readFileSync(doc, "utf8").split("\n");
    for (let i = 0; i < lines.length; i++) {
      for (const m of lines[i]!.matchAll(ANCHOR_RE)) {
        const [, rawPath, startRaw, endRaw] = m;
        const path = rawPath!;
        const start = Number(startRaw);
        const end = endRaw === undefined ? start : Number(endRaw);
        if (!anchorIsChecked(path, root)) continue;
        scan.checked++;
        const rel = `${doc.slice(root.length + 1)}:${i + 1}`;
        const anchor = endRaw === undefined
          ? `${path}:${startRaw}`
          : `${path}:${startRaw}-${endRaw}`;

        const target = join(root, path);
        if (!existsSync(target)) {
          scan.stale.push({ doc: rel, line: i + 1, anchor, reason: "file missing" });
          continue;
        }

        const targetText = readFileSync(target, "utf8");
        const targetLines = targetText.replace(/\n$/, "").split("\n");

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
  console.log(`doc_anchors=${scan.checked} ok=${scan.ok} stale=${scan.stale.length}`);

  if (scan.stale.length > 0) {
    for (const s of scan.stale) console.error(`STALE ${s.doc} -> ${s.anchor} (${s.reason})`);
    console.error(`${scan.stale.length} stale doc line anchor(s)`);
    process.exit(1);
  }

  console.log("all checked doc line anchors point at existing lines");
}
