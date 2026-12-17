#!/usr/bin/env bun
// Gate: every FileConfig top-level section appears in honkbox.example.toml.
//
// `crates/server/src/config/file.rs` declares `FileConfig` with these top-level
// tables; the example TOML is the operator-facing reference, so a section that
// exists in code but is missing from the example is silent drift (operators
// never discover the knobs). This gate fails on any missing section header.
//
// Usage: bun scripts/check-config-example-parity.ts [repo-root]
// Exit 0 = all sections present, 1 = at least one missing, 2 = bad usage.

import { object } from "@optique/core/constructs";
import { optional } from "@optique/core/modifiers";
import { argument } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { runCli } from "./lib/cli";

// Top-level sections of `FileConfig` (crates/server/src/config/file.rs).
// Keep this list in sync with the struct fields; the guard below is what
// catches drift in the example, not drift in this list.
const SECTIONS = [
  "core",
  "server",
  "ledger",
  "auth",
  "safety",
  "python",
  "models",
  "discovery",
  "jobs",
  "swap",
  "artifacts",
  "mesh",
  "apps",
  "tools",
  "licenses",
  "llm",
  "vision",
  "downloads",
] as const;

const { root: rootArg } = runCli(
  object({ root: optional(argument(string({ metavar: "ROOT" }))) }),
  { programName: "bun scripts/check-config-example-parity.ts" },
);

const root = resolve(rootArg ?? join(import.meta.dir, ".."));
const examplePath = join(root, "honkbox.example.toml");

if (!existsSync(examplePath)) {
  console.error(`missing ${examplePath}`);
  process.exit(1);
}

const text = readFileSync(examplePath, "utf8");
const present = new Set<string>();
for (const line of text.split("\n")) {
  const m = /^\[([A-Za-z0-9_-]+)\]\s*$/.exec(line.trim());
  if (m) present.add(m[1]!);
}

const missing = SECTIONS.filter((section) => !present.has(section));
console.log(
  `config_example_sections=${SECTIONS.length} present=${SECTIONS.length - missing.length}`,
);

if (missing.length > 0) {
  for (const section of missing) console.error(`MISSING SECTION: [${section}]`);
  console.error(`${missing.length} FileConfig section(s) missing from honkbox.example.toml`);
  process.exit(1);
}

console.log("all FileConfig top-level sections present in honkbox.example.toml");
