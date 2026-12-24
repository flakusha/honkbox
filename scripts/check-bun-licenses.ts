#!/usr/bin/env bun
// Gate: every installed Bun package license expression must be satisfiable
// from the same allowlist as deny.toml/about.toml (2026-12-10 Option A).
// Fail closed on missing or unparseable license fields.
// Exit 0 = all packages allowed, 1 = offenders found.
// Usage: bun scripts/check-bun-licenses.ts [node_modules_dir]

import { object } from "@optique/core/constructs";
import { optional } from "@optique/core/modifiers";
import { argument } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { runCli } from "./lib/cli";

export const ALLOW: Record<string, true> = {
  "AGPL-3.0-or-later": true,
  MIT: true,
  "MIT-0": true,
  "0BSD": true,
  "Apache-2.0": true,
  "Apache-2.0 WITH LLVM-exception": true,
  Unlicense: true,
  Zlib: true,
  "BSD-2-Clause": true,
  "BSD-3-Clause": true,
  ISC: true,
  "CC0-1.0": true,
  "Unicode-3.0": true,
  NCSA: true,
  "MPL-2.0": true,
  "CDLA-Permissive-2.0": true,
  "BSL-1.0": true,
  "Python-2.0": true,
  "BlueOak-1.0.0": true,
  "GPL-3.0-only": true,
  "GPL-3.0-or-later": true,
  "GPL-2.0-or-later": true,
  "LGPL-2.1-or-later": true,
  "LGPL-3.0-only": true,
  "LGPL-3.0-or-later": true,
};

// Dated per-package exceptions (name@version -> reason); empty mirrors
// deny.toml exceptions = []. An exception needs a dated comment + ticket.
const EXCEPTIONS: Record<string, string> = {};

type Token = { kind: "id" | "and" | "or" | "lparen" | "rparen"; value: string; };

function tokenize(expr: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  while (i < expr.length) {
    const ch = expr[i] ?? "";
    if (/\s/.test(ch)) {
      i += 1;
    } else if (ch === "(" || ch === ")") {
      tokens.push({ kind: ch === "(" ? "lparen" : "rparen", value: ch });
      i += 1;
    } else {
      let j = i;
      while (j < expr.length && !/[\s()]/.test(expr[j] ?? "")) j += 1;
      const word = expr.slice(i, j);
      const upper = word.toUpperCase();
      if (upper === "AND" || upper === "OR") {
        tokens.push({ kind: upper === "AND" ? "and" : "or", value: upper });
      } else if (upper === "WITH") {
        let k = j;
        while (k < expr.length && /\s/.test(expr[k] ?? "")) k += 1;
        let m = k;
        while (m < expr.length && !/[\s()]/.test(expr[m] ?? "")) m += 1;
        const prev = tokens[tokens.length - 1];
        if (!prev || prev.kind !== "id" || m === k) throw new Error(`bad WITH in: ${expr}`);
        prev.value = `${prev.value} WITH ${expr.slice(k, m)}`;
        j = m;
      } else {
        tokens.push({ kind: "id", value: word });
      }

      i = j;
    }
  }

  return tokens;
}

// Recursive-descent SPDX evaluation: OR binds loosest, AND next, atoms are
// parenthesized groups or license ids. Throws on malformed expressions.
export function isAllowed(expr: string): boolean {
  const tokens = tokenize(expr);
  let pos = 0;
  const peek = () => tokens[pos];
  const parseAtom = (): boolean => {
    const token = peek();
    if (!token) throw new Error(`unexpected end of expression: ${expr}`);
    if (token.kind === "lparen") {
      pos += 1;
      const value = parseOr();
      if (peek()?.kind !== "rparen") throw new Error(`missing ) in: ${expr}`);
      pos += 1;
      return value;
    }

    if (token.kind !== "id") throw new Error(`unexpected ${token.value} in: ${expr}`);
    pos += 1;
    return Object.hasOwn(ALLOW, token.value);
  };

  const parseAnd = (): boolean => {
    let value = parseAtom();
    while (peek()?.kind === "and") {
      pos += 1;
      value = parseAtom() && value;
    }

    return value;
  };

  const parseOr = (): boolean => {
    let value = parseAnd();
    while (peek()?.kind === "or") {
      pos += 1;
      value = parseAnd() || value;
    }

    return value;
  };

  const result = parseOr();
  if (pos !== tokens.length) throw new Error(`trailing tokens in: ${expr}`);
  return result;
}

function licenseOf(pkg: Record<string, unknown>): string | undefined {
  const license = pkg["license"];
  if (typeof license === "string" && license.trim() !== "") return license.trim();
  if (license && typeof license === "object") {
    const type = (license as Record<string, unknown>)["type"];
    if (typeof type === "string" && type.trim() !== "") return type.trim();
  }

  const licenses = pkg["licenses"];
  if (Array.isArray(licenses) && licenses.length > 0) {
    const types = licenses.map((entry) =>
      entry && typeof entry === "object"
        ? String((entry as Record<string, unknown>)["type"] ?? "")
        : String(entry ?? "")
    );

    if (types.every((t) => t !== "")) return types.map((t) => `(${t})`).join(" OR ");
  }

  return undefined;
}

function packageJsons(dir: string, out: string[]): void {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) packageJsons(path, out);
    else if (entry.isFile() && entry.name === "package.json") out.push(path);
  }
}

export function main(root = "node_modules"): number {
  if (!existsSync(root)) {
    console.error(`${root}: not found (run bun install first)`);
    return 1;
  }

  const files: string[] = [];
  packageJsons(root, files);
  const seen = new Set<string>();
  const failures: string[] = [];
  let checked = 0;
  for (const file of files) {
    let pkg: Record<string, unknown>;
    try {
      pkg = JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown>;
    } catch {
      failures.push(`${file}: unparseable package.json`);
      continue;
    }
    // Subpath stubs (e.g. nanoid/async/package.json) carry no name/license
    // and are not packages; only named package.json files are gated.
    if (typeof pkg["name"] !== "string") continue;
    const name = pkg["name"];
    const version = typeof pkg["version"] === "string" ? pkg["version"] : "?";
    const key = `${name}@${version}`;
    if (seen.has(key)) continue;
    seen.add(key);
    if (Object.hasOwn(EXCEPTIONS, key)) continue;
    checked += 1;
    const license = licenseOf(pkg);
    if (license === undefined) {
      failures.push(`${key}: missing license field (${file})`);
      continue;
    }

    let allowed = false;
    try {
      allowed = isAllowed(license);
    } catch (error) {
      failures.push(`${key}: unparseable license "${license}" (${String(error)})`);
      continue;
    }

    if (!allowed) failures.push(`${key}: license "${license}" not in allowlist`);
  }

  if (checked === 0 || failures.length > 0) {
    if (checked === 0 && failures.length === 0) console.error(`${root}: no packages found`);
    for (const failure of failures) console.error(failure);
    return 1;
  }

  console.log(`${checked} bun packages satisfy the license allowlist`);
  return 0;
}

if (import.meta.main) {
  const { root } = runCli(
    object({ root: optional(argument(string({ metavar: "ROOT" }))) }),
    { programName: "bun scripts/check-bun-licenses.ts" },
  );

  process.exit(main(root));
}
