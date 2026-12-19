// Repairs stale Cargo fingerprints left when build/<crate>/<hash>/out dirs are pruned:
// cargo then treats the crate as fresh and ENOENTs on missing build-script outputs/rlibs
// (2026-12-10 incident: quote, unicode-ident, syn). Dry-run by default; --apply deletes.
//
// Usage: bun scripts/repair-cargo-target.ts [--apply] [--target <path>] [--force-active]
// Resolution: --target > $CARGO_TARGET_DIR > /tmp/honkbox/cargo (never ./target silently).
// Rule (debug/ only, one direction — the inverse orphan check is deliberately not done):
// for each debug/.fingerprint/<crate>-<hash>/, if debug/build/<crate>/<hash> is missing,
// the fingerprint dir and matching debug/deps/<crate>-<hash>* artifacts are stale.

import { object } from "@optique/core/constructs";
import { optional } from "@optique/core/modifiers";
import { option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { existsSync, lstatSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import { runCli } from "./lib/cli";

export type RepairCounts = {
  target: string;
  scanned: number;
  kept: number;
  stale: number;
  depsDeleted: number;
  bytesFreed: number;
  applied: boolean;
};

function dirSize(path: string): number {
  let bytes = 0;

  for (const entry of readdirSync(path, { withFileTypes: true })) {
    const child = join(path, entry.name);

    if (entry.isDirectory()) bytes += dirSize(child);
    else bytes += lstatSync(child).size;
  }

  return bytes;
}

export function activeCargo(): boolean {
  if (process.platform !== "linux") return false;

  for (const pid of readdirSync("/proc")) {
    if (!/^\d+$/.test(pid) || Number(pid) === process.pid) continue;

    try {
      const args = readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0").filter(Boolean);
      const exe = args[0]?.split("/").pop() ?? "";

      if (exe === "cargo" || exe === "rustc") return true;
    } catch {
      // Process exited between readdir and read.
    }
  }

  return false;
}

export function repairTarget(target: string, apply: boolean): RepairCounts {
  const debug = join(target, "debug");
  const fingerprints = join(debug, ".fingerprint");
  const counts: RepairCounts = {
    target,
    scanned: 0,
    kept: 0,
    stale: 0,
    depsDeleted: 0,
    bytesFreed: 0,
    applied: apply,
  };

  if (!existsSync(fingerprints)) return counts;

  const deps = join(debug, "deps");
  const depNames = existsSync(deps) ? readdirSync(deps) : [];

  for (const entry of readdirSync(fingerprints, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    counts.scanned++;

    const match = /^(.*)-([0-9a-f]{16})(?:-.*)?$/.exec(entry.name);

    if (!match?.[1] || !match[2]) {
      counts.kept++;
      continue;
    }

    const [, crate, hash] = match;

    if (existsSync(join(debug, "build", crate, hash))) {
      counts.kept++;
      continue;
    }

    counts.stale++;
    const fpDir = join(fingerprints, entry.name);
    counts.bytesFreed += dirSize(fpDir);
    console.log(`${apply ? "REMOVED" : "WOULD REMOVE"} fingerprint ${entry.name}`);

    if (apply) rmSync(fpDir, { recursive: true, force: true });

    for (const dep of depNames) {
      if (!dep.startsWith(`${crate}-${hash}`)) continue;
      const depPath = join(deps, dep);
      counts.depsDeleted++;
      counts.bytesFreed += lstatSync(depPath).isDirectory()
        ? dirSize(depPath)
        : lstatSync(depPath).size;

      console.log(`  ${apply ? "REMOVED" : "WOULD REMOVE"} deps/${dep}`);

      if (apply) rmSync(depPath, { recursive: true, force: true });
    }
  }

  return counts;
}

function resolveTarget(explicit?: string): string {
  const fromEnv = !explicit && process.env.CARGO_TARGET_DIR
    ? process.env.CARGO_TARGET_DIR
    : undefined;

  const raw = explicit ?? fromEnv ?? "/tmp/honkbox/cargo";

  // Platform-absolute (isAbsolute), not a POSIX-only "/" check: the CI
  // matrix builds on Windows and macOS too.
  if (!isAbsolute(raw)) {
    throw new Error(
      `repair-cargo-target: ${explicit ? "--target" : "CARGO_TARGET_DIR"} must be absolute: ${raw}`,
    );
  }

  const target = resolve(raw);
  const repoRoot = resolve(import.meta.dir, "..");

  if (target === "/" || target === repoRoot) {
    throw new Error(`repair-cargo-target: refusing target dir ${target}`);
  }

  return target;
}

export async function main(): Promise<RepairCounts> {
  const { apply, forceActive, target: explicit } = runCli(
    object({
      apply: option("--apply"),
      forceActive: option("--force-active"),
      target: optional(option("--target", string({ metavar: "PATH" }))),
    }),
    { programName: "bun scripts/repair-cargo-target.ts" },
  );

  if (explicit !== undefined && !explicit) {
    throw new Error("repair-cargo-target: --target requires a path");
  }

  const target = resolveTarget(explicit);
  console.log(`target: ${target}`);

  if (!existsSync(target)) {
    throw new Error(
      `repair-cargo-target: target dir missing: ${target} (set --target or CARGO_TARGET_DIR)`,
    );
  }

  if (
    !existsSync(join(target, "CACHEDIR.TAG")) && !existsSync(join(target, "debug", ".fingerprint"))
  ) {
    throw new Error(
      `repair-cargo-target: ${target} is not a Cargo target dir (no CACHEDIR.TAG/debug/.fingerprint)`,
    );
  }

  if (!forceActive && activeCargo()) {
    throw new Error(
      "repair-cargo-target: cargo/rustc active — aborting (pass --force-active to override)",
    );
  }

  const counts = repairTarget(target, apply);
  console.log(
    `scanned=${counts.scanned} kept=${counts.kept} stale=${counts.stale} `
      + `depsDeleted=${counts.depsDeleted} bytesFreed=${counts.bytesFreed} applied=${counts.applied}`,
  );

  return counts;
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
