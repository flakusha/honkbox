// Prunes stale Cargo target directories: dry-run by default, --apply removes.
//
// Usage: bun scripts/cleanup-cargo-targets.ts [--apply] [--hours N] [DIR ...]
// With no DIRs, checks ./target and ./.tmp/target of the current worktree
// plus /tmp/honkbox/cargo.
// Only dirs with CACHEDIR.TAG, idle for N hours and absent from any live
// cargo/rustc command line are candidates.

import { object } from "@optique/core/constructs";
import { multiple, withDefault } from "@optique/core/modifiers";
import { argument, option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { existsSync, lstatSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { resolve } from "node:path";
import { nonNegativeNumber, runCli } from "./lib/cli";

const HOUR = 3_600_000;

function scan(dir: string): { bytes: number; newest: number; } {
  let bytes = 0;
  let newest = 0;
  const walk = (path: string): void => {
    for (const entry of readdirSync(path, { withFileTypes: true })) {
      const child = resolve(path, entry.name);
      if (entry.isDirectory()) {
        walk(child);
      } else if (entry.isFile()) {
        const st = lstatSync(child);
        bytes += st.size;
        newest = Math.max(newest, st.mtimeMs);
      }
    }
  };

  walk(dir);
  return { bytes, newest };
}

function inUse(dir: string): boolean {
  if (process.platform !== "linux") return false;
  for (const pid of readdirSync("/proc")) {
    if (!/^\d+$/.test(pid)) continue;
    try {
      const args = readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0").filter(Boolean);
      const exe = args[0]?.split("/").pop() ?? "";
      if ((exe === "cargo" || exe === "rustc") && args.join(" ").includes(dir)) return true;
    } catch {
      // Process exited between readdir and read.
    }
  }

  return false;
}

export async function main(): Promise<void> {
  const { apply, hours, dirs } = runCli(
    object({
      apply: option("--apply"),
      hours: withDefault(option("--hours", nonNegativeNumber("N")), 24),
      dirs: multiple(argument(string({ metavar: "DIR" }))),
    }),
    { programName: "bun scripts/cleanup-cargo-targets.ts" },
  );

  for (const raw of dirs.length ? dirs : ["target", ".tmp/target", "/tmp/honkbox/cargo"]) {
    const dir = resolve(raw);
    if (!existsSync(resolve(dir, "CACHEDIR.TAG"))) {
      console.log(`SKIP ${dir} (not a Cargo target dir)`);
      continue;
    }

    const { bytes, newest } = scan(dir);
    const idleHours = (Date.now() - newest) / HOUR;
    if (idleHours < hours) {
      console.log(`KEEP ${dir} (modified ${idleHours.toFixed(1)}h ago)`);
    } else if (inUse(dir)) {
      console.log(`KEEP ${dir} (cargo/rustc process active)`);
    } else {
      const size = `${(bytes / 2 ** 30).toFixed(2)} GiB, idle ${idleHours.toFixed(0)}h`;
      console.log(`${apply ? "REMOVED" : "WOULD REMOVE"} ${dir} (${size})`);
      if (apply) rmSync(dir, { recursive: true, force: true });
    }
  }
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
