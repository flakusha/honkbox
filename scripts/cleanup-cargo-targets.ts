// Prunes stale Cargo target directories: dry-run by default, --apply removes.
//
// Usage: bun scripts/cleanup-cargo-targets.ts [--apply] [--hours N] [DIR ...]
// With no DIRs, checks ./target and ./.tmp/target of the current worktree
// plus /tmp/honkbox/cargo.
// Only dirs with CACHEDIR.TAG, idle for N hours and absent from any live
// build-tool command line or process working directory are candidates.

import { object } from "@optique/core/constructs";
import { multiple, withDefault } from "@optique/core/modifiers";
import { argument, option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { existsSync, lstatSync, readdirSync, readFileSync, readlinkSync, rmSync } from "node:fs";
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

// Executable basenames whose live command line marks a target dir as in use:
// cargo/rustc plus the rest of the build chain (cache wrapper, build system,
// compilers, linker, shader compiler).
export const IN_USE_EXES: Record<string, true> = {
  cargo: true,
  rustc: true,
  sccache: true,
  cmake: true,
  ninja: true,
  make: true,
  glslc: true,
  clang: true,
  "clang++": true,
  gcc: true,
  "g++": true,
  cc1: true,
  cc1plus: true,
  ld: true,
  cpp: true,
  "rust-lld": true,
};

export interface ProcessSnapshot {
  exe: string;
  args: string[];
  cwd: string | null;
}

// Build a snapshot from a raw /proc cmdline (NUL-separated) and a possibly
// unreadable cwd (null when e.g. the process belongs to another user).
export function snapshotFrom(cmdline: string, cwd: string | null): ProcessSnapshot {
  const args = cmdline.split("\0").filter(Boolean);
  const exe = args[0]?.split("/").pop() ?? "";
  return { exe, args, cwd };
}

// Path-boundary-aware containment: /x/cargo-a must not match dir /x/cargo-ab.
export function pathInsideDir(dir: string, path: string | null): boolean {
  if (path === null) return false;
  return path === dir || path.startsWith(`${dir}/`);
}

// Pure decision: a target dir is in use when an allowlisted build tool
// mentions it on its command line, or when any process runs inside it.
export function targetDirInUse(dir: string, procs: readonly ProcessSnapshot[]): boolean {
  for (const proc of procs) {
    if (IN_USE_EXES[proc.exe] && proc.args.join(" ").includes(dir)) return true;
    if (pathInsideDir(dir, proc.cwd)) return true;
  }

  return false;
}

function inUse(dir: string): boolean {
  if (process.platform !== "linux") return false;
  const procs: ProcessSnapshot[] = [];
  for (const pid of readdirSync("/proc")) {
    if (!/^\d+$/.test(pid)) continue;
    try {
      const cmdline = readFileSync(`/proc/${pid}/cmdline`, "utf8");
      let cwd: string | null = null;
      try {
        cwd = readlinkSync(`/proc/${pid}/cwd`);
      } catch {
        // Another user's process has an unreadable cwd; its cmdline still counts.
      }

      procs.push(snapshotFrom(cmdline, cwd));
    } catch {
      // Process exited between readdir and read.
    }
  }

  return targetDirInUse(dir, procs);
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
      console.log(`KEEP ${dir} (build process active)`);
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
