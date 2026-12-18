// User-level install for honkbox: build the selected profile, place it under
// $XDG_DATA_HOME/honkbox/bin, and link ~/.local/bin/honkbox to it.
// On Windows the symlink is attempted first; on failure it warns and copies.
// Runtime state stays in the XDG state dir; this script never writes there.
//
// Usage: bun scripts/install.ts [--prefix DIR] [--bindir DIR] [--dry-run]
//                              [--no-build] [--force]
//                              [--profile release|release-lto|dev-opt|pgo]

import {
  chmodSync,
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";

import { dirname, isAbsolute, join, resolve } from "node:path";

import { merge, object } from "@optique/core/constructs";
import { message } from "@optique/core/message";
import { optional } from "@optique/core/modifiers";
import type { InferValue } from "@optique/core/parser";
import { option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { dryRunFlag, runCli } from "./lib/cli";
import { pgoMergedProfile } from "./pgo";

const ROOT = join(import.meta.dir, "..");
const BIN = process.platform === "win32" ? "honkbox.exe" : "honkbox";

export type BuildProfile = "release" | "release-lto" | "dev-opt" | "pgo";

const BUILD_PROFILES: Record<BuildProfile, { cargoProfile: string; features: string[]; }> = {
  "release": { cargoProfile: "release", features: ["release"] },
  "release-lto": { cargoProfile: "release-lto", features: ["release"] },
  "dev-opt": { cargoProfile: "dev-opt", features: [] },
  "pgo": { cargoProfile: "release-lto", features: ["release"] },
};

export function parseBuildProfile(value: string): BuildProfile {
  if (value in BUILD_PROFILES) return value as BuildProfile;
  const names = Object.keys(BUILD_PROFILES).join("|");
  throw new Error(`install: --profile must be one of ${names} (got ${value})`);
}

/** Default ONNX Runtime prefix under the install data dir (`<prefix>/lib/`,
 * the same layout `defaultLayout` resolves for `bin/`): directories named
 * `onnxruntime-*-static` whose identity manifest says `kind = static` and
 * that hold `lib/`. Exactly one candidate wins; zero yields undefined and
 * more than one throws (never silently pick a version). The gate still
 * fully validates the chosen prefix at build time. */
export function discoverOrtPrefix(env: NodeJS.ProcessEnv): string | undefined {
  let libDir: string;
  try {
    libDir = join(defaultLayout(env).prefix, "lib");
  } catch {
    return undefined; // no usable HOME/XDG: caller keeps the fail-fast error
  }
  let dirs: string[];
  try {
    dirs = readdirSync(libDir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name);
  } catch {
    return undefined;
  }
  const candidates = dirs
    .filter((name) => {
      if (!/^onnxruntime-.+-static$/.test(name)) return false;
      if (!existsSync(join(libDir, name, "lib"))) return false;
      try {
        return readFileSync(join(libDir, name, "honkbox-lib-identity.toml"), "utf8")
          .match(/^kind\s*=\s*(\S+)/m)?.[1] === "static";
      } catch {
        return false;
      }
    })
    .sort();
  if (candidates.length > 1) {
    throw new Error(
      `install: multiple auto-discovered ONNX Runtime prefixes under ${libDir}: ${
        candidates.join(", ")
      } — set HONKBOX_ORT_LINK_SOURCE explicitly`,
    );
  }
  const chosen = candidates[0];
  return chosen ? join(libDir, chosen) : undefined;
}

/** ort consumers are off `download-binaries` (2026-12-17), so a `release`
 * build links only when ORT_LIB_PATH/ORT_LIB_LOCATION is set directly, or
 * HONKBOX_ORT_LINK_SOURCE names a pinned/system prefix that the
 * native-lib-source gate validates and turns into ORT_LIB_PATH. * Precedence: ORT_LIB_PATH/ORT_LIB_LOCATION > explicit
 * HONKBOX_ORT_LINK_SOURCE (incl. `vendor`, which keeps the fail-fast throw)
 * > `discoverOrtPrefix` under the default layout (internal `--prefix`
 * installs still use the default data dir here; explicit env wins) > throw.
 * Discovery sets `env.HONKBOX_ORT_LINK_SOURCE` (the gate re-reads it; the
 * preflight call at `buildServer` mutates env before its `{...env}` copy)
 * and never derives ORT_LIB_PATH itself. */
export function withOrtLinkSource(
  profile: BuildProfile,
  env: NodeJS.ProcessEnv,
  cargoArgs: string[],
): string[] {
  if (!BUILD_PROFILES[profile].features.includes("release")) return cargoArgs;
  if (env.ORT_LIB_PATH?.trim() || env.ORT_LIB_LOCATION?.trim()) return cargoArgs;
  let source = env.HONKBOX_ORT_LINK_SOURCE?.trim();
  if (!source) {
    const discovered = discoverOrtPrefix(env);
    if (discovered) {
      source = `pinned:${discovered}`;
      // buildServer spreads env after its preflight call, so the synthesized
      // value is what the gate child sees; later calls see it as explicit
      // and do not re-log. Never set ORT_LIB_PATH here (gate-only).
      env.HONKBOX_ORT_LINK_SOURCE = source;
      console.warn(`install: auto-discovered ONNX Runtime prefix ${discovered}`);
    }
  }
  if (source && source !== "vendor") {
    const prefix = source.startsWith("pinned:")
      ? source.slice("pinned:".length)
      : source.startsWith("system:")
      ? source.slice("system:".length)
      : null;
    let kind: string | undefined;
    if (prefix) {
      try {
        kind = readFileSync(join(prefix, "honkbox-lib-identity.toml"), "utf8").match(
          /^kind\s*=\s*(\S+)/m,
        )?.[1];
      } catch {
        kind = undefined; // the gate reports unreadable/invalid prefixes
      }
    }
    if (kind === "shared") {
      throw new Error(
        "install: shared ONNX Runtime prefixes are unsupported for install:local "
          + "(no rpath or sidecar .so is installed, so the binary would not start): use a static prefix",
      );
    }
    return [
      "cargo",
      "run",
      "--quiet",
      "--manifest-path",
      "tools/native-lib-source/Cargo.toml",
      "--",
      "ort",
      "--",
      ...cargoArgs,
    ];
  }
  throw new Error(
    "install: no ONNX Runtime link source for the ort consumers in the `release` feature set "
      + "(ort download-binaries is off by design): set ORT_LIB_PATH=<prefix>/lib (or ORT_LIB_LOCATION), "
      + "or HONKBOX_ORT_LINK_SOURCE=pinned:<absolute-prefix>|system:<prefix> pointing at a validated "
      + "ONNX Runtime prefix (see tools/native-lib-source)",
  );
}

const COPY_MARKER = ".honkbox-link-copy";

export interface Layout {
  prefix: string;
  bindir: string;
  binary: string;
  link: string;
}

export interface FileOptions {
  dryRun?: boolean;
  force?: boolean;
  // Fallback override and seams for deterministic tests.
  fallbackToCopy?: boolean;
  link?: (target: string, path: string) => void;
  warn?: (message: string) => void;
}

function homeDir(env: NodeJS.ProcessEnv): string {
  const home = env.HOME ?? (process.platform === "win32" ? env.USERPROFILE : undefined);
  if (!home || !isAbsolute(home)) {
    throw new Error("install: HOME must be set to an absolute path");
  }

  return home;
}

/** Resolve the install layout from HOME / XDG_DATA_HOME. Pure: no process env default. */
export function defaultLayout(env: NodeJS.ProcessEnv): Layout {
  const home = homeDir(env);
  const xdgData = env.XDG_DATA_HOME;
  const prefix = xdgData && isAbsolute(xdgData)
    ? join(xdgData, "honkbox")
    : join(home, ".local/share/honkbox");

  const bindir = join(home, ".local/bin");
  return { prefix, bindir, binary: join(prefix, "bin", BIN), link: join(bindir, BIN) };
}

// Shared install/uninstall flag grammar (the scripts/ parsing convention,
// built on @optique): --prefix, --bindir and --dry-run.
export const layoutOptions = object({
  prefix: optional(
    option("--prefix", string(), { description: message`Absolute install prefix.` }),
  ),
  bindir: optional(
    option("--bindir", string(), {
      description: message`Absolute directory for the command link.`,
    }),
  ),
  dryRun: dryRunFlag(),
});

export type LayoutArgs = InferValue<typeof layoutOptions>;

/** Apply the parsed layout flags onto the HOME/XDG-derived default layout. */
export function layoutFromArgs(
  args: LayoutArgs,
  env: NodeJS.ProcessEnv,
): { layout: Layout; dryRun: boolean; } {
  const layout = defaultLayout(env);
  if (args.prefix !== undefined) {
    if (!isAbsolute(args.prefix)) {
      throw new Error("install: --prefix needs an absolute path");
    }

    layout.prefix = args.prefix;
    layout.binary = join(args.prefix, "bin", BIN);
  }

  if (args.bindir !== undefined) {
    if (!isAbsolute(args.bindir)) {
      throw new Error("install: --bindir needs an absolute path");
    }

    layout.bindir = args.bindir;
    layout.link = join(args.bindir, BIN);
  }

  return { layout, dryRun: args.dryRun };
}

/** Where cargo puts the built binary (honours CARGO_TARGET_DIR and profile). */
export function releaseBinary(
  root: string,
  env: NodeJS.ProcessEnv,
  profile: BuildProfile = "release",
): string {
  const target = env.CARGO_TARGET_DIR
    ? resolve(root, env.CARGO_TARGET_DIR)
    : join(root, "target");

  const dir = BUILD_PROFILES[profile].cargoProfile;
  return join(target, dir, BIN);
}

/** Runtime state path, reported for visibility; never created by the installer. */
export function dataDirHint(env: NodeJS.ProcessEnv): string {
  const xdgState = env.XDG_STATE_HOME;
  if (xdgState && isAbsolute(xdgState)) {
    return join(xdgState, "honkbox");
  }

  return join(homeDir(env), ".local/state/honkbox");
}

type Kind = "missing" | "link" | "other";

function pathKind(path: string): Kind {
  try {
    return lstatSync(path).isSymbolicLink() ? "link" : "other";
  } catch {
    return "missing";
  }
}

function linkTarget(path: string): string | null {
  try {
    return readlinkSync(path);
  } catch {
    return null;
  }
}

function copyMarkerPath(layout: Layout): string {
  return join(dirname(layout.binary), COPY_MARKER);
}

/** Symlink first; Windows without symlink privileges warns and copies instead. */
function createCommandLink(layout: Layout, opts: FileOptions): void {
  const marker = copyMarkerPath(layout);
  const link = opts.link ?? symlinkSync;
  try {
    link(layout.binary, layout.link);
    rmSync(marker, { force: true });
  } catch (err) {
    if (!(opts.fallbackToCopy ?? process.platform === "win32")) {
      throw err;
    }

    const warn = opts.warn ?? console.warn;
    warn(
      `honkbox install: symlink failed (${err instanceof Error ? err.message : String(err)}); `
        + `copying to ${layout.link}`,
    );

    copyFileSync(layout.binary, layout.link);
    writeFileSync(marker, layout.link, "utf8");
  }
}

/** Copy the built binary, then link (or, on Windows failure, copy) the command. */
export function installFiles(layout: Layout, source: string, opts: FileOptions = {}): void {
  const linkKind = pathKind(layout.link);
  const linkIsForeign = linkKind !== "missing" && linkTarget(layout.link) !== layout.binary;
  const binaryIsLink = pathKind(layout.binary) === "link";

  if (opts.dryRun) {
    console.log(`[dry-run] install ${source} -> ${layout.binary}`);
    console.log(`[dry-run] link ${layout.link} -> ${layout.binary}`);
    if (linkIsForeign && !opts.force) {
      console.log(`[dry-run] would refuse: ${layout.link} points somewhere else (use --force)`);
    }

    if (binaryIsLink && !opts.force) {
      console.log(`[dry-run] would refuse: ${layout.binary} is a symlink (use --force)`);
    }

    return;
  }

  if (!existsSync(source)) {
    throw new Error(`install: release binary missing: ${source} (run without --no-build)`);
  }

  if (binaryIsLink && !opts.force) {
    throw new Error(`install: refusing to overwrite symlink ${layout.binary} (use --force)`);
  }

  if (linkIsForeign && !opts.force) {
    throw new Error(`install: refusing to replace ${layout.link} (use --force)`);
  }

  mkdirSync(dirname(layout.binary), { recursive: true });
  mkdirSync(layout.bindir, { recursive: true });
  if (binaryIsLink) {
    rmSync(layout.binary);
  }

  copyFileSync(source, layout.binary);
  chmodSync(layout.binary, 0o755);
  if (linkKind !== "missing") {
    rmSync(layout.link);
  }

  createCommandLink(layout, opts);
}

async function run(
  args: string[],
  cwd: string,
  env: NodeJS.ProcessEnv = process.env,
): Promise<void> {
  const proc = Bun.spawn(args, { cwd, env, stdout: "inherit", stderr: "inherit" });
  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(`install: ${args.join(" ")} failed (exit ${code})`);
  }
}

/** Same order as the CI release job: vendor sync, web assets, server binary. */
export async function buildServer(
  profile: BuildProfile = "release",
  root: string = ROOT,
  env: NodeJS.ProcessEnv = process.env,
): Promise<void> {
  withOrtLinkSource(profile, env, []); // preflight: fail before vendor/web builds
  const bun = process.execPath;
  await run([bun, "scripts/vendor-patches.ts", "sync"], root, env);
  await run([bun, "run", "build:web"], root, env);
  const { cargoProfile, features } = BUILD_PROFILES[profile];
  const cargoArgs = [
    "cargo",
    "build",
    "--profile",
    cargoProfile,
    "--locked",
    "-p",
    "honkbox-server",
  ];

  if (features.length > 0) cargoArgs.push("--features", features.join(","));
  const buildEnv = { ...env };
  if (profile === "pgo") {
    const merged = pgoMergedProfile(env);
    if (!existsSync(merged)) {
      throw new Error(
        `install: PGO merged profile missing: ${merged} (run bun run pgo:gen, run a representative workload, then bun run pgo:merge)`,
      );
    }

    const base = env.RUSTFLAGS?.trim();
    const flag = `-Cprofile-use=${merged}`;
    buildEnv.RUSTFLAGS = base ? `${base} ${flag}` : flag;
  }

  if (BUILD_PROFILES[profile].features.includes("release") && process.platform === "linux") {
    // Fat LTO bundles protobuf-lite objects from both audio-cpp-sys and the
    // static ONNX Runtime into the final link (duplicate symbols); the
    // linker keeps the first definition. See .tmp/intercom/lto-commit-ort.md.
    const base = buildEnv.RUSTFLAGS?.trim();
    const flag = "-Clink-arg=-Wl,--allow-multiple-definition";
    buildEnv.RUSTFLAGS = base ? `${base} ${flag}` : flag;
  }
  await run(withOrtLinkSource(profile, env, cargoArgs), root, buildEnv);
}

/** Backward-compat alias (release profile). */
export async function buildRelease(root: string = ROOT): Promise<void> {
  await buildServer("release", root);
}

function isManagedCopy(layout: Layout, marker: string): boolean {
  try {
    return readFileSync(marker, "utf8").trim() === layout.link;
  } catch {
    return false;
  }
}

/** Remove the link or marker-managed copy; --purge removes the prefix, never state. */
export function uninstallFiles(
  layout: Layout,
  opts: { dryRun?: boolean; purge?: boolean; } = {},
): void {
  const marker = copyMarkerPath(layout);
  const kind = pathKind(layout.link);
  if (kind === "link") {
    if (linkTarget(layout.link) !== layout.binary) {
      throw new Error(`uninstall: ${layout.link} points elsewhere; refusing to remove`);
    }

    if (opts.dryRun) {
      console.log(`[dry-run] remove ${layout.link}`);
    } else {
      rmSync(layout.link);
    }
  } else if (kind === "other") {
    if (!isManagedCopy(layout, marker)) {
      throw new Error(`uninstall: ${layout.link} is not an installer-managed copy`);
    }

    if (opts.dryRun) {
      console.log(`[dry-run] remove ${layout.link}`);
    } else {
      rmSync(layout.link);
      rmSync(marker, { force: true });
    }
  }

  if (opts.purge) {
    if (opts.dryRun) {
      console.log(`[dry-run] remove ${layout.prefix}`);
    } else {
      rmSync(layout.prefix, { recursive: true, force: true });
    }
  }
}

export async function main(): Promise<void> {
  const args = runCli(
    merge(
      layoutOptions,
      object({
        noBuild: option("--no-build", {
          description: message`Skip building the server binary.`,
        }),
        force: option("--force", {
          description: message`Overwrite foreign links and symlinked binaries.`,
        }),
        profile: optional(
          option("--profile", string(), {
            description:
              message`Build profile: release|release-lto|dev-opt|pgo (default: release).`,
          }),
        ),
      }),
    ),
    { programName: "bun scripts/install.ts" },
  );

  const { layout, dryRun } = layoutFromArgs(args, process.env);
  const build = !args.noBuild;
  const force = args.force;
  const profile = parseBuildProfile(args.profile ?? "release");

  if (build && !dryRun) {
    await buildServer(profile, ROOT, process.env);
  } else {
    console.log(
      build ? `[dry-run] would build (${profile} profile)` : "skipping build (--no-build)",
    );
  }

  const source = releaseBinary(ROOT, process.env, profile);
  installFiles(layout, source, { dryRun, force });
  if (!dryRun) {
    console.log(`installed ${layout.binary}`);
    console.log(`command: ${layout.link}`);
  }

  console.log(`runtime data dir: ${dataDirHint(process.env)} (override with --data-dir)`);
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
