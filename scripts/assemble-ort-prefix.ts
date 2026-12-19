// Assemble a gate-valid static ONNX Runtime prefix for fresh machines:
// <data-dir>/lib/onnxruntime-1.31.0-static/{lib,include,<identity manifest>},
// the layout scripts/install.ts auto-discovers and tools/native-lib-source
// validates. Sources, in order: an explicit --lib/--header, the ort-sys pyke
// dfbin cache (~/.cache/ort.pyke.io), then the pinned dfbin download and the
// upstream v1.31.0 header. Hashes are verified against the pins below before
// anything is written; an existing non-empty dest is refused unless --force.
//
// Usage: bun scripts/assemble-ort-prefix.ts [--dest DIR] [--lib FILE]
//          [--header FILE] [--target TRIPLE] [--force] [--dry-run]

import { object } from "@optique/core/constructs";
import { message } from "@optique/core/message";
import { optional } from "@optique/core/modifiers";
import { option } from "@optique/core/primitives";
import { string } from "@optique/core/valueparser";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  closeSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";

import { dirname, isAbsolute, join, resolve } from "node:path";
import { defaultLayout } from "./install";
import { dryRunFlag, runCli } from "./lib/cli";

export const ORT_VERSION = "1.31.0";
export const PREFIX_NAME = `onnxruntime-${ORT_VERSION}-static`;
export const LIB_NAME = "libonnxruntime.a";
export const HEADER_NAME = "onnxruntime_c_api.h";
export const ABI_SENTINEL = "OrtGetApiBase";
/** ort-sys 2.0.0-rc.15 dist.tsv: `none`-features x86_64-unknown-linux-gnu row. */
export const DFBIN_DIST_HASH = "02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678";
/** sha256 of the `none`-features dist's libonnxruntime.a (see lto-commit-ort). */
export const EXPECTED_LIB_SHA256 =
  "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493";
/** sha256 of the upstream v1.31.0 onnxruntime_c_api.h. */
export const EXPECTED_HEADER_SHA256 =
  "43d584f596ef66820421317df32a79a95fc1d39ee46cb3971a870c08d8ba4baa";

export function dfbinUrl(target: string): string {
  return `https://cdn.pyke.io/0/pyke:ort-rs/ms@${ORT_VERSION}/${target}.tar.lzma2`;
}

export function headerUrl(): string {
  return `https://raw.githubusercontent.com/microsoft/onnxruntime/v${ORT_VERSION}/include/onnxruntime/core/session/${HEADER_NAME}`;
}

/** Default dest: the same data-dir layout install.ts resolves for `bin/`. */
export function defaultDest(env: NodeJS.ProcessEnv): string {
  return join(defaultLayout(env).prefix, "lib", PREFIX_NAME);
}

export function sha256(data: Uint8Array): string {
  return createHash("sha256").update(data).digest("hex");
}

export function renderManifest(fields: {
  targetTriple: string;
  libSha256: string;
  headerSha256: string;
}): string {
  return [
    `source_rev = onnxruntime-v${ORT_VERSION}`,
    "patch_hashes = ",
    `target_triple = ${fields.targetTriple}`,
    "kind = static",
    `library_checksums = ${LIB_NAME}:${fields.libSha256}`,
    `abi_sentinel = ${ABI_SENTINEL}`,
    `header_sha256 = ${fields.headerSha256}`,
    "backend_flags = cpu",
    "",
  ].join("\n");
}

/** `<cacheRoot>/ort.pyke.io/dfbin/<target>/<dist>/<lib>`: the pinned
 * `none`-features dist dir wins; any other cached dist is a fallback. */
export function findCachedLib(cacheRoot: string, target: string): string | undefined {
  const base = join(cacheRoot, "ort.pyke.io", "dfbin", target);
  if (!existsSync(base)) return undefined;
  const pinned = join(base, DFBIN_DIST_HASH, LIB_NAME);
  if (existsSync(pinned)) return pinned;
  const found = readdirSync(base, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => join(base, entry.name, LIB_NAME))
    .filter((path) => existsSync(path))
    .sort();

  return found[0];
}

function cacheHome(env: NodeJS.ProcessEnv): string {
  const xdg = env.XDG_CACHE_HOME;
  if (xdg && isAbsolute(xdg)) return xdg;
  const home = env.HOME;
  if (!home || !isAbsolute(home)) {
    throw new Error("assemble-ort-prefix: HOME must be set to an absolute path");
  }

  return join(home, ".cache");
}

export function rustcTargetTriple(): string {
  const run = spawnSync("rustc", ["-vV"], { encoding: "utf8" });
  if (run.status !== 0) {
    throw new Error(
      `assemble-ort-prefix: rustc -vV failed (${
        run.stderr?.trim() || run.error?.message || "no output"
      })`,
    );
  }

  const host = run.stdout
    .split("\n")
    .find((line) => line.startsWith("host: "))
    ?.slice("host: ".length)
    .trim();

  if (!host) throw new Error("assemble-ort-prefix: rustc -vV has no host line");
  return host;
}

export interface AssembleOptions {
  dest?: string;
  lib?: string;
  header?: string;
  targetTriple?: string;
  force?: boolean;
  dryRun?: boolean;
  env?: NodeJS.ProcessEnv;
  /** Test seams: pinned hashes the fetched bytes must match. */
  expectedLibSha256?: string;
  expectedHeaderSha256?: string;
  expectedDistSha256?: string;
}

interface Plan {
  dest: string;
  targetTriple: string;
  libSource: string;
  headerSource: string;
  lines: string[];
}

function destNonEmpty(dest: string): boolean {
  return existsSync(dest) && readdirSync(dest).length > 0;
}

/** Resolve lib/header sources without any network or writes. */
export function planAssembly(opts: AssembleOptions = {}): Plan {
  const env = opts.env ?? process.env;
  const dest = resolve(opts.dest ?? defaultDest(env));
  const targetTriple = opts.targetTriple ?? rustcTargetTriple();
  const lib = opts.lib
    ? resolve(opts.lib)
    : findCachedLib(cacheHome(env), targetTriple) ?? `${dfbinUrl(targetTriple)} (download)`;

  const header = opts.header ?? env.HONKBOX_ORT_HEADER ?? `${headerUrl()} (download)`;
  const refused = destNonEmpty(dest) && !opts.force;
  if (refused && !opts.dryRun) {
    throw new Error(
      `assemble-ort-prefix: dest ${dest} already exists and is non-empty (pass --force to replace it)`,
    );
  }

  const lines = [
    `dest:          ${dest}`,
    `target_triple: ${targetTriple}`,
    `lib:           ${lib}`,
    `header:        ${header}`,
    `manifest:      ${
      join(dest, "honkbox-lib-identity.toml")
    } (kind=static, backend_flags=cpu, source_rev=onnxruntime-v${ORT_VERSION})`,
    ...(refused
      ? [`dest_exists:    ${dest} already exists and is non-empty; would refuse without --force`]
      : []),
  ];

  return { dest, targetTriple, libSource: lib, headerSource: header, lines };
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`assemble-ort-prefix: GET ${url} -> HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

/** ponytail: the dfbin tarball is a raw LZMA2 stream (Deno-tar payload, not
 * an xz container), so extraction shells out to system xz+tar (no in-process
 * LZMA2 in the stdlib); the tarball is hash-verified before extraction. */
function extractLib(tarball: string, workDir: string): string {
  mkdirSync(workDir, { recursive: true });
  const tarPath = `${tarball}.tar`;
  // fd redirect, not a pipe buffer: the decoded tar is ~112 MB.
  const fd = openSync(tarPath, "w");
  let decoded;
  try {
    decoded = spawnSync("xz", ["-dc", "--format=raw", "--filters=lzma2=dict=64MiB", tarball], {
      stdio: ["ignore", fd, "pipe"],
    });
  } finally {
    closeSync(fd);
  }

  if (decoded.status !== 0) {
    throw new Error(
      `assemble-ort-prefix: xz raw-lzma2 decode of ${tarball} failed: ${
        decoded.stderr?.toString().trim() || decoded.error?.message
      }`,
    );
  }

  const run = spawnSync("tar", ["-xf", tarPath, "-C", workDir], { encoding: "utf8" });
  if (run.status !== 0) {
    throw new Error(
      `assemble-ort-prefix: tar -xf ${tarPath} failed: ${run.stderr?.trim() || run.error?.message}`,
    );
  }

  const stack = [workDir];
  while (stack.length) {
    const dir = stack.pop() as string;
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) stack.push(path);
      else if (entry.name === LIB_NAME) return path;
    }
  }

  throw new Error(`assemble-ort-prefix: no ${LIB_NAME} inside ${tarball}`);
}

export async function assemble(opts: AssembleOptions = {}): Promise<Plan> {
  const plan = planAssembly(opts);
  console.log(plan.lines.join("\n"));
  if (opts.dryRun) {
    console.log("dry-run: no writes, no network");
    return plan;
  }

  const expectedLib = opts.expectedLibSha256 ?? EXPECTED_LIB_SHA256;
  const expectedHeader = opts.expectedHeaderSha256 ?? EXPECTED_HEADER_SHA256;

  // Stage beside dest so the final rename is atomic on the same filesystem.
  const staging = `${plan.dest}.staging-${process.pid}`;
  rmSync(staging, { recursive: true, force: true });
  mkdirSync(staging, { recursive: true });
  try {
    let libPath: string;
    if (plan.libSource.endsWith("(download)")) {
      const url = plan.libSource.slice(0, -" (download)".length);
      const tarball = join(staging, "dist.tar.lzma2");
      const bytes = await fetchBytes(url);
      const distSha = sha256(bytes);
      const expectedDist = opts.expectedDistSha256 ?? DFBIN_DIST_HASH;
      if (distSha !== expectedDist) {
        throw new Error(
          `assemble-ort-prefix: dist sha256 mismatch: got ${distSha}, want ${expectedDist}`,
        );
      }

      writeFileSync(tarball, bytes);
      libPath = extractLib(tarball, join(staging, "extracted"));
    } else {
      libPath = plan.libSource;
    }

    const libSha = sha256(readFileSync(libPath));
    if (libSha !== expectedLib) {
      throw new Error(
        `assemble-ort-prefix: ${LIB_NAME} sha256 mismatch: got ${libSha}, want ${expectedLib}`,
      );
    }

    const headerBytes = plan.headerSource.endsWith("(download)")
      ? await fetchBytes(plan.headerSource.slice(0, -" (download)".length).trim())
      : readFileSync(resolve(plan.headerSource));

    const headerSha = sha256(headerBytes);
    if (headerSha !== expectedHeader) {
      throw new Error(
        `assemble-ort-prefix: header sha256 mismatch: got ${headerSha}, want ${expectedHeader}`,
      );
    }

    if (!new TextDecoder().decode(headerBytes).includes(ABI_SENTINEL)) {
      throw new Error(`assemble-ort-prefix: header lacks abi sentinel ${ABI_SENTINEL}`);
    }

    const libDir = join(staging, "lib");
    const includeDir = join(staging, "include");
    mkdirSync(libDir, { recursive: true });
    mkdirSync(includeDir, { recursive: true });
    copyFileSync(libPath, join(libDir, LIB_NAME));
    writeFileSync(join(includeDir, HEADER_NAME), headerBytes);
    writeFileSync(
      join(staging, "honkbox-lib-identity.toml"),
      renderManifest({
        targetTriple: plan.targetTriple,
        libSha256: libSha,
        headerSha256: headerSha,
      }),
    );

    rmSync(plan.dest, { recursive: true, force: true });
    mkdirSync(dirname(plan.dest), { recursive: true });
    renameSync(staging, plan.dest);
  } catch (err) {
    rmSync(staging, { recursive: true, force: true });
    throw err;
  }

  console.log(`assembled ${plan.dest}`);
  console.log(
    `validate: HONKBOX_ORT_LINK_SOURCE=system:${plan.dest} cargo run --quiet --manifest-path tools/native-lib-source/Cargo.toml -- ort -- echo OK`,
  );

  return plan;
}

export async function main(): Promise<void> {
  const args = runCli(
    object({
      dest: optional(
        option("--dest", string({ metavar: "DIR" }), {
          description:
            message`Prefix dest dir (default: <data-dir>/lib/onnxruntime-1.31.0-static).`,
        }),
      ),
      lib: optional(
        option("--lib", string({ metavar: "FILE" }), {
          description: message`Local libonnxruntime.a (default: dfbin cache, then download).`,
        }),
      ),
      header: optional(
        option("--header", string({ metavar: "FILE" }), {
          description:
            message`Local onnxruntime_c_api.h (default: HONKBOX_ORT_HEADER, then download).`,
        }),
      ),
      target: optional(
        option("--target", string({ metavar: "TRIPLE" }), {
          description: message`Target triple (default: rustc -vV host).`,
        }),
      ),
      force: option("--force", { description: message`Replace a non-empty dest.` }),
      dryRun: dryRunFlag(),
    }),
    { programName: "bun scripts/assemble-ort-prefix.ts" },
  );

  await assemble({
    dest: args.dest,
    lib: args.lib,
    header: args.header,
    targetTriple: args.target,
    force: args.force,
    dryRun: args.dryRun,
  });
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
