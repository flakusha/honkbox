// Dynamic fetch + patch stack for vendor/diffusion-rs (git mode) and
// crates.io tarballs ([[vendor.crate]] — e.g. llama-cpp-sys-4, sha256-
// pinned, extracted verbatim from the static CDN, no submodules) or git
// checkouts ([[vendor.crate]] with git-* keys: crate repo at a pinned rev,
// pinned submodule overrides, same extracted layout).
//
// vendor/ is gitignored scratch, never committed. `sync` converges it from
// the pins in vendor.manifest.toml: shallow-fetch the diffusion-rs checkout
// at [vendor].rev, materialize each [[vendor.nested]] copy inside it at its
// own rev (upstream tracks them as git submodules; the fetch lands them as
// plain files so the tree builds with no submodule step), prune the listed
// dirs, then apply vendor_patches/ in manifest order.
//
// Idempotence model (mirrors custom_nodes_deps.py minus its branch tracking:
// every source here is a detached rev, never a branch): per managed repo,
// fetch only when .git is missing or HEAD != rev; a rev move under a dirty
// repo is refused loudly, never discarded. Per patch: already-applied
// (reverse --check passes) skips, else forward --check then apply; anything
// else is a loud refusal naming the patch. Re-runnable and self-healing:
// rm -rf vendor/ + sync always converges from empty.
//
// --dry-run performs NO network and NO mutation: manifest parse + patch
// files exist + per-repo would-fetch/would-move + per-patch
// would-apply/already-applied, exiting non-zero when sync would change or
// refuse anything. Escape hatch: rm -rf vendor/ + sync (no --force flag).
//
// Network-free after the first fetch: a converged tree needs no network.
// Usage: bun scripts/vendor-patches.ts sync [--dry-run]

import {
  chmodSync,
  cpSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";

import { object } from "@optique/core/constructs";
import { argument } from "@optique/core/primitives";
import { choice } from "@optique/core/valueparser";
import { join, sep } from "node:path";
import { dryRunFlag, runCli } from "./lib/cli";
import { acquireVendorSyncLock } from "./lib/vendor-sync-lock";
import { applyPatchBytes, type GitResult, planCratePatch } from "./vendor-patch-bytes";

const ROOT = join(import.meta.dir, "..");
const MANIFEST_NAME = "vendor.manifest.toml";
const PATCHES_DIR = "vendor_patches";
const VENDOR_DIR = "vendor";
const TOP_NAME = "diffusion-rs";
const NODE = "vendor";
const GLSLC_LIMITER_SRC = "scripts/glslc-limit/glslc";
const GLSLC_LIMITER_DIR = ".cargo/glslc-limit";

// Git for Windows defaults to core.autocrlf=true: a fresh vendored checkout
// would materialize CRLF source trees, whose context no longer matches the
// LF bytes shipped in crates.io tarballs. Force LF at materialization only
// (one-shot -c flags; nothing is persisted in the vendor scratch).
const LF_GIT_CONFIG = ["-c", "core.autocrlf=false", "-c", "core.eol=lf"];

// spawnSync env wants defined values; absent entries are simply inherited.
const BASE_ENV = process.env as Record<string, string>;

interface Nested {
  path: string;
  url: string;
  rev: string;
  prune: string[];
}

// A crates.io tarball vendored verbatim (git-tag-less dependencies: the
// tarball is the exact artifact cargo builds from and ships e.g. llama.cpp
// sources inline, where the upstream git repo uses submodules), OR a git
// checkout of the crate's upstream repo at a pinned rev with pinned
// submodule overrides (same extracted layout under vendor/<dir>; the Rust
// side can stay at its publish commit while a bundled C++ submodule moves
// forward). Exactly one source per entry.
interface CrateGitSubmodule {
  // path relative to the upstream repo root, e.g. "llama-cpp-sys-4/llama.cpp"
  path: string;
  rev: string;
}

interface CrateGitWorkspaceDep {
  // `name = { workspace = true, ... }` in the crate manifest resolves to
  // this version; extra keys (e.g. features) are preserved. Verified against
  // the upstream root `[workspace.dependencies]` at git-rev; any unlisted
  // survivor fails the sync loudly so the next rev bump re-checks the mapping.
  name: string;
  spec: string;
}

interface CrateGit {
  url: string;
  rev: string;
  // crate dir inside the repo, e.g. "llama-cpp-sys-4"
  subdir: string;
  submodules: CrateGitSubmodule[];
  workspaceDeps: CrateGitWorkspaceDep[];
}

interface Crate {
  name: string;
  version: string;
  // tarball source (static CDN checksum); exactly one of sha256/git is set.
  sha256?: string;
  git?: CrateGit;
  dir: string;
  patches: string[];
}

interface Manifest {
  url: string;
  rev: string;
  patches: string[];
  nested: Nested[];
  crate: Crate[];
}

function git(cwd: string, args: string[], stdin?: Buffer): GitResult {
  const proc = Bun.spawnSync(["git", ...args], {
    cwd,
    env: BASE_ENV,
    stdout: "pipe",
    stderr: "pipe",
    ...(stdin === undefined ? {} : { stdin }),
  });

  return {
    rc: proc.exitCode,
    out: new TextDecoder().decode(proc.stdout).trim(),
    err: new TextDecoder().decode(proc.stderr).trim(),
  };
}

function gitLf(cwd: string, args: string[]): GitResult {
  return git(cwd, [...LF_GIT_CONFIG, ...args]);
}

// Raw patch bytes first, LF-normalized copy only as the fallback: both patch
// forms exist in the wild (see `vendor-patch-bytes.ts`). Fed on stdin, so the
// choice is byte-stable on every OS, needs no temp file, and leaves --dry-run
// mutation-free.
function applyPatch(file: string, flags: string[]): GitResult {
  const full = file.startsWith("/") ? file : join(ROOT, file);
  return applyPatchBytes(
    (patch) => git(ROOT, ["apply", ...flags, "-"], patch),
    readFileSync(full),
  );
}

function fail(message: string): never {
  console.error(`${NODE}: ERROR: ${message}`);
  process.exit(1);
}

function isFullSha(s: string): boolean {
  return /^[0-9a-f]{40}$/.test(s);
}

function parseNested(value: unknown, crateDirs: string[]): Nested[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error("manifest: [vendor].nested must be a list");
  // Nested repos may hang off the top diffusion-rs checkout OR inside a
  // declared [[vendor.crate]] extraction (audio-cpp-sys lands the pinned
  // audio.cpp tree the crate's build script pre-place-strategy reads).
  const roots = [TOP_NAME, ...crateDirs];
  return value.map((entry: unknown, i: number) => {
    const where = `manifest: [vendor].nested[${i}]`;
    if (typeof entry !== "object" || entry === null) throw new Error(`${where} must be a table`);
    const { path, url, rev, prune } = entry as Record<string, unknown>;
    if (
      typeof path !== "string"
      || !roots.some((root) => path === root || path.startsWith(`${root}/`))
    ) {
      throw new Error(
        `${where}.path must start with one of: ${roots.map((r) => `${r}/`).join(", ")}`,
      );
    }

    if (typeof url !== "string" || url === "") throw new Error(`${where}.url must be a string`);
    if (typeof rev !== "string" || !isFullSha(rev)) {
      throw new Error(`${where}.rev must be a full commit SHA`);
    }

    if (
      prune !== undefined && (!Array.isArray(prune) || !prune.every((p) => typeof p === "string"))
    ) {
      throw new Error(`${where}.prune must be a list of strings`);
    }

    return { path, url, rev, prune: (prune as string[] | undefined) ?? [] };
  });
}

function parseCrate(value: unknown): Crate[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error("manifest: [vendor].crate must be a list");
  return value.map((entry: unknown, i: number) => {
    const where = `manifest: [vendor].crate[${i}]`;
    if (typeof entry !== "object" || entry === null) throw new Error(`${where} must be a table`);
    const {
      name,
      version,
      sha256,
      dir,
      patches,
      "git-url": gitUrl,
      "git-rev": gitRev,
      "git-subdir": gitSubdir,
      "git-submodules": gitSubmodules,
      "git-workspace-deps": gitWorkspaceDeps,
    } = entry as Record<string, unknown>;

    if (typeof name !== "string" || name === "") throw new Error(`${where}.name must be a string`);
    if (typeof version !== "string" || version === "") {
      throw new Error(`${where}.version must be a string`);
    }

    // Exactly one source: a crates.io tarball (sha256) or a git checkout
    // (git-url/git-rev/git-subdir + optional git-submodules overrides).
    const hasTarball = sha256 !== undefined;
    const hasGit = gitUrl !== undefined
      || gitRev !== undefined
      || gitSubdir !== undefined
      || gitSubmodules !== undefined;

    if (hasTarball === hasGit) {
      throw new Error(
        `${where} must set exactly one source: sha256 (crates.io tarball) or git-* (git checkout)`,
      );
    }

    let gitSource: CrateGit | undefined;
    if (hasGit) {
      if (typeof gitUrl !== "string" || gitUrl === "") {
        throw new Error(`${where}.git-url must be a string`);
      }

      if (typeof gitRev !== "string" || !isFullSha(gitRev)) {
        throw new Error(`${where}.git-rev must be a full commit SHA`);
      }

      if (typeof gitSubdir !== "string" || gitSubdir === "" || gitSubdir.includes("..")) {
        throw new Error(`${where}.git-subdir must be a safe path relative to the repo root`);
      }

      if (gitSubmodules !== undefined) {
        const ok = Array.isArray(gitSubmodules) && gitSubmodules.every((s) => {
          if (typeof s !== "object" || s === null) return false;
          const t = s as Record<string, unknown>;
          return typeof t.path === "string"
            && !(t.path as string).includes("..")
            && typeof t.rev === "string"
            && isFullSha(t.rev as string);
        });

        if (!ok) {
          throw new Error(`${where}.git-submodules must be a list of { path, rev } tables`);
        }
      }

      if (gitWorkspaceDeps !== undefined) {
        const okDeps = Array.isArray(gitWorkspaceDeps) && gitWorkspaceDeps.every((d) => {
          if (typeof d !== "object" || d === null) return false;
          const t = d as Record<string, unknown>;
          return typeof t.name === "string"
            && (t.name as string) !== ""
            && typeof t.spec === "string"
            && (t.spec as string) !== "";
        });

        if (!okDeps) {
          throw new Error(`${where}.git-workspace-deps must be a list of { name, spec } tables`);
        }
      }

      gitSource = {
        url: gitUrl as string,
        rev: gitRev as string,
        subdir: gitSubdir as string,
        submodules: ((gitSubmodules ?? []) as { path: string; rev: string; }[]).map((s) => ({
          path: s.path,
          rev: s.rev,
        })),
        workspaceDeps: ((gitWorkspaceDeps ?? []) as { name: string; spec: string; }[]).map((d) => ({
          name: d.name,
          spec: d.spec,
        })),
      };
    } else if (typeof sha256 !== "string" || !/^[0-9a-f]{64}$/.test(sha256)) {
      throw new Error(`${where}.sha256 must be a 64-hex checksum of the crates.io tarball`);
    }

    if (typeof dir !== "string" || dir === "" || dir.includes("..")) {
      throw new Error(`${where}.dir must be a safe path relative to vendor/`);
    }

    if (!Array.isArray(patches) || !patches.every((p: unknown) => typeof p === "string")) {
      throw new Error(`${where}.patches must be a list of strings`);
    }

    return {
      name,
      version,
      sha256: hasTarball ? (sha256 as string) : undefined,
      git: gitSource,
      dir,
      patches: [...patches],
    };
  });
}

function parseManifest(text: string): Manifest {
  let data: unknown;
  try {
    data = Bun.TOML.parse(text);
  } catch (error) {
    throw new Error(`manifest: cannot parse ${MANIFEST_NAME}`, { cause: error });
  }

  if (typeof data !== "object" || data === null || !("vendor" in data)) {
    throw new Error("manifest: missing [vendor] table");
  }

  const table: unknown = data.vendor;
  if (typeof table !== "object" || table === null) {
    throw new Error("manifest: [vendor] must be a table");
  }

  for (const key of Object.keys(table)) {
    if (
      key !== "url" && key !== "rev" && key !== "patches" && key !== "nested" && key !== "crate"
    ) {
      throw new Error(`manifest: unknown [vendor] key: ${key}`);
    }
  }

  const { url, rev, patches, nested, crate } = table as Record<string, unknown>;
  if (typeof url !== "string" || url === "") {
    throw new Error("manifest: [vendor].url must be a string");
  }

  if (typeof rev !== "string" || !isFullSha(rev)) {
    throw new Error("manifest: [vendor].rev must be a full commit SHA");
  }

  if (!Array.isArray(patches) || !patches.every((p: unknown) => typeof p === "string")) {
    throw new Error("manifest: [vendor].patches must be a list of strings");
  }

  const crates = parseCrate(crate);
  return {
    url,
    rev,
    patches: [...patches],
    nested: parseNested(nested, crates.map((c) => c.dir)),
    crate: crates,
  };
}

function readLines(path: string): string[] {
  const full = path.startsWith("/") ? path : join(ROOT, path);
  return readFileSync(full, "utf8").replace(/\r\n/g, "\n").split("\n");
}

// Repo-relative paths a patch stack touches, from its ---/+++ headers.
// Handles git-style (a/ b/) and traditional unified diffs; the /dev/null
// side of a create/delete names no repo path and is skipped.
function patchTouched(path: string): string[] {
  const touched = new Set<string>();
  for (const line of readLines(path)) {
    if (line === "--- /dev/null" || line === "+++ /dev/null") continue;
    if (line.startsWith("--- ")) touched.add(line.slice(4).replace(/^(a\/|b\/)/, "").trim());
    else if (line.startsWith("+++ ")) touched.add(line.slice(4).replace(/^(a\/|b\/)/, "").trim());
  }

  return [...touched];
}

// Repo-relative files a patch MODIFIES or DELETES: the --- side of each
// file section, /dev/null excluded (a created file names no pre-image and
// must not be required to exist). Repo-root headers, the diffusion-patch
// convention.
function patchPreImages(path: string): string[] {
  const pre = new Set<string>();
  for (const line of readLines(path)) {
    if (line === "--- /dev/null") continue;
    if (line.startsWith("--- ")) pre.add(line.slice(4).replace(/^(a\/|b\/)/, "").trim());
  }

  return [...pre];
}

// Whether every file a patch modifies or deletes exists. A crate patch
// whose target tree has not landed yet (e.g. the nested audio.cpp checkout
// under audio-cpp-sys, placed after the crate extraction) is deferred to
// the post-landing sweep, never failed.
function patchTargetsExist(file: string): boolean {
  return patchPreImages(file).every((p) => existsSync(join(ROOT, p)));
}

interface Repo {
  // dir relative to ROOT, e.g. vendor/diffusion-rs
  dir: string;
  url: string;
  rev: string;
  prune: string[];
  top: boolean;
}

// Every status entry must be explained: patch-touched files, or (nested
// only) deletions under a prune dir. Anything else is user dirt.
function dirtRefusal(repo: Repo, allowed: Set<string>): string | null {
  // core.quotePath=false: keep spaces/UTF-8 literal so prune-prefix matching sees real paths.
  const status = git(join(ROOT, repo.dir), [
    "-c",
    "core.quotePath=false",
    "status",
    "--porcelain",
    "--ignore-submodules=all",
  ]);

  if (status.rc !== 0) {
    return `${repo.dir}: cannot read worktree status: ${status.err || status.out}`;
  }

  const bad: string[] = [];
  for (const line of status.out.split("\n")) {
    if (line === "") continue;
    // Staged-only entries print as `X<space>path` (e.g. `D docs/gguf.md`
    // left by a prune rm); everything else is `XY<space>path`.
    const stagedOnly = line[0] !== " " && line[0] !== "?";
    const code = line.slice(0, 2);
    let p = stagedOnly ? line.slice(2) : line.slice(3);
    const arrow = p.indexOf(" -> ");
    if (arrow !== -1) p = p.slice(arrow + 4);
    // Porcelain C-quotes paths with spaces (quotePath only covers non-ASCII).
    if (p.startsWith("\"") && p.endsWith("\"")) {
      p = p.slice(1, -1).replace(/\\\\/g, "\\").replace(/\\"/g, "\"");
    }
    // Patch paths are ROOT-relative; status paths are repo-relative.
    if (allowed.has(join(repo.dir, p))) continue;
    if (
      !repo.top && (code === " D" || code === "D ") && repo.prune.some((d) => p.startsWith(`${d}/`))
    ) continue;

    bad.push(p);
  }

  if (bad.length === 0) return null;
  const shown = bad.slice(0, 5).map((p) => JSON.stringify(p)).join(", ");
  const more = bad.length > 5 ? ` (+${bad.length - 5} more)` : "";
  return `${repo.dir}: dirty worktree not explained by the patch stack: ${shown}${more}; revert or rm -rf ${VENDOR_DIR}/ + sync`;
}

function pruneRepo(repo: Repo): void {
  for (const rel of repo.prune) {
    rmSync(join(ROOT, repo.dir, rel), { recursive: true, force: true });
  }
}

// Converge one managed repo to its pinned rev. Returns "same" | "moved" |
// "created", or "would-fetch"/"would-move" under --dry-run (no mutation).
function ensureRepo(repo: Repo, dryRun: boolean): string {
  const dir = join(ROOT, repo.dir);
  if (!existsSync(join(dir, ".git"))) {
    if (dryRun) return "would-fetch";
    mkdirSync(dir, { recursive: true });
    let result = gitLf(dir, ["init", "-q", "-b", "main"]);
    if (result.rc !== 0) fail(`cannot init ${repo.dir}: ${result.err || result.out}`);
    result = git(dir, ["remote", "add", "origin", repo.url]);
    if (result.rc !== 0) {
      rmSync(dir, { recursive: true, force: true });
      fail(`cannot set origin for ${repo.dir}: ${result.err || result.out}`);
    }

    result = gitLf(dir, ["fetch", "--depth", "1", "origin", repo.rev]);
    if (result.rc !== 0) {
      rmSync(dir, { recursive: true, force: true });
      fail(
        `cannot fetch ${repo.url}@${repo.rev.slice(0, 12)} (network?): ${result.err || result.out}`,
      );
    }

    result = gitLf(dir, ["checkout", "-q", repo.rev]);
    if (result.rc !== 0) {
      rmSync(dir, { recursive: true, force: true });
      fail(`cannot check out ${repo.rev} in ${repo.dir}: ${result.err || result.out}`);
    }

    pruneRepo(repo);
    return "created";
  }

  const head = git(dir, ["rev-parse", "HEAD"]);
  if (head.rc !== 0 || head.out === "") {
    fail(`${repo.dir}: no HEAD (interrupted fetch?); rm -rf ${VENDOR_DIR}/ + sync to recover`);
  }

  if (head.out === repo.rev) return "same";
  if (dryRun) return "would-move";
  return "moved";
}

// ── crates.io tarball vendoring ([[vendor.crate]]) ──────────────────────────

// The exact crates.io download URL (static CDN); the sha256 pin in the
// manifest is computed from the same published artifact the cargo registry
// cache stores, so a fresh-machine sync reproduces byte-identical vendor
// trees.
function crateUrl(c: Crate): string {
  return `https://static.crates.io/crates/${c.name}/${c.name}-${c.version}.crate`;
}

// Converge one vendored crate from its crates.io tarball. Idempotence: a
// `.crate-sha256` stamp records the extracted artifact's checksum — a
// matching stamp is "same"; an absent or mismatched stamp (version bump,
// interrupted run) is a clean re-fetch + re-extract. Returns "same" |
// "created", or "would-fetch" under --dry-run (no network, no mutation).
function crateStampFile(c: Crate): string {
  return join(ROOT, VENDOR_DIR, c.dir, c.git !== undefined ? ".crate-git-rev" : ".crate-sha256");
}

// Tarball stamp: the sha256. Git stamp: the super rev + submodule revs, so a
// rev move (either side) refetches while an untouched entry stays "same".
function crateStampWant(c: Crate): string {
  if (c.git === undefined) return `${c.sha256}\n`;
  const lines = [
    c.git.rev,
    ...c.git.submodules.map((s) => `${s.path}=${s.rev}`),
    ...c.git.workspaceDeps.map((d) => `dep:${d.name}=${d.spec}`),
  ];

  return `${lines.join("\n")}\n`;
}

// Git-source crate vendoring: shallow-clone the crate repo at git-rev, init
// submodules, move pinned submodule overrides to their revs, then copy
// git-subdir (minus .git entries) into vendor/<dir> so the layout matches a
// tarball extraction and the declared patches apply unchanged. The override
// checkout runs under the LF config, so overridden C++ bytes match tarball LF
// the same way ensureRepo checkouts do. Dry-run is network- and
// mutation-free (stamp comparison only).
function ensureCrateGit(c: Crate, dryRun: boolean): string {
  const spec = c.git;
  if (spec === undefined) fail(`crate ${c.name}: no git source`);
  const dir = join(ROOT, VENDOR_DIR, c.dir);
  const stamp = crateStampFile(c);
  const want = crateStampWant(c);
  if (existsSync(stamp) && readFileSync(stamp, "utf8") === want) return "same";
  if (dryRun) return "would-fetch";

  const tmp = join(ROOT, VENDOR_DIR, `.${c.name}-git.tmp`);
  const drop = (why: string): never => {
    rmSync(tmp, { recursive: true, force: true });
    fail(why);
  };

  rmSync(tmp, { recursive: true, force: true });
  mkdirSync(tmp, { recursive: true });
  let r = gitLf(tmp, ["init", "-q", "-b", "main"]);
  if (r.rc !== 0) drop(`cannot init ${c.name} git checkout: ${r.err || r.out}`);
  r = git(tmp, ["remote", "add", "origin", spec.url]);
  if (r.rc !== 0) drop(`cannot set origin for ${c.name}: ${r.err || r.out}`);
  r = gitLf(tmp, ["fetch", "--depth", "1", "origin", spec.rev]);
  if (r.rc !== 0) {
    drop(`cannot fetch ${spec.url}@${spec.rev.slice(0, 12)} (network?): ${r.err || r.out}`);
  }

  r = gitLf(tmp, ["checkout", "-q", spec.rev]);
  if (r.rc !== 0) drop(`cannot check out ${spec.rev} for ${c.name}: ${r.err || r.out}`);
  r = gitLf(tmp, ["submodule", "update", "--init", "--depth", "1"]);
  if (r.rc !== 0) drop(`cannot init submodules for ${c.name}: ${r.err || r.out}`);
  for (const s of spec.submodules) {
    const sub = join(tmp, s.path);
    if (!existsSync(sub)) drop(`crate ${c.name}: submodule path missing after update: ${s.path}`);
    r = gitLf(sub, ["fetch", "--depth", "1", "origin", s.rev]);
    if (r.rc !== 0) {
      drop(`cannot fetch ${s.path}@${s.rev.slice(0, 12)} (network?): ${r.err || r.out}`);
    }

    r = gitLf(sub, ["checkout", "-q", s.rev]);
    if (r.rc !== 0) drop(`cannot check out ${s.rev} in ${s.path}: ${r.err || r.out}`);
  }

  const src = join(tmp, spec.subdir);
  if (!existsSync(join(src, "Cargo.toml"))) {
    drop(`git crate ${c.name} has no ${spec.subdir}/Cargo.toml at ${spec.rev.slice(0, 12)}`);
  }

  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  try {
    cpSync(src, dir, {
      recursive: true,
      filter: (p) => !p.split(sep).includes(".git"),
    });
  } catch (error) {
    drop(
      `cannot copy ${spec.subdir} into ${c.dir}: ${
        error instanceof Error ? error.message : String(error)
      }`,
    );
  }

  // Standalone checkout: resolve `name = { workspace = true, ... }` deps from
  // the manifest mapping (a tarball ships them pre-resolved by cargo package).
  // Any unlisted survivor fails loudly so the next rev bump re-checks the map.
  const manifestFile = join(dir, "Cargo.toml");
  let manifestText = readFileSync(manifestFile, "utf8");
  for (const d of spec.workspaceDeps) {
    const pattern = new RegExp(
      `^([ \t]*${d.name}[ \t]*=[ \t]*\\{[^}]*?)workspace[ \t]*=[ \t]*true([ \t]*,[ \t]*|([ \t]*\\}))`,
      "m",
    );

    const replaced = manifestText.replace(pattern, `$1version = "${d.spec}"$2`);
    if (replaced === manifestText) {
      drop(`crate ${c.name}: workspace dep ${d.name} not found in ${spec.subdir}/Cargo.toml`);
    }

    manifestText = replaced;
  }

  if (manifestText.includes("workspace = true")) {
    drop(`crate ${c.name}: unmapped workspace deps remain; extend git-workspace-deps`);
  }

  writeFileSync(manifestFile, manifestText);
  rmSync(tmp, { recursive: true, force: true });
  writeFileSync(stamp, want);
  return "created";
}

function ensureCrate(c: Crate, dryRun: boolean): string {
  if (c.git !== undefined) return ensureCrateGit(c, dryRun);
  const dir = join(ROOT, VENDOR_DIR, c.dir);
  const stamp = crateStampFile(c);
  if (existsSync(stamp) && readFileSync(stamp, "utf8") === crateStampWant(c)) return "same";

  if (dryRun) return "would-fetch";
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const tmp = join(ROOT, VENDOR_DIR, `.${c.name}-${c.version}.crate.tmp`);
  const download = Bun.spawnSync(["curl", "-fsSL", crateUrl(c), "-o", tmp], {
    cwd: ROOT,
    env: BASE_ENV,
    stdout: "pipe",
    stderr: "pipe",
  });

  if (download.exitCode !== 0) {
    rmSync(tmp, { force: true });
    fail(
      `cannot download ${crateUrl(c)} (network?): ${
        new TextDecoder().decode(download.stderr).trim()
      }`,
    );
  }

  const hasher = new Bun.CryptoHasher("sha256");
  hasher.update(readFileSync(tmp));
  const digest = hasher.digest("hex");
  if (digest !== c.sha256) {
    rmSync(tmp, { force: true });
    fail(`${c.name}-${c.version}.crate checksum mismatch: got ${digest}, want ${c.sha256}`);
  }

  const extract = join(ROOT, VENDOR_DIR, `.${c.name}-extract`);
  rmSync(extract, { recursive: true, force: true });
  mkdirSync(extract, { recursive: true });
  const untar = Bun.spawnSync(["tar", "-xzf", tmp, "-C", extract], {
    cwd: ROOT,
    env: BASE_ENV,
    stdout: "pipe",
    stderr: "pipe",
  });

  if (untar.exitCode !== 0) {
    fail(
      `cannot extract ${c.name}-${c.version}.crate: ${
        new TextDecoder().decode(untar.stderr).trim()
      }`,
    );
  }

  const inner = join(extract, `${c.name}-${c.version}`);
  if (!existsSync(join(inner, "Cargo.toml"))) {
    fail(`tarball ${c.name}-${c.version}.crate has no ${c.name}-${c.version}/Cargo.toml`);
  }

  rmSync(dir, { recursive: true, force: true });
  renameSync(inner, dir);
  rmSync(extract, { recursive: true, force: true });
  rmSync(tmp, { force: true });
  writeFileSync(stamp, crateStampWant(c));
  return "created";
}

// Largest applied prefix of a crate's patch stack, scanned top-down for the
// same reason as the main stack's appliedPrefix(): a later patch landing on
// an earlier one's added lines shadows its reverse context, so a bottom-up
// "is it applied?" check misfires on overlapping stacks.
function crateAppliedPrefix(c: Crate): number {
  for (let i = c.patches.length - 1; i >= 0; i--) {
    const patch = c.patches[i];
    if (patch === undefined) continue;
    const file = patch.startsWith("/") ? patch : join(PATCHES_DIR, patch);
    if (applyPatch(file, ["--check", "--reverse"]).rc === 0) return i + 1;
  }

  return 0;
}

// Apply one crate's patch stack at the repo root (repo-root-relative
// headers, the diffusion-patch convention). Same semantics as the main
// stack: the largest reverse-applying prefix is already applied (skip); a
// forward check that fails is a loud refusal naming the patch — never a
// silent skip. A patch whose target tree has not landed yet (the nested
// audio.cpp checkout lands after the crate extraction) is deferred, not
// failed; the caller sweeps it after the nested repos land. Returns
// { applied, skipped, deferred } ("applied" = would-apply under --dry-run).
function applyCratePatches(
  c: Crate,
  dryRun: boolean,
  willFetch = false,
): { applied: number; skipped: number; deferred: string[]; } {
  let applied = 0;
  let skipped = 0;
  const deferred: string[] = [];
  // A crate that would be fetched has no extracted tree yet, so its
  // patches are pending by definition (nothing to reverse-check).
  const prefix = willFetch ? 0 : crateAppliedPrefix(c);
  for (const [index, patch] of c.patches.entries()) {
    const file = patch.startsWith("/") ? patch : join(PATCHES_DIR, patch);
    if (!existsSync(file.startsWith("/") ? file : join(ROOT, file))) {
      fail(`declared patch file not found: ${file}`);
    }

    if (!patchTargetsExist(file)) {
      deferred.push(file);
      if (dryRun) console.log(`${NODE}: would defer: ${file}`);
      continue;
    }

    if (willFetch) {
      // Fresh extraction: nothing is applied yet, so no probe is needed.
      if (dryRun) {
        console.log(`${NODE}: would apply: ${file}`);
      } else {
        const result = applyPatch(file, []);
        if (result.rc !== 0) {
          fail(`patch failed to apply: ${file}: ${result.err || result.out}`);
        }
      }

      applied++;
      continue;
    }

    const plan = planCratePatch(
      () => applyPatch(file, ["--check", "--reverse"]),
      () => applyPatch(file, ["--check"]),
      true,
      index < prefix,
    );

    if (plan.action === "defer") {
      deferred.push(file);
      if (dryRun) console.log(`${NODE}: would defer: ${file}`);
      continue;
    }

    if (plan.action === "skip") {
      if (dryRun) console.log(`${NODE}: already applied: ${file}`);
      skipped++;
      continue;
    }

    if (dryRun) {
      console.log(`${NODE}: would apply: ${file}`);
      applied++;
      continue;
    }

    const result = applyPatch(file, []);
    if (result.rc !== 0) {
      fail(`patch failed to apply: ${file}: ${result.err || result.out}`);
    }

    applied++;
  }

  return { applied, skipped, deferred };
}

const { dryRun } = runCli(
  object({ command: argument(choice(["sync"])), dryRun: dryRunFlag() }),
  { programName: "bun scripts/vendor-patches.ts", errorExitCode: 2 },
);

const manifestPath = join(ROOT, MANIFEST_NAME);
if (!existsSync(manifestPath)) fail(`manifest not found: ${MANIFEST_NAME}`);
let manifest: Manifest;
try {
  manifest = parseManifest(readFileSync(manifestPath, "utf8"));
} catch (error) {
  fail(error instanceof Error ? error.message : String(error));
}

acquireVendorSyncLock(ROOT);

// Entries are relative to vendor_patches/; an absolute path is used literally.
const files = manifest.patches.map((n) => (n.startsWith("/") ? n : join(PATCHES_DIR, n)));
const missing = files.find((f) => !existsSync(f.startsWith("/") ? f : join(ROOT, f)));
if (missing !== undefined) fail(`declared patch file not found: ${missing}`);
const crates = manifest.crate;

const repos: Repo[] = [
  { dir: join(VENDOR_DIR, TOP_NAME), url: manifest.url, rev: manifest.rev, prune: [], top: true },
  ...manifest.nested.map((n) => ({
    dir: join(VENDOR_DIR, n.path),
    url: n.url,
    rev: n.rev,
    prune: n.prune,
    top: false,
  })),
];

const cratePatchFiles = crates.flatMap((c) =>
  c.patches.map((n) => (n.startsWith("/") ? n : join(PATCHES_DIR, n)))
);

const allowed = new Set([...files, ...cratePatchFiles].flatMap(patchTouched));

if (dryRun) {
  let changes = 0;
  for (const repo of repos) {
    const dir = join(ROOT, repo.dir);
    if (!existsSync(join(dir, ".git"))) {
      console.log(`${NODE}: would fetch ${repo.url}@${repo.rev} (+${repo.prune.length} prune)`);
      changes++;
      continue;
    }

    const head = git(dir, ["rev-parse", "HEAD"]);
    if (head.rc !== 0 || head.out === "") {
      fail(`${repo.dir}: no HEAD; rm -rf ${VENDOR_DIR}/ + sync to recover`);
    }

    if (head.out !== repo.rev) {
      console.log(
        `${NODE}: would move ${repo.dir} ${head.out.slice(0, 12)}..${repo.rev.slice(0, 12)}`,
      );

      changes++;
      continue;
    }

    const refusal = dirtRefusal(repo, allowed);
    if (refusal !== null) fail(refusal);
  }

  if (!existsSync(join(ROOT, repos[0]?.dir ?? "", ".git"))) {
    console.log(`${NODE}: would apply ${files.length} patch(es) after fetch`);
    process.exit(1);
  }

  const done = appliedPrefix();
  let pending = 0;
  for (const [i, file] of files.entries()) {
    if (i < done) {
      console.log(`${NODE}: already applied: ${file}`);
    } else if (applyPatch(file, ["--check"]).rc === 0) {
      console.log(`${NODE}: would apply: ${file}`);
      pending++;
    } else {
      fail(
        `patch does not apply (and is not applied): ${file}; rm -rf ${VENDOR_DIR}/ + sync, then report`,
      );
    }
  }
  // Crate accounting (a crate needing a fetch is a change; converged
  // crates still report pending patches).
  for (const c of crates) {
    const wouldFetch = ensureCrate(c, true) === "would-fetch";
    if (wouldFetch) {
      console.log(
        `${NODE}: would fetch crate ${c.name}-${c.version} (+${c.patches.length} patch)`,
      );

      changes++;
    }

    const outcome = applyCratePatches(c, true, wouldFetch);
    pending += outcome.applied + outcome.deferred.length;
  }

  if (changes > 0 || pending > 0) {
    console.log(`${NODE}: dry-run: sync would change the tree`);
    process.exit(1);
  }

  if (glslcLimiterStale()) {
    console.log(`${NODE}: would-stage glslc limiter at ${GLSLC_LIMITER_DIR}/glslc`);
  }

  console.log(`${NODE}: dry-run: tree is converged`);
  process.exit(0);
}

// crates.io tarball vendoring ([[vendor.crate]]): fetch + extract + patch
// stack BEFORE the repo landing. ensureCrate's fresh fetch REPLACES its
// extraction dir (`rmSync` + re-extract), so a nested repo already landed
// inside that dir (audio-cpp-sys carries the pinned audio.cpp checkout at
// `<dir>/audio.cpp`) would be wiped by a later crate pass — crates first,
// then nested repos land into the settled extraction. A diffusion rev move
// that fails loudly after crate extraction leaves only converged/scratch
// state behind; a re-run converges everything.
const deferredPatches: string[] = [];
for (const c of crates) {
  const state = ensureCrate(c, false);
  if (state === "created") {
    console.log(`${NODE}: fetched crate ${c.name}-${c.version} -> ${c.dir}`);
  }

  const outcome = applyCratePatches(c, false);
  deferredPatches.push(...outcome.deferred);
  if (outcome.applied > 0 || outcome.skipped > 0) {
    console.log(
      `${NODE}: ${c.dir}: patches already applied (${outcome.skipped}), applied now (${outcome.applied})`,
    );
  }
}

for (const repo of repos) {
  const state = ensureRepo(repo, false);
  const dir = join(ROOT, repo.dir);
  if (state === "moved") {
    const refusal = dirtRefusal(repo, allowed);
    if (refusal !== null) {
      const at = git(dir, ["rev-parse", "HEAD"]).out.slice(0, 12);
      fail(
        `${repo.dir} at ${at} has local changes; move to ${
          repo.rev.slice(0, 12)
        } refused: ${refusal}`,
      );
    }

    const result = gitLf(dir, ["fetch", "--depth", "1", "origin", repo.rev]);
    if (result.rc !== 0) {
      fail(
        `cannot fetch ${repo.url}@${repo.rev.slice(0, 12)} (network?): ${result.err || result.out}`,
      );
    }

    const checkout = gitLf(dir, ["checkout", "-q", repo.rev]);
    if (checkout.rc !== 0) {
      fail(`cannot check out ${repo.rev} in ${repo.dir}: ${checkout.err || checkout.out}`);
    }

    pruneRepo(repo);
    console.log(`${NODE}: moved ${repo.dir} to ${repo.rev.slice(0, 12)}`);
  } else if (state === "created") {
    console.log(`${NODE}: fetched ${repo.dir} @ ${repo.rev.slice(0, 12)}`);
  }
}

// Prune every run (idempotent): a restored pruned dir must not linger.
for (const repo of repos) pruneRepo(repo);

// Deferred sweep: crate patches whose target tree lands with the nested
// repos (after the crate extraction; see applyCratePatches). Every target
// exists by now; a patch the tree already carries (a prior run converged
// past an interrupted first run) skips, anything else applies in manifest
// order.
let deferredApplied = 0;
for (const file of deferredPatches) {
  if (!patchTargetsExist(file)) {
    fail(`deferred patch target still missing after the nested repos landed: ${file}`);
  }

  const plan = planCratePatch(
    () => applyPatch(file, ["--check", "--reverse"]),
    () => applyPatch(file, ["--check"]),
    true,
    false,
  );

  if (plan.action === "skip") {
    console.log(`${NODE}: already applied (deferred): ${file}`);
    continue;
  }

  const result = applyPatch(file, []);
  if (result.rc !== 0) {
    fail(`patch failed to apply: ${file}: ${result.err || result.out}`);
  }

  console.log(`${NODE}: applied deferred: ${file}`);
  deferredApplied++;
}

for (const repo of repos) {
  const refusal = dirtRefusal(repo, allowed);
  if (refusal !== null) fail(refusal);
}

// Largest applied prefix, scanned top-down: an earlier patch's reverse
// context is shadowed once a later patch touches the same file, so a
// bottom-up "is it applied?" check misfires on overlapping stacks.
// Stacks land in order, so a reverse-applying patch implies its predecessors.
function appliedPrefix(): number {
  for (let i = files.length - 1; i >= 0; i--) {
    const file = files[i];
    if (file !== undefined && applyPatch(file, ["--check", "--reverse"]).rc === 0) {
      return i + 1;
    }
  }

  return 0;
}

const appliedThisRun: string[] = [];
const skipped = appliedPrefix();
for (const file of files.slice(skipped)) {
  const check = applyPatch(file, ["--check"]);
  if (check.rc !== 0) {
    for (const done of [...appliedThisRun].reverse()) {
      applyPatch(done, ["--reverse"]);
    }

    fail(`patch failed to apply: ${file}: ${check.err || check.out}; stack reverted`);
  }

  const result = applyPatch(file, []);
  if (result.rc !== 0) {
    for (const done of [...appliedThisRun].reverse()) {
      applyPatch(done, ["--reverse"]);
    }

    fail(`patch failed to apply: ${file}: ${result.err || result.out}; stack reverted`);
  }

  appliedThisRun.push(file);
}

// -- glslc limiter ------------------------------------------------------------
// ggml's Vulkan backend runs one vulkan-shaders-gen process per .comp source
// and each of those up to min(16, nproc) glslc children; a default-feature
// build drives three ggml trees at once, which OOMs the host (AGENTS.md
// "Vulkan shader builds"). .cargo/config.toml points CMAKE_PROGRAM_PATH at the
// staged copy, so every tree -- including whisper-rs-sys from the registry,
// which no patch reaches -- resolves glslc to the limiter when the build dir
// is first configured. Staged, not tracked, and Linux only: CMake's
// find_program also accepts an extension-less file on Windows, where the
// POSIX shim cannot run.
// Read-only: true when the staged copy is missing or differs from the source.
function glslcLimiterStale(): boolean {
  if (process.platform !== "linux") return false;
  const target = join(ROOT, GLSLC_LIMITER_DIR, "glslc");
  if (!existsSync(target)) return true;
  return !readFileSync(target).equals(readFileSync(join(ROOT, GLSLC_LIMITER_SRC)));
}

function stageGlslcLimiter(): void {
  if (!glslcLimiterStale()) return;
  const dir = join(ROOT, GLSLC_LIMITER_DIR);
  const target = join(dir, "glslc");
  try {
    const source = readFileSync(join(ROOT, GLSLC_LIMITER_SRC));
    const staging = `${target}.${process.pid}.tmp`;
    mkdirSync(dir, { recursive: true });
    writeFileSync(staging, source);
    chmodSync(staging, 0o755);
    renameSync(staging, target);
    console.log(`${NODE}: staged glslc limiter at ${GLSLC_LIMITER_DIR}/glslc`);
  } catch (error) {
    fail(
      `cannot stage the glslc limiter: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
}

stageGlslcLimiter();

console.log(
  `${NODE}: patches already applied (${skipped}), applied now (${appliedThisRun.length}), deferred now (${deferredApplied}), total ${files.length}`,
);
