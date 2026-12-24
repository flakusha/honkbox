// Package a honkbox release binary into a distributable archive.
//
// Usage:
//   bun scripts/package-release.ts --os <linux|windows|macos> --arch <x86_64|aarch64>
//     --version <0.1.0> --binary <path-to-binary> --out <dir>
//
// The package holds the binary, the AGPL license text (LICENSES/) and NOTICE
// when present. The shipped feature sets do not include `ort`, so an
// onnxruntime.* file next to the binary is deliberately left out. linux/macos
// ship a .tar.gz,
// windows a .zip. Exactly one JSON summary line goes to stdout; every note and
// error goes to stderr.
import { createHash } from "node:crypto";
import {
  chmodSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";

import { tmpdir } from "node:os";
import { basename, delimiter, dirname, join, resolve } from "node:path";

const ROOT = join(import.meta.dir, "..");
const OSES = ["linux", "windows", "macos"] as const;
const ARCHES = ["x86_64", "aarch64"] as const;
const FLAGS = ["--os", "--arch", "--version", "--binary", "--out"] as const;

export type Os = (typeof OSES)[number];
export type Arch = (typeof ARCHES)[number];
export type Format = "tar.gz" | "zip";
export type Options = { os: Os; arch: Arch; version: string; binary: string; out: string; };
export type StagedFile = { path: string; bytes: number; };
export type Stage = { root: string; name: string; dir: string; files: StagedFile[]; };
export type ZipTool = { kind: "powershell" | "tar"; command: string; };
type RunResult = { code: number; stdout: string; stderr: string; };

/** Container format per target OS: windows ships a zip, the rest a tar.gz. */
export function archiveFormat(os: Os): Format {
  return os === "windows" ? "zip" : "tar.gz";
}

/** Parse the CLI surface; every flag is required, unknown flags are fatal. */
export function parseArgs(argv: string[]): Options {
  const values = new Map<string, string>();
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i] ?? "";
    if (!(FLAGS as readonly string[]).includes(flag)) throw new Error(`unknown option ${flag}`);
    const value = argv[i + 1];
    if (value === undefined || value.startsWith("--")) throw new Error(`${flag} needs a value`);
    values.set(flag, value);
    i++;
  }

  const os = values.get("--os") ?? "";
  const arch = values.get("--arch") ?? "";
  const version = values.get("--version") ?? "";
  const binary = values.get("--binary") ?? "";
  const out = values.get("--out") ?? "";
  if (os.length === 0) throw new Error("missing --os");
  if (arch.length === 0) throw new Error("missing --arch");
  if (version.length === 0) throw new Error("missing --version");
  if (binary.length === 0) throw new Error("missing --binary");
  if (out.length === 0) throw new Error("missing --out");
  if (!(OSES as readonly string[]).includes(os)) {
    throw new Error(`unknown os ${os} (expected ${OSES.join("|")})`);
  }

  if (!(ARCHES as readonly string[]).includes(arch)) {
    throw new Error(`unknown arch ${arch} (expected ${ARCHES.join("|")})`);
  }

  if (/[/\\]/.test(version)) throw new Error(`invalid --version ${version}`);

  return {
    os: os as Os,
    arch: arch as Arch,
    version,
    binary: resolve(binary),
    out: resolve(out),
  };
}

/** License texts that must ship with an AGPL binary: everything under LICENSES/. */
export function licenseFiles(): string[] {
  const dir = join(ROOT, "LICENSES");
  let entries: string[];
  try {
    entries = readdirSync(dir);
  } catch {
    throw new Error(`missing license directory: ${dir}`);
  }

  const files = entries.filter((name) => !name.startsWith(".")).sort()
    .map((name) => `LICENSES/${name}`);

  if (files.length === 0) throw new Error(`no license file in ${dir}`);
  const pkg = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8")) as { license?: string; };
  const id = pkg.license?.trim() ?? "";
  if (id.length > 0 && !id.includes(" ") && !files.includes(`LICENSES/${id}.txt`)) {
    throw new Error(`missing license file: LICENSES/${id}.txt`);
  }

  return files;
}

/** ONNX Runtime shared libraries the `ort` crate drops next to the binary. */
function isOnnxRuntimeLib(name: string): boolean {
  const lower = name.toLowerCase();
  if (!lower.includes("onnxruntime")) return false;

  return lower.includes(".dll") || lower.includes(".dylib") || lower.includes(".so");
}

/** Copy the payload into <root>/<name>/ and report every staged file. */
function stageFiles(options: Options, root: string): Stage {
  const name = `honkbox-${options.version}-${options.os}-${options.arch}`;
  const dir = join(root, name);
  mkdirSync(dir, { recursive: true });
  const files: StagedFile[] = [];
  const add = (source: string, relative: string, mode?: number): void => {
    const dest = join(dir, ...relative.split("/"));
    mkdirSync(dirname(dest), { recursive: true });
    copyFileSync(source, dest);
    if (mode !== undefined) chmodSync(dest, mode);
    files.push({ path: relative, bytes: statSync(dest).size });
  };

  add(options.binary, options.os === "windows" ? "honkbox.exe" : "honkbox", 0o755);
  for (const relative of licenseFiles()) add(join(ROOT, ...relative.split("/")), relative);
  const notice = join(ROOT, "NOTICE");
  if (existsSync(notice)) add(notice, "NOTICE");
  const libDir = dirname(options.binary);
  if (readdirSync(libDir).some(isOnnxRuntimeLib)) {
    console.error(
      "note: onnxruntime.* next to the binary is not packaged (shipped feature sets exclude ort)",
    );
  }

  files.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));

  return { root, name, dir, files };
}

async function run(command: string[]): Promise<RunResult> {
  try {
    const proc = Bun.spawn(command, { stdout: "pipe", stderr: "pipe" });
    const [stdout, stderr] = await Promise.all([
      Bun.readableStreamToText(proc.stdout),
      Bun.readableStreamToText(proc.stderr),
    ]);

    return { code: await proc.exited, stdout, stderr };
  } catch (err) {
    return { code: 127, stdout: "", stderr: err instanceof Error ? err.message : String(err) };
  }
}

/** True when the `tar` on PATH is bsdtar (macOS, Windows) rather than GNU tar. */
export async function tarIsBsd(): Promise<boolean> {
  const result = await run(["tar", "--version"]);

  return result.code === 0 && !result.stdout.includes("GNU tar");
}

function which(command: string): string | null {
  const dirs = (process.env.PATH ?? "").split(delimiter);
  const exts = process.platform === "win32" ? (process.env.PATHEXT ?? ".EXE").split(";") : [""];
  for (const dir of dirs) {
    for (const ext of exts) {
      const candidate = join(dir, command + ext);
      if (dir.length > 0 && existsSync(candidate)) return candidate;
    }
  }

  return null;
}

/** Tool that can build the windows .zip on this host, or null when there is none. */
export async function zipTool(): Promise<ZipTool | null> {
  for (const command of ["powershell", "pwsh"]) {
    const found = which(command);
    if (found !== null) return { kind: "powershell", command: found };
  }

  if (await tarIsBsd()) return { kind: "tar", command: "tar" };
  const bsdtar = which("bsdtar");
  if (bsdtar !== null) return { kind: "tar", command: bsdtar };

  return null;
}

function psQuote(value: string): string {
  return `'${value.replaceAll("'", "''")}'`;
}

/** Windows .zip: PowerShell Compress-Archive, else bsdtar's zip writer. */
async function makeZip(stage: Stage, archive: string): Promise<void> {
  const tool = await zipTool();
  if (tool === null) {
    throw new Error("no zip-capable tool found (need powershell, pwsh or bsdtar tar)");
  }

  if (tool.kind === "tar") {
    // bsdtar: -a picks the zip writer from the .zip extension.
    const result = await run([tool.command, "-a", "-cf", archive, "-C", stage.root, stage.name]);
    if (result.code !== 0) {
      throw new Error(`tar zip failed (exit ${result.code}): ${result.stderr}`);
    }

    return;
  }

  // Compress-Archive stamps the pinned source mtimes; zip byte-reproducibility
  // (entry ordering + compression headers) is unmeasured on windows runners.
  const command = `Compress-Archive -Path '${psQuote(stage.dir)}' `
    + `-DestinationPath '${psQuote(archive)}' -Force`;

  const result = await run([tool.command, "-NoProfile", "-NonInteractive", "-Command", command]);
  if (result.code !== 0) {
    throw new Error(`Compress-Archive failed (exit ${result.code}): ${result.stderr}`);
  }
}

function pinMtimes(stage: Stage, epoch: string): void {
  const seconds = Number(epoch);
  if (!Number.isFinite(seconds)) return;
  for (const file of stage.files) {
    utimesSync(join(stage.dir, ...file.path.split("/")), seconds, seconds);
  }
}

/** linux/macos .tar.gz; SOURCE_DATE_EPOCH pins mtime/owner where tar allows it. */
async function makeTarGz(stage: Stage, archive: string, epoch: string | undefined): Promise<void> {
  const flags = epoch === undefined || epoch.length === 0
    ? []
    : [`--mtime=@${epoch}`, "--sort=name", "--owner=0", "--group=0", "--numeric-owner"];

  const base = ["tar", "-czf", archive, "-C", stage.root, stage.name];
  let result = await run(flags.length > 0 ? ["tar", ...flags, ...base.slice(1)] : base);
  if (result.code !== 0 && flags.length > 0) {
    // bsdtar has no --mtime/--sort: pin the staged mtimes instead.
    pinMtimes(stage, epoch ?? "");
    console.error("note: tar rejected the reproducibility flags; staged mtimes pinned instead");
    result = await run(base);
  }

  if (result.code !== 0) throw new Error(`tar failed (exit ${result.code}): ${result.stderr}`);
}

async function sha256File(path: string): Promise<string> {
  const hash = createHash("sha256");
  const reader = Bun.file(path).stream().getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    hash.update(value);
  }

  return hash.digest("hex");
}

export async function main(argv: string[] = Bun.argv.slice(2)): Promise<void> {
  const options = parseArgs(argv);
  if (!existsSync(options.binary)) throw new Error(`binary not found: ${options.binary}`);
  mkdirSync(options.out, { recursive: true });
  const stageRoot = mkdtempSync(join(tmpdir(), "honkbox-release-"));
  try {
    const stage = stageFiles(options, stageRoot);
    const format = archiveFormat(options.os);
    const archive = join(options.out, `${stage.name}.${format}`);
    const epoch = process.env.SOURCE_DATE_EPOCH;
    if (epoch !== undefined && epoch.length > 0) pinMtimes(stage, epoch);

    if (format === "zip") {
      await makeZip(stage, archive);
    } else {
      await makeTarGz(stage, archive, epoch);
    }

    const sha256 = await sha256File(archive);
    writeFileSync(`${archive}.sha256`, `${sha256}  ${basename(archive)}\n`);
    const summary = { archive, bytes: statSync(archive).size, sha256, files: stage.files };
    console.log(JSON.stringify(summary));
  } finally {
    rmSync(stageRoot, { recursive: true, force: true });
  }
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    const message = err instanceof Error ? err.message : String(err);
    console.error(message.replace(/\s*\n\s*/g, " "));
    process.exit(1);
  });
}
