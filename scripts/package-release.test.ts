// Release packaging tests: fake binaries in a scratch dir, the repo's own
// license files, and the host tar. No cargo, no network, no real binary.
import { afterEach, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { archiveFormat, tarIsBsd, zipTool } from "./package-release";

const ROOT = join(import.meta.dir, "..");
const SCRIPT = join(ROOT, "scripts", "package-release.ts");
const WORK = join(ROOT, ".tmp", "package-release-test");
const temps: string[] = [];

interface Summary {
  archive: string;
  bytes: number;
  sha256: string;
  files: { path: string; bytes: number; }[];
}

interface RunResult {
  code: number;
  stdout: string;
  stderr: string;
}

function sandbox(): string {
  mkdirSync(WORK, { recursive: true });
  const dir = mkdtempSync(join(WORK, "run-"));
  temps.push(dir);

  return dir;
}

afterEach(() => {
  while (temps.length > 0) {
    const dir = temps.pop();
    if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
  }
});

async function runScript(args: string[], env: Record<string, string> = {}): Promise<RunResult> {
  const proc = Bun.spawn([process.execPath, SCRIPT, ...args], {
    stdout: "pipe",
    stderr: "pipe",
    env: { ...process.env, ...env },
  });
  const [stdout, stderr] = await Promise.all([
    Bun.readableStreamToText(proc.stdout),
    Bun.readableStreamToText(proc.stderr),
  ]);

  return { code: await proc.exited, stdout, stderr };
}

async function tarEntries(archive: string): Promise<string[]> {
  const proc = Bun.spawn(["tar", "-tzf", archive], { stdout: "pipe", stderr: "pipe" });
  const stdout = await Bun.readableStreamToText(proc.stdout);
  expect(await proc.exited).toBe(0);

  return stdout.split("\n").filter((line) => line.length > 0);
}

async function tarListing(archive: string): Promise<string[]> {
  const proc = Bun.spawn(["tar", "-tvf", archive], { stdout: "pipe", stderr: "pipe" });
  const stdout = await Bun.readableStreamToText(proc.stdout);
  expect(await proc.exited).toBe(0);

  return stdout.split("\n").filter((line) => line.length > 0);
}

function sha256(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function fakeBinary(dir: string): string {
  const binary = join(dir, "honkbox");
  writeFileSync(binary, "#!/bin/sh\necho fake honkbox\n");

  return binary;
}

test("SOURCE_DATE_EPOCH pins the archive metadata", async () => {
  const dir = sandbox();
  const binary = fakeBinary(dir);
  const args = ["--os", "linux", "--arch", "x86_64", "--version", "0.1.0", "--binary", binary];
  const epoch = { SOURCE_DATE_EPOCH: "1700000000" };
  const first = await runScript([...args, "--out", join(dir, "a")], epoch);
  const second = await runScript([...args, "--out", join(dir, "b")], epoch);
  expect(first.code).toBe(0);
  expect(second.code).toBe(0);
  const one = JSON.parse(first.stdout.trim()) as Summary;
  const two = JSON.parse(second.stdout.trim()) as Summary;
  expect(await tarListing(one.archive)).toEqual(await tarListing(two.archive));
  if (!await tarIsBsd()) expect(one.sha256).toBe(two.sha256);
});

test("os maps to the archive container format", () => {
  expect(archiveFormat("linux")).toBe("tar.gz");
  expect(archiveFormat("macos")).toBe("tar.gz");
  expect(archiveFormat("windows")).toBe("zip");
});

test("linux packages a tar.gz with the binary, license and notice", async () => {
  const dir = sandbox();
  const binary = fakeBinary(dir);
  const out = join(dir, "dist");
  const result = await runScript([
    "--os",
    "linux",
    "--arch",
    "x86_64",
    "--version",
    "0.1.0",
    "--binary",
    binary,
    "--out",
    out,
  ]);
  expect(result.stderr).toBe("");
  expect(result.code).toBe(0);
  expect(result.stdout.trim().split("\n")).toHaveLength(1);
  const summary = JSON.parse(result.stdout.trim()) as Summary;
  const archive = join(out, "honkbox-0.1.0-linux-x86_64.tar.gz");
  expect(summary.archive).toBe(archive);
  expect(existsSync(archive)).toBe(true);
  expect(summary.bytes).toBe(statSync(archive).size);
  expect(summary.sha256).toBe(sha256(archive));
  expect(readFileSync(`${archive}.sha256`, "utf8")).toBe(
    `${summary.sha256}  honkbox-0.1.0-linux-x86_64.tar.gz\n`,
  );
  const entries = await tarEntries(archive);
  expect(entries).toContain("honkbox-0.1.0-linux-x86_64/honkbox");
  expect(entries).toContain("honkbox-0.1.0-linux-x86_64/LICENSES/AGPL-3.0-or-later.txt");
  expect(entries).toContain("honkbox-0.1.0-linux-x86_64/NOTICE");
  expect(summary.files.map((file) => file.path)).toEqual([
    "LICENSES/AGPL-3.0-or-later.txt",
    "NOTICE",
    "honkbox",
  ]);
});

test("macos packages a tar.gz", async () => {
  const dir = sandbox();
  const binary = fakeBinary(dir);
  const out = join(dir, "dist");
  const result = await runScript([
    "--os",
    "macos",
    "--arch",
    "aarch64",
    "--version",
    "0.1.0",
    "--binary",
    binary,
    "--out",
    out,
  ]);
  expect(result.code).toBe(0);
  const archive = join(out, "honkbox-0.1.0-macos-aarch64.tar.gz");
  expect(existsSync(archive)).toBe(true);
  const entries = await tarEntries(archive);
  expect(entries).toContain("honkbox-0.1.0-macos-aarch64/honkbox");
});

test("a runtime shared library next to the binary is NOT packaged", async () => {
  const dir = sandbox();
  const binary = fakeBinary(dir);
  writeFileSync(join(dir, "libonnxruntime.so"), "fake onnx runtime\n");
  const out = join(dir, "dist");
  const result = await runScript([
    "--os",
    "linux",
    "--arch",
    "x86_64",
    "--version",
    "0.1.0",
    "--binary",
    binary,
    "--out",
    out,
  ]);
  expect(result.code).toBe(0);
  expect(result.stderr).toContain("onnxruntime.* next to the binary is not packaged");
  const entries = await tarEntries(join(out, "honkbox-0.1.0-linux-x86_64.tar.gz"));
  expect(entries.some((entry) => entry.includes("onnxruntime"))).toBe(false);
  const summary = JSON.parse(result.stdout.trim()) as Summary;
  expect(summary.files.some((file) => file.path.includes("onnxruntime"))).toBe(false);
});

test("a missing binary fails with a stderr message and no stdout", async () => {
  const dir = sandbox();
  const result = await runScript([
    "--os",
    "linux",
    "--arch",
    "x86_64",
    "--version",
    "0.1.0",
    "--binary",
    join(dir, "absent"),
    "--out",
    join(dir, "dist"),
  ]);
  expect(result.code).not.toBe(0);
  expect(result.stdout).toBe("");
  expect(result.stderr.trim().split("\n")).toHaveLength(1);
  expect(result.stderr).toContain("binary not found");
});

test("an unknown os is rejected", async () => {
  const dir = sandbox();
  const binary = fakeBinary(dir);
  const result = await runScript([
    "--os",
    "plan9",
    "--arch",
    "x86_64",
    "--version",
    "0.1.0",
    "--binary",
    binary,
    "--out",
    join(dir, "dist"),
  ]);
  expect(result.code).not.toBe(0);
  expect(result.stdout).toBe("");
  expect(result.stderr).toContain("unknown os");
});

const zipToolName = await zipTool();
if (zipToolName === null) {
  console.warn(
    "[skip] windows zip test: no zip-capable tool on this host (needs powershell, pwsh or bsdtar tar)",
  );
}

test.skipIf(zipToolName === null)("windows packages a zip with honkbox.exe", async () => {
  const dir = sandbox();
  const binary = fakeBinary(dir);
  const out = join(dir, "dist");
  const result = await runScript([
    "--os",
    "windows",
    "--arch",
    "x86_64",
    "--version",
    "0.1.0",
    "--binary",
    binary,
    "--out",
    out,
  ]);
  expect(result.code).toBe(0);
  const archive = join(out, "honkbox-0.1.0-windows-x86_64.zip");
  expect(existsSync(archive)).toBe(true);
  const summary = JSON.parse(result.stdout.trim()) as Summary;
  expect(summary.sha256).toBe(sha256(archive));
  expect(readFileSync(`${archive}.sha256`, "utf8")).toBe(
    `${summary.sha256}  honkbox-0.1.0-windows-x86_64.zip\n`,
  );
  const raw = readFileSync(archive).toString("latin1");
  expect(raw).toContain("honkbox-0.1.0-windows-x86_64/honkbox.exe");
});
