import { expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  applyPatchBytes,
  type GitApply,
  type GitResult,
  patchCandidates,
} from "./vendor-patch-bytes";

// Regression for the patch step of scripts/vendor-patches.ts: the raw patch
// bytes go to `git apply` first and a copy with the other line ending is only
// the fallback. `1200-audio-cpp-sys-lib-source-selector.patch` is stored with CRLF
// because its target (the crates.io audio-cpp-sys tarball) ships CRLF sources;
// normalizing every CR-bearing patch made each fresh `sync` fail at
// `build.rs:8`. The mirror case (audio-cpp-sys 0.9.0's `build.rs` ships CRLF
// while the 1220/1230 patches are LF) falls back to a CRLF-normalized copy.
// Each case owns a throwaway git repo under `.tmp/`; no network, no vendor tree.

const SCRATCH = join(import.meta.dir, "..", ".tmp");
const TARGET = "vendor/crate/build.rs";

// One hunk in the shape of the audio-cpp-sys patch: three context lines, a
// line removed and re-added verbatim, two added lines, three context lines.
const PATCH_LINES = [
  "--- a/vendor/crate/build.rs",
  "+++ b/vendor/crate/build.rs",
  "@@ -8,7 +8,9 @@",
  " use std::path::{Path, PathBuf};",
  " ",
  " use cmake::Config;",
  "-use glob::glob;",
  "+use glob::glob;",
  "+use serde_json::Value;",
  "+use std::process::Command;",
  " ",
  " /// `prebuilt` feature: the lines below stay untouched.",
  " #[cfg(feature = \"prebuilt\")]",
];
const TARGET_LINES = [
  ...Array.from({ length: 7 }, (_, i) => `// filler ${i + 1}`),
  "use std::path::{Path, PathBuf};",
  "",
  "use cmake::Config;",
  "use glob::glob;",
  "",
  "/// `prebuilt` feature: the lines below stay untouched.",
  "#[cfg(feature = \"prebuilt\")]",
];
const PATCHED_LINES = [
  ...TARGET_LINES.slice(0, 11),
  "use serde_json::Value;",
  "use std::process::Command;",
  ...TARGET_LINES.slice(11),
];
// The audio-cpp-sys shape (CRLF patch, CRLF target) and the Windows checkout
// shape (CRLF patch, LF target).
const TARGET_CRLF = withEol(TARGET_LINES, "\r\n");
const TARGET_LF = withEol(TARGET_LINES, "\n");
const PATCH_CRLF = withEol(PATCH_LINES, "\r\n");
const PATCH_LF = withEol(PATCH_LINES, "\n");
const PATCHED_CRLF = withEol(PATCHED_LINES, "\r\n");
const PATCHED_LF = withEol(PATCHED_LINES, "\n");

/** The same lines terminated with `eol`, including after the last one. */
function withEol(lines: string[], eol: "\n" | "\r\n"): Buffer {
  return Buffer.from(lines.map((line) => `${line}${eol}`).join(""));
}

/** Real `git apply <flags>` in `root`, recording every patch it was handed. */
type RecordingApply = GitApply & { attempts: Buffer[]; };

function gitApply(root: string, flags: string[] = []): RecordingApply {
  const attempts: Buffer[] = [];
  const apply = (patch: Buffer): GitResult => {
    attempts.push(patch);
    const proc = spawnSync("git", ["-c", "core.autocrlf=false", "apply", ...flags, "-"], {
      cwd: root,
      input: patch,
      encoding: "buffer",
    });
    return {
      rc: proc.status ?? 1,
      out: proc.stdout.toString("utf8").trim(),
      err: proc.stderr.toString("utf8").trim(),
    };
  };
  return Object.assign(apply, { attempts });
}

interface Fixture {
  target: string;
  /** Forward apply. */
  apply: RecordingApply;
  /** The already-applied probe the sync script runs before applying. */
  probe: RecordingApply;
}

function withFixture(target: Buffer, run: (fixture: Fixture) => void): void {
  mkdirSync(SCRATCH, { recursive: true });
  const root = mkdtempSync(join(SCRATCH, "honkbox-vendor-patch-"));
  try {
    // A repo of its own, so `git apply` never resolves to the enclosing checkout.
    spawnSync("git", ["init", "-q"], { cwd: root });
    mkdirSync(join(root, "vendor", "crate"), { recursive: true });
    const targetPath = join(root, TARGET);
    writeFileSync(targetPath, target);
    run({
      target: targetPath,
      apply: gitApply(root),
      probe: gitApply(root, ["--check", "--reverse"]),
    });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test("raw plus the opposite-ending copy: LF-only bytes gain a CRLF twin, CR-bearing an LF one", () => {
  const plain = Buffer.from("a\nb\n");
  const carriage = Buffer.from("a\r\nb\r\n");
  const lfOnly = patchCandidates(plain);
  expect(lfOnly).toEqual({ raw: plain, crlf: carriage });
  expect(lfOnly.lf).toBeUndefined();

  const crBearing = patchCandidates(carriage);
  expect(crBearing).toEqual({ raw: carriage, lf: plain });
  expect(crBearing.crlf).toBeUndefined();
});

test("CRLF patch on CRLF target bytes applies byte-exact and probes as applied", () => {
  withFixture(TARGET_CRLF, ({ target, apply, probe }) => {
    expect(applyPatchBytes(apply, PATCH_CRLF).rc).toBe(0);
    // Every line keeps CRLF, the two added lines included.
    expect(readFileSync(target).equals(PATCHED_CRLF)).toBe(true);
    // The raw bytes matched, so the fallback was never tried.
    expect(apply.attempts).toEqual([PATCH_CRLF]);
    expect(applyPatchBytes(probe, PATCH_CRLF).rc).toBe(0);
    expect(probe.attempts).toEqual([PATCH_CRLF]);
  });
});

test("CR-bearing patch on an LF target falls back to the LF-normalized copy", () => {
  withFixture(TARGET_LF, ({ target, apply, probe }) => {
    expect(applyPatchBytes(apply, PATCH_CRLF).rc).toBe(0);
    expect(readFileSync(target).equals(PATCHED_LF)).toBe(true);
    expect(apply.attempts).toEqual([PATCH_CRLF, PATCH_LF]);
    // The already-applied probe makes the same choice.
    expect(applyPatchBytes(probe, PATCH_CRLF).rc).toBe(0);
    expect(probe.attempts).toEqual([PATCH_CRLF, PATCH_LF]);
  });
});

test("both candidates refused: raw error, one fallback note, target untouched", () => {
  const other = withEol(
    TARGET_LINES.map((line, i) => (i === 10 ? "use other::glob;" : line)),
    "\r\n",
  );
  withFixture(other, ({ target, apply }) => {
    const result = applyPatchBytes(apply, PATCH_CRLF);
    expect(result.rc).not.toBe(0);
    // git's two error lines for the raw bytes, then exactly one note.
    expect(result.err.split("\n")).toHaveLength(3);
    expect(result.err).toContain("patch does not apply");
    expect(result.err.split("\n").at(-1)).toContain("LF-normalized");
    expect(readFileSync(target).equals(other)).toBe(true);
    expect(apply.attempts).toEqual([PATCH_CRLF, PATCH_LF]);
  });
});

test("LF patch on a CRLF target falls back to the CRLF-normalized copy", () => {
  withFixture(TARGET_CRLF, ({ target, apply, probe }) => {
    expect(applyPatchBytes(apply, PATCH_LF).rc).toBe(0);
    expect(readFileSync(target).equals(PATCHED_CRLF)).toBe(true);
    expect(apply.attempts).toEqual([PATCH_LF, PATCH_CRLF]);
    // The already-applied probe makes the same choice.
    expect(applyPatchBytes(probe, PATCH_LF).rc).toBe(0);
    expect(probe.attempts).toEqual([PATCH_LF, PATCH_CRLF]);
  });
});
