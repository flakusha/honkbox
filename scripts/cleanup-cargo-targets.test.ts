import { describe, expect, test } from "bun:test";
import { IN_USE_EXES, pathInsideDir, snapshotFrom, targetDirInUse } from "./cleanup-cargo-targets";

function proc(exe: string, args: string[], cwd: string | null = null) {
  return { exe, args, cwd };
}

describe("IN_USE_EXES", () => {
  test("cargo and rustc remain allowlisted", () => {
    expect(IN_USE_EXES["cargo"]).toBe(true);
    expect(IN_USE_EXES["rustc"]).toBe(true);
  });

  test("every widened build-chain tool is allowlisted", () => {
    for (
      const exe of [
        "sccache",
        "cmake",
        "ninja",
        "make",
        "glslc",
        "clang",
        "clang++",
        "gcc",
        "g++",
        "cc1",
        "cc1plus",
        "ld",
        "cpp",
        "rust-lld",
      ]
    ) {
      expect(IN_USE_EXES[exe]).toBe(true);
    }
  });

  test("unrelated executables are not allowlisted", () => {
    expect(IN_USE_EXES["bun"]).toBeUndefined();
    expect(IN_USE_EXES["vim"]).toBeUndefined();
  });
});

describe("pathInsideDir", () => {
  test("the dir itself is inside", () => {
    expect(pathInsideDir("/x/cargo-ab", "/x/cargo-ab")).toBe(true);
  });

  test("a child path is inside via path boundary, not startsWith", () => {
    expect(pathInsideDir("/x/cargo-ab", "/x/cargo-ab/debug")).toBe(true);
  });

  test("a sibling sharing a string prefix is NOT inside", () => {
    expect(pathInsideDir("/x/cargo-ab", "/x/cargo-a")).toBe(false);
    expect(pathInsideDir("/x/cargo-ab", "/x/cargo-ab-other")).toBe(false);
  });

  test("outside and null paths are not inside", () => {
    expect(pathInsideDir("/x/cargo-ab", "/y/cargo-ab")).toBe(false);
    expect(pathInsideDir("/x/cargo-ab", null)).toBe(false);
  });
});

describe("targetDirInUse", () => {
  const dir = "/tmp/honkbox/cargo";

  test("cargo and rustc command lines still count", () => {
    expect(targetDirInUse(dir, [proc("cargo", ["build", "--target-dir", dir])])).toBe(true);
    expect(targetDirInUse(dir, [proc("rustc", ["--out-dir", dir, "lib.rs"])])).toBe(true);
  });

  test("each widened build-chain tool counts when its cmdline mentions the dir", () => {
    for (const exe of ["sccache", "cmake", "ninja", "glslc", "cc1plus", "rust-lld"]) {
      expect(targetDirInUse(dir, [proc(exe, ["-o", `${dir}/debug/foo.o`])])).toBe(true);
    }
  });

  test("a process whose cwd lies inside the dir counts, exe notwithstanding", () => {
    expect(targetDirInUse(dir, [proc("bun", ["test"], `${dir}/debug`)])).toBe(true);
    expect(targetDirInUse(dir, [proc("bash", [], dir)])).toBe(true);
  });

  test("allowlisted exe without the dir on its cmdline does not count", () => {
    expect(targetDirInUse(dir, [proc("cargo", ["build"])])).toBe(false);
  });

  test("cwd elsewhere and unknown exe do not count", () => {
    expect(targetDirInUse(dir, [proc("bun", ["test"], "/home/flak")])).toBe(false);
    expect(targetDirInUse(dir, [proc("cargo", ["build"], "/tmp/other")])).toBe(false);
  });

  test("empty process list is not in use", () => {
    expect(targetDirInUse(dir, [])).toBe(false);
  });
});

describe("snapshotFrom", () => {
  test("splits NUL-separated cmdline and derives the exe basename", () => {
    expect(snapshotFrom("/usr/bin/cargo\0build\0--target-dir\0/x\0", "/x")).toEqual({
      exe: "cargo",
      args: ["/usr/bin/cargo", "build", "--target-dir", "/x"],
      cwd: "/x",
    });
  });

  test("an unreadable (null) cwd still yields a usable snapshot", () => {
    const snap = snapshotFrom("/usr/bin/cargo\0build\0--target-dir\0/tmp/honkbox/cargo\0", null);
    expect(snap.cwd).toBeNull();
    expect(targetDirInUse("/tmp/honkbox/cargo", [snap])).toBe(true);
  });

  test("an empty cmdline yields an empty exe", () => {
    expect(snapshotFrom("", null)).toEqual({ exe: "", args: [], cwd: null });
  });
});
