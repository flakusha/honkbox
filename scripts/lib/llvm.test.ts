import { describe, expect, test } from "bun:test";
import { libclangEnv, presetLibclangDir, probeLibclang, searchEntries } from "./llvm.ts";

describe("presetLibclangDir", () => {
  const exists = (p: string) => p.startsWith("/preset");

  test("a preset directory is honored verbatim", () => {
    expect(presetLibclangDir("/preset/llvm/lib", exists)).toBe("/preset/llvm/lib");
  });

  test("a preset libclang file yields its containing directory", () => {
    expect(presetLibclangDir("/preset/llvm/lib64/libclang.so", exists)).toBe("/preset/llvm/lib64");
    expect(presetLibclangDir("/preset/libclang.dylib", exists)).toBe("/preset");
  });

  test("missing or empty presets fall through", () => {
    expect(presetLibclangDir("/nope/lib", exists)).toBeUndefined();
    expect(presetLibclangDir(undefined, exists)).toBeUndefined();
    expect(presetLibclangDir("", exists)).toBeUndefined();
  });
});

describe("probeLibclang linux", () => {
  test("newest version wins; lib64 preferred over lib within a version", () => {
    const have: Record<string, true> = {
      "/usr/lib/llvm/20/lib64/libclang.so": true,
      "/usr/lib/llvm/23/lib/libclang.so": true,
      "/usr/lib/llvm/9/lib64/libclang.so": true,
    };
    const found = probeLibclang({
      platform: "linux",
      env: {},
      exists: (p) => p in have,
      readDir: (p) => (p === "/usr/lib/llvm" ? ["20", "23", "9"] : []),
    });
    // 23/lib beats 20/lib64: version order dominates subdir order.
    expect(found).toBe("/usr/lib/llvm/23/lib");
  });

  test("first base with a hit wins over later bases", () => {
    const have: Record<string, true> = {
      "/usr/local/lib/llvm/22/lib64/libclang.so": true,
      "/usr/lib64/llvm/19/lib64/libclang.so": true,
    };
    const found = probeLibclang({
      platform: "linux",
      env: {},
      exists: (p) => p in have,
      readDir: (
        p,
      ) => (p === "/usr/local/lib/llvm" ? ["22"] : p === "/usr/lib64/llvm" ? ["19"] : []),
    });
    expect(found).toBe("/usr/local/lib/llvm/22/lib64");
  });

  test("unversioned install under a base is found after versioned ones", () => {
    const have: Record<string, true> = { "/opt/llvm/lib/libclang.so": true };
    const found = probeLibclang({
      platform: "linux",
      env: {},
      exists: (p) => p in have,
      readDir: () => [],
    });
    expect(found).toBe("/opt/llvm/lib");
  });

  test("preset LIBCLANG_PATH beats discovery", () => {
    const have: Record<string, true> = {
      "/usr/lib/llvm/23/lib64/libclang.so": true,
      "/preset/lib": true,
    };
    const found = probeLibclang({
      platform: "linux",
      env: { LIBCLANG_PATH: "/preset/lib" },
      exists: (p) => p in have,
      readDir: () => ["23"],
    });
    expect(found).toBe("/preset/lib");
  });

  test("nothing found => undefined, env unchanged", () => {
    expect(probeLibclang({ platform: "linux", env: {}, exists: () => false, readDir: () => [] }))
      .toBeUndefined();
    const none = { exists: () => false, readDir: () => [] };
    expect(libclangEnv({}, none)).toEqual({});
    expect(libclangEnv({ FOO: "bar" }, none)).toEqual({ FOO: "bar" });
  });
});

describe("probeLibclang darwin/win32 enumeration (host-independent)", () => {
  test("darwin: homebrew first, then CLT; SDKROOT appended when set", () => {
    const home = searchEntries("darwin", {}).map((e) => e.base);
    expect(home[0]).toBe("/opt/homebrew/opt/llvm/lib");
    expect(home).toContain("/Library/Developer/CommandLineTools/usr/lib");
    expect(searchEntries("darwin", { SDKROOT: "/sdk" }).map((e) => e.base)).toContain(
      "/sdk/usr/lib",
    );
    const found = probeLibclang({
      platform: "darwin",
      env: {},
      exists: (p) => p === "/usr/local/opt/llvm/lib/libclang.dylib",
      readDir: () => [],
    });
    expect(found).toBe("/usr/local/opt/llvm/lib");
  });

  test("win32: Program Files bases, LOCALAPPDATA only when env present", () => {
    const plain = searchEntries("win32", {});
    expect(plain.map((e) => e.file)).toEqual(["libclang.dll", "libclang.dll"]);
    expect(plain[0]?.base).toBe("C:\\Program Files\\LLVM\\lib");
    const withLocal = searchEntries("win32", { LOCALAPPDATA: "C:\\Users\\x\\AppData\\Local" });
    expect(withLocal).toHaveLength(3);
    expect(withLocal[2]?.base).toContain("Programs");
    expect(withLocal[2]?.base.endsWith("LLVM/lib") || withLocal[2]?.base.endsWith("LLVM\\lib"))
      .toBe(true);
  });
});
