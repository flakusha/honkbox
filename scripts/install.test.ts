// Installer filesystem tests: temp dirs only, never touch the real HOME.
import { afterEach, expect, test } from "bun:test";
import {
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readlinkSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname, join } from "node:path";
import {
  defaultLayout,
  discoverOrtPrefix,
  installFiles,
  releaseBinary,
  uninstallFiles,
  withOrtLinkSource,
} from "./install";
import type { Layout } from "./install";
import { honkboxTmpRoot, tmpBucket } from "./lib/tmp-root";

const BIN = process.platform === "win32" ? "honkbox.exe" : "honkbox";
const temps: string[] = [];

function sandbox(): { root: string; source: string; layout: Layout; } {
  const root = mkdtempSync(join(tmpBucket("install-tests"), "honkbox-install-"));
  temps.push(root);
  const build = join(root, "build");
  mkdirSync(build, { recursive: true });
  const source = join(build, BIN);
  writeFileSync(source, "#!/bin/sh\n");
  const prefix = join(root, "share/honkbox");
  const bindir = join(root, "bin");
  return {
    root,
    source,
    layout: { prefix, bindir, binary: join(prefix, "bin", BIN), link: join(bindir, BIN) },
  };
}

afterEach(() => {
  for (const dir of temps.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("default layout honours XDG_DATA_HOME", () => {
  const env = { HOME: "/home/test", XDG_DATA_HOME: "/home/test/xdg" };
  const layout = defaultLayout(env);
  expect(layout.prefix).toBe(join("/home/test/xdg", "honkbox"));
  expect(layout.bindir).toBe(join("/home/test", ".local/bin"));
  expect(layout.link).toBe(join("/home/test/.local/bin", BIN));
  expect(defaultLayout({ HOME: "/home/test" }).prefix).toBe(
    join("/home/test/.local/share/honkbox"),
  );
});

test("release binary path honours CARGO_TARGET_DIR", () => {
  const custom = join(honkboxTmpRoot(), "honkbox-target");
  expect(releaseBinary("/repo", { CARGO_TARGET_DIR: custom })).toBe(
    join(custom, "release", BIN),
  );
  expect(releaseBinary("/repo", {})).toBe(join("/repo", "target", "release", BIN));
});

test("install copies the binary and links it into bindir", async () => {
  const { source, layout } = sandbox();
  installFiles(layout, source);
  expect(await Bun.file(layout.binary).text()).toBe("#!/bin/sh\n");
  expect(lstatSync(layout.binary).mode & 0o111).toBe(0o111);
  expect(readlinkSync(layout.link)).toBe(layout.binary);
});

test("dry run prints actions without touching disk", () => {
  const { source, layout } = sandbox();
  installFiles(layout, source, { dryRun: true });
  expect(existsSync(layout.binary)).toBe(false);
  expect(existsSync(layout.link)).toBe(false);
});

test("refuses to replace a foreign link without force", () => {
  const { root, source, layout } = sandbox();
  mkdirSync(layout.bindir, { recursive: true });
  symlinkSync(join(root, "elsewhere"), layout.link);
  expect(() => installFiles(layout, source)).toThrow(/refusing to replace/);
  installFiles(layout, source, { force: true });
  expect(readlinkSync(layout.link)).toBe(layout.binary);
});

test("uninstall removes only the link; purge removes the prefix, not state", () => {
  const { root, source, layout } = sandbox();
  installFiles(layout, source);
  const state = join(root, "state/honkbox");
  mkdirSync(state, { recursive: true });

  uninstallFiles(layout);
  expect(existsSync(layout.link)).toBe(false);
  expect(existsSync(layout.binary)).toBe(true);
  expect(existsSync(state)).toBe(true);

  uninstallFiles(layout, { purge: true });
  expect(existsSync(layout.prefix)).toBe(false);
  expect(existsSync(state)).toBe(true);
});

test("uninstall refuses a link pointing elsewhere", () => {
  const { root, layout } = sandbox();
  mkdirSync(layout.bindir, { recursive: true });
  const foreign = join(root, "other");
  symlinkSync(foreign, layout.link);
  expect(() => uninstallFiles(layout)).toThrow(/points elsewhere/);
  expect(readlinkSync(layout.link)).toBe(foreign);
});

function copyFallback(
  layout: Layout,
  source: string,
  warnings: string[] = [],
): void {
  installFiles(layout, source, {
    fallbackToCopy: true,
    link: () => {
      throw new Error("EPERM");
    },
    warn: (message) => {
      warnings.push(message);
    },
  });
}

test("symlink failure warns and copies the command on Windows", async () => {
  const { source, layout } = sandbox();
  const warnings: string[] = [];
  copyFallback(layout, source, warnings);
  expect(warnings.join(" ")).toMatch(/symlink failed.*copying/);
  expect(lstatSync(layout.link).isSymbolicLink()).toBe(false);
  expect(await Bun.file(layout.link).text()).toBe("#!/bin/sh\n");
  expect(existsSync(join(dirname(layout.binary), ".honkbox-link-copy"))).toBe(true);
});

test("uninstall removes a marker-managed copy", () => {
  const { source, layout } = sandbox();
  copyFallback(layout, source);
  uninstallFiles(layout);
  expect(existsSync(layout.link)).toBe(false);
  expect(existsSync(layout.binary)).toBe(true);
});

test("ort link source: release profiles fail clearly without any prefix", () => {
  expect(() => withOrtLinkSource("release-lto", {}, ["cargo"])).toThrow(
    /ORT_LIB_PATH.*HONKBOX_ORT_LINK_SOURCE/s,
  );
  expect(() => withOrtLinkSource("release", { HONKBOX_ORT_LINK_SOURCE: "vendor" }, ["cargo"]))
    .toThrow(/no ONNX Runtime link source/);
});

test("ort link source: direct env passes through, pinned prefix routes via gate", () => {
  const args = ["cargo", "build"];
  expect(withOrtLinkSource("release", { ORT_LIB_PATH: "/x/lib" }, args)).toBe(args);
  expect(withOrtLinkSource("dev-opt", {}, args)).toBe(args);
  expect(
    withOrtLinkSource("release-lto", { HONKBOX_ORT_LINK_SOURCE: "pinned:/x" }, args),
  ).toEqual([
    "cargo",
    "run",
    "--quiet",
    "--manifest-path",
    "tools/native-lib-source/Cargo.toml",
    "--",
    "ort",
    "--",
    "cargo",
    "build",
  ]);
});
test("uninstall refuses an unmanaged regular file at the link path", () => {
  const { layout } = sandbox();
  mkdirSync(layout.bindir, { recursive: true });
  writeFileSync(layout.link, "unrelated");
  expect(() => uninstallFiles(layout)).toThrow(/not an installer-managed copy/);
});

test("ort link source: shared prefixes fail loud (static only)", () => {
  const prefix = mkdtempSync(join(honkboxTmpRoot(), "ort-shared-"));
  temps.push(prefix);
  writeFileSync(join(prefix, "honkbox-lib-identity.toml"), "kind = shared\n");
  expect(() =>
    withOrtLinkSource("release-lto", { HONKBOX_ORT_LINK_SOURCE: `system:${prefix}` }, ["cargo"])
  ).toThrow(/shared ONNX Runtime prefixes are unsupported/);
});

function fakeOrtPrefix(libDir: string, name: string, kind = "static"): string {
  const prefix = join(libDir, name);
  mkdirSync(join(prefix, "lib"), { recursive: true });
  writeFileSync(join(prefix, "honkbox-lib-identity.toml"), `kind = ${kind}\n`);
  return prefix;
}

function fakeHome(): { home: string; libDir: string; } {
  const home = mkdtempSync(join(honkboxTmpRoot(), "ort-home-"));
  temps.push(home);
  return { home, libDir: join(home, ".local/share/honkbox/lib") };
}

function gateArgs(inner: string[]): string[] {
  return [
    "cargo",
    "run",
    "--quiet",
    "--manifest-path",
    "tools/native-lib-source/Cargo.toml",
    "--",
    "ort",
    "--",
    ...inner,
  ];
}

test("ort link source: auto-discovers the sole static prefix under the data dir", () => {
  const { home, libDir } = fakeHome();
  const prefix = fakeOrtPrefix(libDir, "onnxruntime-1.31.0-static");
  // Decoys discovery must ignore: no manifest, shared kind, wrong name.
  mkdirSync(join(libDir, "onnxruntime-9.9.9-static", "lib"), { recursive: true });
  fakeOrtPrefix(libDir, "onnxruntime-8.8.8-static", "shared");
  fakeOrtPrefix(libDir, "other-1.0.0-static");
  const env: NodeJS.ProcessEnv = { HOME: home };
  expect(discoverOrtPrefix(env)).toBe(prefix);
  const xdg = join(home, "xdg-data");
  const xdgPrefix = fakeOrtPrefix(join(xdg, "honkbox/lib"), "onnxruntime-2.0.0-static");
  expect(discoverOrtPrefix({ HOME: home, XDG_DATA_HOME: xdg })).toBe(xdgPrefix);
  const args = ["cargo", "build"];
  expect(withOrtLinkSource("release-lto", env, args)).toEqual(gateArgs(args));
  expect(env.HONKBOX_ORT_LINK_SOURCE).toBe(`pinned:${prefix}`);
  expect(env.ORT_LIB_PATH).toBeUndefined();
});

test("ort link source: explicit env beats auto-discovery", () => {
  const { home, libDir } = fakeHome();
  fakeOrtPrefix(libDir, "onnxruntime-1.31.0-static");
  const args = ["cargo", "build"];
  const direct: NodeJS.ProcessEnv = { HOME: home, ORT_LIB_PATH: "/x/lib" };
  expect(withOrtLinkSource("release", direct, args)).toBe(args);
  expect(direct.HONKBOX_ORT_LINK_SOURCE).toBeUndefined();
  const pinned: NodeJS.ProcessEnv = { HOME: home, HONKBOX_ORT_LINK_SOURCE: "pinned:/elsewhere" };
  expect(withOrtLinkSource("release", pinned, args)).toEqual(gateArgs(args));
  expect(pinned.HONKBOX_ORT_LINK_SOURCE).toBe("pinned:/elsewhere");
  const bogus: NodeJS.ProcessEnv = { HOME: home, HONKBOX_ORT_LINK_SOURCE: "junk" };
  expect(withOrtLinkSource("release", bogus, args)).toEqual(gateArgs(args));
  expect(bogus.HONKBOX_ORT_LINK_SOURCE).toBe("junk");
  expect(() =>
    withOrtLinkSource("release", { HOME: home, HONKBOX_ORT_LINK_SOURCE: "vendor" }, args)
  ).toThrow(/no ONNX Runtime link source/);
});

test("ort link source: multiple static prefixes throw, shared-only falls through", () => {
  const { home, libDir } = fakeHome();
  fakeOrtPrefix(libDir, "onnxruntime-1.0.0-static");
  fakeOrtPrefix(libDir, "onnxruntime-2.0.0-static");
  expect(() => discoverOrtPrefix({ HOME: home })).toThrow(
    /multiple auto-discovered ONNX Runtime prefixes/,
  );
  const second = fakeHome();
  fakeOrtPrefix(second.libDir, "onnxruntime-1.31.0-static", "shared");
  expect(discoverOrtPrefix({ HOME: second.home })).toBeUndefined();
  expect(() => withOrtLinkSource("release", { HOME: second.home }, ["cargo"]))
    .toThrow(/no ONNX Runtime link source/);
});
