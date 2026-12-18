// ORT prefix assembly tests: fake lib/header bytes in temp dirs only.
import { afterEach, expect, test } from "bun:test";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import {
  assemble,
  defaultDest,
  dfbinUrl,
  findCachedLib,
  headerUrl,
  planAssembly,
  renderManifest,
  sha256,
} from "./assemble-ort-prefix";
import { DFBIN_DIST_HASH } from "./assemble-ort-prefix";
import { tmpBucket } from "./lib/tmp-root";

const temps: string[] = [];

function sandbox() {
  const root = mkdtempSync(join(tmpBucket("assemble-ort-prefix-tests"), "honkbox-ort-"));
  temps.push(root);
  return root;
}

afterEach(() => {
  for (const dir of temps.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const HEADER = new TextEncoder().encode("/* fake */ OrtGetApiBase\n");
const LIB = new TextEncoder().encode("fake libonnxruntime.a bytes");

test("sha256 matches the FIPS 180-4 example vector", () => {
  expect(sha256(new TextEncoder().encode("abc"))).toBe(
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
  );
});

test("pinned source URLs", () => {
  expect(dfbinUrl("x86_64-unknown-linux-gnu")).toBe(
    "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-unknown-linux-gnu.tar.lzma2",
  );
  expect(headerUrl()).toBe(
    "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.0/include/onnxruntime/core/session/onnxruntime_c_api.h",
  );
});

test("default dest mirrors the install data-dir layout", () => {
  expect(defaultDest({ HOME: "/home/test" })).toBe(
    join("/home/test/.local/share/honkbox/lib/onnxruntime-1.31.0-static"),
  );
  expect(defaultDest({ HOME: "/home/test", XDG_DATA_HOME: "/xdg" })).toBe(
    join("/xdg/honkbox/lib/onnxruntime-1.31.0-static"),
  );
});

test("manifest carries the eight gate fields with computed checksums", () => {
  const manifest = renderManifest({
    targetTriple: "x86_64-unknown-linux-gnu",
    libSha256: "aa",
    headerSha256: "bb",
  });
  expect(manifest).toContain("source_rev = onnxruntime-v1.31.0\npatch_hashes = \n");
  expect(manifest).toContain("target_triple = x86_64-unknown-linux-gnu\nkind = static\n");
  expect(manifest).toContain("library_checksums = libonnxruntime.a:aa\n");
  expect(manifest).toContain("abi_sentinel = OrtGetApiBase\nheader_sha256 = bb\n");
  expect(manifest.endsWith("backend_flags = cpu\n")).toBe(true);
});

test("findCachedLib prefers the pinned dist dir", () => {
  const root = sandbox();
  const cache = join(root, "cache");
  const other = join(cache, "ort.pyke.io/dfbin/x86_64-unknown-linux-gnu/aaa");
  const pinned = join(cache, `ort.pyke.io/dfbin/x86_64-unknown-linux-gnu/${DFBIN_DIST_HASH}`);
  mkdirSync(other, { recursive: true });
  mkdirSync(pinned, { recursive: true });
  writeFileSync(join(other, "libonnxruntime.a"), LIB);
  writeFileSync(join(pinned, "libonnxruntime.a"), LIB);
  expect(findCachedLib(cache, "x86_64-unknown-linux-gnu")).toBe(join(pinned, "libonnxruntime.a"));
  expect(findCachedLib(join(root, "nope"), "x86_64-unknown-linux-gnu")).toBeUndefined();
});

test("dry-run plan prints sources without writing", async () => {
  const root = sandbox();
  const dest = join(root, "prefix");
  const lib = join(root, "libonnxruntime.a");
  const header = join(root, "onnxruntime_c_api.h");
  writeFileSync(lib, LIB);
  writeFileSync(header, HEADER);
  const plan = await assemble({
    dest,
    lib,
    header,
    targetTriple: "x86_64-unknown-linux-gnu",
    dryRun: true,
    env: { HOME: root },
  });
  expect(plan.dest).toBe(dest);
  expect(existsSync(dest)).toBe(false);
});

test("dry-run reports populated dest as plan output without writing", async () => {
  const root = sandbox();
  const dest = join(root, "prefix");
  mkdirSync(dest, { recursive: true });
  writeFileSync(join(dest, "marker.txt"), "keep me");
  const plan = await assemble({
    dest,
    targetTriple: "x86_64-unknown-linux-gnu",
    dryRun: true,
    env: { HOME: root },
  });
  expect(plan.lines.join("\n")).toContain("would refuse without --force");
  expect(readFileSync(join(dest, "marker.txt"), "utf8")).toBe("keep me");
  expect(readdirSync(root).filter((name) => name.includes(".staging-"))).toEqual([]);
});

test("assemble writes a complete prefix and refuses to clobber without --force", async () => {
  const root = sandbox();
  const dest = join(root, "prefix");
  const lib = join(root, "libonnxruntime.a");
  const header = join(root, "onnxruntime_c_api.h");
  writeFileSync(lib, LIB);
  writeFileSync(header, HEADER);
  const opts = {
    dest,
    lib,
    header,
    targetTriple: "x86_64-unknown-linux-gnu",
    env: { HOME: root },
    expectedLibSha256: sha256(LIB),
    expectedHeaderSha256: sha256(HEADER),
  };
  await assemble(opts);
  expect(existsSync(join(dest, "lib/libonnxruntime.a"))).toBe(true);
  expect(readFileSync(join(dest, "lib/libonnxruntime.a"), "utf8")).toBe(
    new TextDecoder().decode(LIB),
  );
  expect(existsSync(join(dest, "include/onnxruntime_c_api.h"))).toBe(true);
  const manifest = readFileSync(join(dest, "honkbox-lib-identity.toml"), "utf8");
  expect(manifest).toContain(`library_checksums = libonnxruntime.a:${sha256(LIB)}`);
  expect(manifest).toContain(`header_sha256 = ${sha256(HEADER)}`);

  expect(() => planAssembly(opts)).toThrow("already exists");
  await expect(assemble(opts)).rejects.toThrow("already exists");
  await assemble({ ...opts, force: true });
  expect(existsSync(join(dest, "honkbox-lib-identity.toml"))).toBe(true);
});

test("assemble rejects a header without the abi sentinel and leaves no dest", async () => {
  const root = sandbox();
  const dest = join(root, "prefix");
  const lib = join(root, "libonnxruntime.a");
  const header = join(root, "onnxruntime_c_api.h");
  const bad = new TextEncoder().encode("no sentinel here\n");
  writeFileSync(lib, LIB);
  writeFileSync(header, bad);
  await expect(
    assemble({
      dest,
      lib,
      header,
      targetTriple: "x86_64-unknown-linux-gnu",
      env: { HOME: root },
      expectedLibSha256: sha256(LIB),
      expectedHeaderSha256: sha256(bad),
    }),
  ).rejects.toThrow("abi sentinel");
  expect(existsSync(dest)).toBe(false);
});
