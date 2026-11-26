#!/usr/bin/env bun
// Standalone default-feature test-binary link checker.
//
// Targets are discovered from the workspace manifest (root `members`, each
// crate's `[[test]]` entries and `tests/*.rs` files). The check links them
// all with `cargo test --workspace --locked --no-run` — no
// `--no-default-features` — and turns named duplicate-symbol linker errors
// into an actionable failure. Known case: overlapping ggml archives from the
// vendored llama.cpp / sd.cpp / whisper.cpp trees.
//
// Usage: bun scripts/check-default-link.ts [--dry-run | --help]
// Exit 0 = clean link (or dry-run); 1 = link failure; 2 = bad usage.

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const ROOT = join(import.meta.dir, "..");
const MANIFEST = join(ROOT, "Cargo.toml");
const TARGET_DIR = "/tmp/cargo-honkbox";
const CARGO_ARGS = ["test", "--workspace", "--locked", "--no-run"];

interface CrateTests {
  package: string;
  tests: string[];
}

/** Body of a single `[header]` TOML table, without dependencies. */
function section(src: string, header: string): string {
  let active = false;
  const out: string[] = [];
  for (const line of src.split("\n")) {
    if (/^\s*\[/.test(line)) {
      if (active) break;
      active = line.trim() === header;
      continue;
    }

    if (active) out.push(line);
  }

  return out.join("\n");
}

function explicitTests(src: string): string[] {
  const names: string[] = [];
  let active = false;
  for (const line of src.split("\n")) {
    if (/^\s*\[\[test\]\]\s*$/.test(line)) {
      active = true;
      continue;
    }

    if (/^\s*\[/.test(line)) {
      active = false;
      continue;
    }

    if (active) {
      const m = /^\s*name\s*=\s*"([^"]+)"/.exec(line);
      if (m) names.push(m[1]!);
    }
  }

  return names;
}

function discover(): CrateTests[] {
  const src = readFileSync(MANIFEST, "utf8");
  const membersBlock = section(src, "[workspace]");
  const raw = /members\s*=\s*\[([\s\S]*?)\]/.exec(membersBlock)?.[1] ?? "";
  const members = [...raw.matchAll(/"([^"]+)"/g)].map((m) => m[1]!);
  const dirs: string[] = [];
  for (const member of members) {
    if (member.startsWith("!")) continue;
    if (member.endsWith("/*")) {
      const parent = member.slice(0, -2);
      for (const entry of readdirSync(join(ROOT, parent), { withFileTypes: true })) {
        if (entry.isDirectory() && existsSync(join(ROOT, parent, entry.name, "Cargo.toml"))) {
          dirs.push(`${parent}/${entry.name}`);
        }
      }
    } else if (existsSync(join(ROOT, member, "Cargo.toml"))) {
      dirs.push(member);
    }
  }

  const crates: CrateTests[] = [];
  for (const dir of dirs.sort()) {
    const manifest = readFileSync(join(ROOT, dir, "Cargo.toml"), "utf8");
    const names = new Set(explicitTests(manifest));
    const testsDir = join(ROOT, dir, "tests");
    if (existsSync(testsDir)) {
      for (const file of readdirSync(testsDir)) {
        if (file.endsWith(".rs")) names.add(file.slice(0, -3));
      }
    }

    const name = /^\s*name\s*=\s*"([^"]+)"/m.exec(section(manifest, "[package]"))?.[1] ?? "?";
    crates.push({ package: name, tests: [...names].sort() });
  }

  return crates;
}

/** Echo cargo output live while keeping it for failure reporting. */
async function tee(
  stream: ReadableStream<Uint8Array>,
  write: (piece: string) => void,
): Promise<string> {
  const decoder = new TextDecoder();
  let text = "";
  await stream.pipeTo(
    new WritableStream({
      write(chunk) {
        const piece = decoder.decode(chunk, { stream: true });
        text += piece;
        write(piece);
      },
      close() {
        const rest = decoder.decode();
        text += rest;
        write(rest);
      },
    }),
  );

  return text;
}

function duplicateSymbols(log: string): string[] {
  const names = new Set<string>();
  const patterns = [
    /duplicate symbol:\s*([A-Za-z_][A-Za-z0-9_.$@]*)/g, // rust-lld / lld
    /duplicate symbol\s*['"]_?([A-Za-z_][A-Za-z0-9_]*)['"]/g, // Apple ld
    /multiple definition of ['"`]?_?([A-Za-z_][A-Za-z0-9_]*)['"`]?/g, // GNU ld
  ];

  for (const pattern of patterns) {
    for (const m of log.matchAll(pattern)) names.add(m[1]!);
  }

  return [...names].sort();
}

const USAGE = "usage: bun scripts/check-default-link.ts [--dry-run | --help]";
const args = process.argv.slice(2);
if (args.length === 1 && (args[0] === "--help" || args[0] === "-h")) {
  console.log(USAGE);
  console.log("Link all default-feature workspace test binaries without running them.");
  console.log("--dry-run  discover test targets and print the cargo command without linking");
  process.exit(0);
}

const dryRun = args.length === 1 && args[0] === "--dry-run";
if (args.length > 1 || (args.length === 1 && !dryRun)) {
  console.error(USAGE);
  process.exit(2);
}

const crates = discover();
if (crates.length === 0) {
  console.error("honkbox default-link: no workspace crates discovered — manifest parser is broken");
  process.exit(1);
}

const total = crates.reduce((sum, crate) => sum + crate.tests.length, 0);
console.log("Default-feature test binaries from Cargo.toml:");
for (const crate of crates) {
  console.log(`  ${crate.package}: ${crate.tests.length > 0 ? crate.tests.join(", ") : "(none)"}`);
}

console.log(`${total} test binaries across ${crates.length} workspace crates`);
if (dryRun) {
  console.log(`[dry-run] CARGO_TARGET_DIR=${TARGET_DIR} cargo ${CARGO_ARGS.join(" ")}`);
  process.exit(0);
}

console.log(`Linking with CARGO_TARGET_DIR=${TARGET_DIR}: cargo ${CARGO_ARGS.join(" ")}`);
const proc = Bun.spawn(["cargo", ...CARGO_ARGS], {
  cwd: ROOT,
  env: { ...process.env, CARGO_TARGET_DIR: TARGET_DIR },
  stdout: "pipe",
  stderr: "pipe",
});

const [stdout, stderr] = await Promise.all([
  tee(proc.stdout, (piece) => process.stdout.write(piece)),
  tee(proc.stderr, (piece) => process.stderr.write(piece)),
]);

const code = await proc.exited;
const symbols = duplicateSymbols(`${stdout}\n${stderr}`);
if (symbols.length > 0) {
  const ggml = symbols.filter((symbol) => symbol.toLowerCase().includes("ggml"));
  const other = symbols.filter((symbol) => !symbol.toLowerCase().includes("ggml"));
  console.error(
    `\n${symbols.length} duplicate symbol(s) while linking default-feature test binaries:`,
  );

  if (ggml.length > 0) {
    console.error(`Named ggml duplicates (${ggml.length}):`);
    for (const symbol of ggml) console.error(`  ${symbol}`);
    console.error(
      "\nCause: overlapping C/C++ archives (llama.cpp / sd.cpp / whisper.cpp ggml) export the same strong symbols into one test binary.",
    );

    console.error(
      "Fix: localize/hide the secondary ggml copies (visibility/version script or unique prefixes). Do not mask it with --allow-multiple-definition: that hides incompatible ABIs.",
    );
  }

  if (other.length > 0) {
    console.error(`Other duplicate symbols (${other.length}):`);
    for (const symbol of other) console.error(`  ${symbol}`);
  }

  console.error(`Target dir: ${TARGET_DIR}; rerun: bun scripts/check-default-link.ts`);
  process.exit(1);
}

if (code !== 0) {
  const tail = `${stdout}\n${stderr}`.split("\n").filter((line) => line.length < 400).slice(-40);
  console.error(`\ncargo test --no-run failed (exit ${code}) with no named duplicate symbols:`);
  for (const line of tail) console.error(`  ${line}`);
  process.exit(code ?? 1);
}

console.log("OK: default-feature test binaries link without duplicate symbols");
