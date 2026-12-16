#!/usr/bin/env bun
// Guard: every shaders/*.comp must have a matching include_bytes! in
// compute.rs and vice versa. build.rs derives its list from the directory
// scan, so only the compute.rs side can drift; a mismatch otherwise
// surfaces only when ash-compute compiles on a host with glslang.
// Exit code 0 = aligned, 1 = drift.

import { readdirSync, readFileSync } from "node:fs";

const SHADERS_DIR = "crates/ash-backend/shaders";
const COMPUTE = "crates/ash-backend/src/compute.rs";

const onDisk = readdirSync(SHADERS_DIR)
  .filter((name) => name.endsWith(".comp"))
  .map((name) => name.slice(0, -".comp".length))
  .sort();

const included = [
  ...readFileSync(COMPUTE, "utf8").matchAll(/OUT_DIR"\), "\/([a-z0-9_]+)\.spv/g),
].flatMap((match) => (match[1] ? [match[1]] : []));

const uniqueIncluded = [...new Set(included)].sort();

const drift: string[] = [];
if (included.length !== uniqueIncluded.length) {
  drift.push(`${COMPUTE}: duplicate SPIR-V include(s)`);
}

for (const stem of onDisk.filter((name) => !uniqueIncluded.includes(name))) {
  drift.push(`${SHADERS_DIR}/${stem}.comp: no include_bytes! in ${COMPUTE}`);
}

for (const stem of uniqueIncluded.filter((name) => !onDisk.includes(name))) {
  drift.push(`${COMPUTE}: includes ${stem}.spv but ${SHADERS_DIR}/${stem}.comp is missing`);
}

if (drift.length > 0) {
  console.error("ash shader tables drifted:");
  for (const line of drift) {
    console.error(`  ${line}`);
  }

  process.exit(1);
}

console.log(`ash shaders align: ${onDisk.length} sources, ${uniqueIncluded.length} includes`);
