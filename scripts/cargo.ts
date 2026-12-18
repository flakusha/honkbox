#!/usr/bin/env bun
import { spawnSync } from "node:child_process";
import { libclangEnv } from "./lib/llvm.ts";

const env = libclangEnv();
const args = process.argv.slice(2);
if (args.length === 0) {
  console.error("cargo: missing arguments");
  process.exit(2);
}

const result = spawnSync("cargo", args, { stdio: "inherit", env });
process.exit(result.status ?? (result.error ? 1 : 0));
