// PGO orchestration for honkbox-server.
//
// Flow:
//   bun run pgo:clean
//   bun run pgo:gen          # builds instrumented binary (release-lto)
//   ./target/release-lto/honkbox serve ...   # run representative workload
//   bun run pgo:merge        # llvm-profdata merge
//   bun run pgo:use          # builds optimized binary (release-lto + profdata)
//   # or: bun run install:local -- --profile pgo
//
// Uses target/pgo (or $CARGO_TARGET_DIR/pgo) for profile data.

import { existsSync, mkdirSync, readdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = join(import.meta.dir, "..");
const BIN = process.platform === "win32" ? "honkbox.exe" : "honkbox";

function targetDir(env: NodeJS.ProcessEnv = process.env): string {
  return env.CARGO_TARGET_DIR
    ? resolve(ROOT, env.CARGO_TARGET_DIR)
    : join(ROOT, "target");
}

export function pgoDataDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(targetDir(env), "pgo");
}

export function pgoMergedProfile(env: NodeJS.ProcessEnv = process.env): string {
  return join(pgoDataDir(env), "merged.profdata");
}

function run(args: string[], env: NodeJS.ProcessEnv = process.env): Promise<number> {
  const proc = Bun.spawn(args, { cwd: ROOT, env, stdout: "inherit", stderr: "inherit" });
  return proc.exited;
}

async function mustRun(args: string[], env: NodeJS.ProcessEnv = process.env): Promise<void> {
  const code = await run(args, env);
  if (code !== 0) {
    throw new Error(`pgo: ${args.join(" ")} failed (exit ${code})`);
  }
}

function rustflags(extra: string, env: NodeJS.ProcessEnv): string {
  const base = env.RUSTFLAGS?.trim();
  return base ? `${base} ${extra}` : extra;
}

async function buildWithProfileData(
  mode: "generate" | "use",
  env: NodeJS.ProcessEnv = process.env,
): Promise<void> {
  const dir = pgoDataDir(env);
  const flag = mode === "generate"
    ? `-Cprofile-generate=${dir}`
    : `-Cprofile-use=${pgoMergedProfile(env)}`;

  if (mode === "generate") {
    mkdirSync(dir, { recursive: true });
  } else if (!existsSync(pgoMergedProfile(env))) {
    throw new Error(
      `pgo: merged profile missing: ${
        pgoMergedProfile(env)
      } (run pgo:gen, run workload, then pgo:merge)`,
    );
  }

  await mustRun([
    "cargo",
    "build",
    "--profile",
    "release-lto",
    "--locked",
    "-p",
    "honkbox-server",
    "--features",
    "release",
  ], { ...env, RUSTFLAGS: rustflags(flag, env) });
}

async function merge(env: NodeJS.ProcessEnv = process.env): Promise<void> {
  const dir = pgoDataDir(env);
  const merged = pgoMergedProfile(env);
  if (!existsSync(dir)) {
    throw new Error(`pgo: profile data dir missing: ${dir} (run pgo:gen first)`);
  }

  const profraw = readdirSync(dir)
    .filter((name) => name.endsWith(".profraw"))
    .map((name) => join(dir, name));

  if (profraw.length === 0) {
    throw new Error(
      `pgo: no .profraw files in ${dir} (run pgo:gen and a representative workload first)`,
    );
  }

  // llvm-profdata ships with Rust's llvm-tools component; it must be on PATH.
  await mustRun(["llvm-profdata", "merge", "-o", merged, ...profraw], env);
  console.log(`pgo: merged profile -> ${merged}`);
}

async function main(): Promise<void> {
  const cmd = process.argv[2];
  const env = process.env;
  const dir = pgoDataDir(env);

  switch (cmd) {
    case "clean":
      rmSync(dir, { recursive: true, force: true });
      mkdirSync(dir, { recursive: true });
      console.log(`pgo: cleaned ${dir}`);
      break;
    case "gen":
      console.log(`pgo: instrumented build (profile-generate=${dir})`);
      await buildWithProfileData("generate", env);
      console.log(
        `pgo: run a representative workload against ${
          join(targetDir(env), "release-lto", BIN)
        }, then \`bun run pgo:merge\``,
      );
      break;
    case "merge":
      await merge(env);
      break;
    case "use":
    case "build":
      console.log(`pgo: optimized build (profile-use=${pgoMergedProfile(env)})`);
      await buildWithProfileData("use", env);
      break;
    default:
      throw new Error(
        `pgo: unknown command ${cmd ?? "(none)"} (expected clean|gen|merge|use|build)`,
      );
  }
}

if (import.meta.main) {
  await main().catch((err: unknown) => {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(1);
  });
}
