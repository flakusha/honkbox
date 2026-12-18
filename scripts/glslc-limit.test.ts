import { afterEach, expect, test } from "bun:test";
import * as fsSync from "node:fs";
import * as path from "node:path";
import { tmpBucket } from "./lib/tmp-root";

// Exercises the real scripts/glslc-limit/glslc shim against a fake `glslc`
// that logs when it starts and stops. The shim is a POSIX script holding
// flock(1) slots, so every case is skipped off Linux.

// TODO(env): bun-only - add an executor adapter when a node test target lands
// Named Bun-only APIs: bun:test, Bun.spawn, Bun.spawnSync, Bun.which, import.meta.dir.

const LIMITER = path.join(import.meta.dir, "glslc-limit", "glslc");
// A start line is written only once the shim granted a slot, the stop line
// right before the fake exits (which releases the slot), so the log
// reconstructs real concurrency. The fake lives until FAKE_DEADLINE (ns since
// the epoch), which makes the first wave overlap deterministically.
const FAKE_GLSLC = `#!/bin/sh
echo "+ $(date +%s%N)" >> "$FAKE_LOG"
while [ "$(date +%s%N)" -lt "\${FAKE_DEADLINE:-0}" ]; do sleep 0.05; done
echo "- $(date +%s%N)" >> "$FAKE_LOG"
printf 'fake glslc:%s\\n' "$*"
exit "\${FAKE_EXIT:-0}"
`;

const onLinux = process.platform === "linux" && Bun.which("flock") !== null;
const skipOffLinux = test.skipIf(!onLinux);

type Env = Record<string, string | undefined>;
type Options = { cmd: string[]; env: Env; };

type Fixture = {
  dir: string;
  runtime: string;
  log: string;
  options: (args: string[], overrides?: Env) => Options;
};

let activeScratch: string | null = null;

function fixture(): Fixture {
  const dir = fsSync.mkdtempSync(path.join(tmpBucket("glslc-limit-tests"), "honkbox-glslc-"));
  activeScratch = dir;
  const bin = path.join(dir, "bin");
  const runtime = path.join(dir, "runtime");
  fsSync.mkdirSync(bin);
  fsSync.mkdirSync(runtime);
  fsSync.writeFileSync(path.join(bin, "glslc"), FAKE_GLSLC);
  fsSync.chmodSync(path.join(bin, "glslc"), 0o755);
  const log = path.join(dir, "log");
  fsSync.writeFileSync(log, "");
  const options = (args: string[], overrides: Env = {}): Options => ({
    cmd: [LIMITER, ...args],
    env: {
      ...process.env,
      // Only the fake compiler plus the system utilities the shim itself calls.
      PATH: `${bin}:/usr/bin:/bin`,
      XDG_RUNTIME_DIR: runtime,
      FAKE_LOG: log,
      HONKBOX_GLSLC_JOBS: "4",
      ...overrides,
    },
  });
  return { dir, runtime, log, options };
}

function runSync(options: Options) {
  return Bun.spawnSync({ ...options, stdout: "pipe", stderr: "pipe" });
}

afterEach(() => {
  if (activeScratch !== null) {
    fsSync.rmSync(activeScratch, { recursive: true, force: true });
    activeScratch = null;
  }
});

function peakConcurrency(log: string): { peak: number; open: number; } {
  const events = log
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => ({ at: Number(line.slice(2)), delta: line.startsWith("+") ? 1 : -1 }));
  events.sort((a, b) => a.at - b.at);
  let current = 0;
  let peak = 0;
  for (const event of events) {
    current += event.delta;
    peak = Math.max(peak, current);
  }
  return { peak, open: current };
}

skipOffLinux("holds at most HONKBOX_GLSLC_JOBS compilers at once", async () => {
  const f = fixture();
  const compilers = 24;
  const deadline = (BigInt(Date.now()) + 1500n) * 1_000_000n;
  const subprocesses = Array.from({ length: compilers }, (_, i) =>
    Bun.spawn({
      ...f.options([`shader${i}.comp`, "-o", `out${i}.spv`], { FAKE_DEADLINE: String(deadline) }),
      stdout: "ignore",
      stderr: "ignore",
    }));
  const codes = await Promise.all(subprocesses.map((subprocess) => subprocess.exited));
  expect(codes).toEqual(Array.from({ length: compilers }, () => 0));
  const { peak, open } = peakConcurrency(fsSync.readFileSync(f.log, "utf8"));
  // Unthrottled, all 24 first-wave compilers would overlap until the deadline.
  expect(peak).toBe(4);
  expect(open).toBe(0);
});

skipOffLinux("passes arguments, stdout and the exit code through untouched", () => {
  const f = fixture();
  const result = runSync(
    f.options(["-V", "-S", "comp", "a b.comp", "-o", "a.spv"], { FAKE_EXIT: "3" }),
  );
  expect(result.exitCode).toBe(3);
  expect(result.stdout.toString()).toBe("fake glslc:-V -S comp a b.comp -o a.spv\n");
  expect(result.stderr.toString()).toBe("");
});

skipOffLinux("HONKBOX_GLSLC_JOBS=0 is a plain pass-through that takes no slot", () => {
  const f = fixture();
  const result = runSync(f.options(["--version"], { HONKBOX_GLSLC_JOBS: "0" }));
  expect(result.exitCode).toBe(0);
  expect(fsSync.readdirSync(f.runtime)).toEqual([]);
});

skipOffLinux("rejects a non-numeric HONKBOX_GLSLC_JOBS instead of dropping the cap", () => {
  const f = fixture();
  const result = runSync(f.options(["--version"], { HONKBOX_GLSLC_JOBS: "many" }));
  expect(result.exitCode).toBe(2);
  expect(result.stderr.toString()).toContain("HONKBOX_GLSLC_JOBS");
  expect(fsSync.readFileSync(f.log, "utf8")).toBe("");
});

skipOffLinux("fails loudly when no real glslc is on PATH", () => {
  const f = fixture();
  const result = runSync(f.options(["--version"], { PATH: path.dirname(LIMITER) }));
  expect(result.exitCode).toBe(127);
  expect(result.stderr.toString()).toContain("no real glslc");
});

skipOffLinux("does not recurse when its own directory is on PATH", () => {
  const f = fixture();
  const result = runSync(
    f.options(["x"], { PATH: `${path.dirname(LIMITER)}:${f.dir}/bin:/usr/bin:/bin` }),
  );
  expect(result.exitCode).toBe(0);
  expect(result.stdout.toString()).toBe("fake glslc:x\n");
});

skipOffLinux("does not recurse when PATH lookup supplies the script name", () => {
  const f = fixture();
  const options = f.options([], { PATH: `${path.dirname(LIMITER)}:${f.dir}/bin:/usr/bin:/bin` });
  const result = Bun.spawnSync({
    cmd: ["/bin/sh", "-c", "exec glslc via-path"],
    env: options.env,
    stdout: "pipe",
    stderr: "pipe",
  });
  expect(result.exitCode).toBe(0);
  expect(result.stdout.toString()).toBe("fake glslc:via-path\n");
});
