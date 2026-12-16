// build:vendor converges vendor/ (gitignored scratch) from vendor.manifest.toml
// before any cargo build. Delegate to vendor-patches sync so `bun run build`
// works as-is instead of being a no-op stub.
import { spawnSync } from "node:child_process";
import { join } from "node:path";

const ROOT = join(import.meta.dir, "..");
const proc = spawnSync(process.execPath, ["scripts/vendor-patches.ts", "sync"], {
  cwd: ROOT,
  stdio: "inherit",
});

if (proc.status !== 0) {
  process.exit(proc.status ?? 1);
}
