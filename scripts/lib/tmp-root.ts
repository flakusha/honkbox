// Machine-temp roots for scripts/ test scratch — the TS mirror of
// crates/residency/src/tmp.rs. Precedence: $HONKBOX_TMP_ROOT (non-blank),
// else $LOOP_LORE_TMP_ROOT (non-blank), else os.tmpdir(); the `honkbox`
// segment always sits below the base so one host-wide sweep can reason
// about the whole tree. honkboxTmpRoot() is a pure path fn; tmpBucket()
// also creates the bucket (parents included), matching Rust bucket_dir.

import { mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function baseDir(): string {
  for (const key of ["HONKBOX_TMP_ROOT", "LOOP_LORE_TMP_ROOT"]) {
    const value = process.env[key];

    if (value !== undefined && value.trim() !== "") return value;
  }

  return tmpdir();
}

/** The honkbox scratch root: `<base>/honkbox`. Pure; creates nothing. */
export function honkboxTmpRoot(): string {
  return join(baseDir(), "honkbox");
}

/** Create `<root>/<sub>` (parents included) and return it. */
export function tmpBucket(sub: string): string {
  const dir = join(honkboxTmpRoot(), sub);

  mkdirSync(dir, { recursive: true });
  return dir;
}
