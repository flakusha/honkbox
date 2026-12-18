import { describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { honkboxTmpRoot, tmpBucket } from "./tmp-root";

const KEYS = ["HONKBOX_TMP_ROOT", "LOOP_LORE_TMP_ROOT"] as const;

function withEnv(vars: Partial<Record<(typeof KEYS)[number], string>>, run: () => void): void {
  const saved = KEYS.map((key) => [key, process.env[key]] as const);

  try {
    for (const key of KEYS) {
      if (vars[key] === undefined) delete process.env[key];
      else process.env[key] = vars[key];
    }

    run();
  } finally {
    for (const [key, value] of saved) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

describe("honkboxTmpRoot", () => {
  test("HONKBOX_TMP_ROOT wins over LOOP_LORE_TMP_ROOT", () => {
    withEnv({ HONKBOX_TMP_ROOT: "/hb-base", LOOP_LORE_TMP_ROOT: "/ll-base" }, () => {
      expect(honkboxTmpRoot()).toBe(join("/hb-base", "honkbox"));
    });
  });

  test("blank HONKBOX_TMP_ROOT falls through to LOOP_LORE_TMP_ROOT", () => {
    withEnv({ HONKBOX_TMP_ROOT: "  ", LOOP_LORE_TMP_ROOT: "/ll-base" }, () => {
      expect(honkboxTmpRoot()).toBe(join("/ll-base", "honkbox"));
    });
  });

  test("neither override set lands under os.tmpdir()", () => {
    withEnv({}, () => {
      expect(honkboxTmpRoot()).toBe(join(tmpdir(), "honkbox"));
    });
  });
});

describe("tmpBucket", () => {
  test("creates the bucket under the honkbox root", () => {
    const base = mkdtempSync(join(tmpdir(), "tmp-root-test-"));

    try {
      withEnv({ HONKBOX_TMP_ROOT: base }, () => {
        const bucket = tmpBucket("some-subsystem");

        expect(bucket).toBe(join(base, "honkbox", "some-subsystem"));
        expect(existsSync(bucket)).toBe(true);
      });
    } finally {
      rmSync(base, { recursive: true, force: true });
    }
  });
});
