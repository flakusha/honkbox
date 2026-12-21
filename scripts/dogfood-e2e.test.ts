import { describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  appendRow,
  firstSlugPerKind,
  gateRealModel,
  quarterFile,
  REGISTRY_SCHEMA,
  type RegistryRow,
  resolveBinary,
  tinyWavBytes,
  validateRow,
} from "./dogfood-e2e";

function validRow(overrides: Partial<RegistryRow> = {}): RegistryRow {
  return {
    record_id: "ev-2026-12-20-0001",
    schema: REGISTRY_SCHEMA,
    date: "2026-12-20T00:00:00Z",
    commit: "abc1234",
    device: { name: "stub", vendor: "cpu" },
    model: { family: "llm", slug: "llm:stub", path_env: "n/a" },
    mode: { backend: "stub", features: [] },
    workload: { lane: "dogfood-stub", route: "/v1/chat/completions" },
    metrics: { wall_ms: 12, ttft_ms: null },
    verdict: "measured",
    notes: "",
    ...overrides,
  };
}

describe("validateRow", () => {
  test("accepts a fully valid row", () => {
    const result = validateRow(validRow());
    expect(result.ok).toBe(true);
  });

  test("rejects a row missing schema", () => {
    const row = validRow();
    delete (row as unknown as Record<string, unknown>).schema;
    const result = validateRow(row);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toContain("schema");
    }
  });

  test("rejects a row missing verdict", () => {
    const row = validRow();
    delete (row as unknown as Record<string, unknown>).verdict;
    expect(validateRow(row).ok).toBe(false);
  });

  test("rejects a row missing commit", () => {
    const row = validRow();
    delete (row as unknown as Record<string, unknown>).commit;
    expect(validateRow(row).ok).toBe(false);
  });

  test("rejects rows with unknown keys", () => {
    const row = { ...validRow(), extra_key: 1 };
    const result = validateRow(row);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error).toContain("extra_key");
    }
  });

  test("tolerates null metrics and rejects non-numeric metric values", () => {
    expect(validateRow(validRow({ metrics: { wall_ms: null } })).ok).toBe(true);
    expect(validateRow(validRow({ metrics: { wall_ms: "fast" as never } })).ok).toBe(false);
  });

  test("rejects wrong schema value and unknown verdict", () => {
    const wrongSchema = { ...validRow(), schema: "v2" } as unknown as RegistryRow;

    expect(validateRow(wrongSchema).ok).toBe(false);
    expect(validateRow(validRow({ verdict: "great" as never })).ok).toBe(false);
  });
});

describe("gateRealModel", () => {
  test("returns skip with the variable name when unset", () => {
    const decision = gateRealModel("HONKBOX_BENCH_MODEL", undefined);
    expect(decision).toEqual({ action: "skip", variable: "HONKBOX_BENCH_MODEL" });
  });

  test("returns skip for an empty value", () => {
    expect(gateRealModel("HONKBOX_PARITY_MODEL", "")).toEqual({
      action: "skip",
      variable: "HONKBOX_PARITY_MODEL",
    });
  });

  test("returns run with the value when set", () => {
    expect(gateRealModel("HONKBOX_BENCH_MODEL", "/tmp/model.gguf")).toEqual({
      action: "run",
      value: "/tmp/model.gguf",
    });
  });
});

describe("quarterFile", () => {
  test("buckets by UTC quarter", () => {
    expect(quarterFile(new Date(Date.UTC(2026, 11, 20)))).toBe("registry-2026Q4.jsonl");
    expect(quarterFile(new Date(Date.UTC(2027, 0, 1)))).toBe("registry-2027Q1.jsonl");
  });
});

describe("appendRow", () => {
  test("creates the file on demand and appends two rows as two lines", async () => {
    const dir = await mkdtemp(join(tmpdir(), "dogfood-e2e-test-"));
    try {
      await appendRow(dir, validRow());
      await appendRow(
        dir,
        validRow({ record_id: "ev-2026-12-20-0002", verdict: "no_signal" }),
      );

      const file = join(dir, quarterFile(new Date(Date.UTC(2026, 11, 20))));
      const text = await readFile(file, "utf8");
      const lines = text.split("\n").filter((line) => line.length > 0);
      expect(lines).toHaveLength(2);
      expect(JSON.parse(lines[0]!).record_id).toBe("ev-2026-12-20-0001");
      expect(JSON.parse(lines[1]!).verdict).toBe("no_signal");
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  test("refuses to append an invalid row", async () => {
    const dir = await mkdtemp(join(tmpdir(), "dogfood-e2e-test-"));
    try {
      const bad = validRow() as unknown as Record<string, unknown>;
      bad.schema = "nope";

      await expect(appendRow(dir, bad as unknown as RegistryRow)).rejects.toThrow(
        /invalid registry row/,
      );
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});

describe("firstSlugPerKind", () => {
  test("picks the first slug of each kind in ladder order", () => {
    const picked = firstSlugPerKind([
      { slug: "llm:b", kind: "llm" },
      { slug: "llm:a", kind: "llm" },
      { slug: "sd:x", kind: "sd" },
      { slug: "emb:e", kind: "embedding" },
    ]);

    expect(picked).toEqual({
      llm: "llm:b",
      sd: "sd:x",
      embedding: "emb:e",
    });
  });

  test("omits kinds with no entry instead of guessing", () => {
    expect(firstSlugPerKind([{ slug: "llm:a", kind: "llm" }])).toEqual({ llm: "llm:a" });
    expect(firstSlugPerKind([])).toEqual({});
  });
});

describe("resolveBinary", () => {
  test("flag beats env beats default", () => {
    expect(resolveBinary("--bin-path", "env-bin")).toBe("--bin-path");
    expect(resolveBinary(undefined, "env-bin")).toBe("env-bin");
    expect(resolveBinary(undefined, undefined)).toBe("target/debug/honkbox");
  });
});

describe("tinyWavBytes", () => {
  test("produces a well-formed RIFF/WAVE header", () => {
    const wav = tinyWavBytes(16, 8000);
    expect(wav.byteLength).toBe(44 + 32);
    expect(new TextDecoder().decode(wav.slice(0, 4))).toBe("RIFF");
    expect(new TextDecoder().decode(wav.slice(8, 12))).toBe("WAVE");
  });
});
