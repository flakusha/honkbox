import { describe, expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  appendRow,
  backendFlags,
  type CatalogEntry,
  defaultDataDir,
  findAshLlmSlug,
  firstSlugPerKind,
  gateRealModel,
  isWav,
  ladderSteps,
  legTimeoutMs,
  ocrBuilt,
  parseBusyRejections,
  pngInfo,
  quarterFile,
  queueWaitSecs,
  REGISTRY_SCHEMA,
  type RegistryRow,
  resolveBinary,
  resolveSttAudio,
  sdPrompt,
  type SelectOptions,
  selectPerFamily,
  tinyPngBytes,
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

describe("sdPrompt", () => {
  test("stamps the run id so cache keys cannot replay across runs", () => {
    expect(sdPrompt("ab12cd34")).toBe("dogfood smoke ab12cd34");
    expect(sdPrompt("ab12cd34")).not.toBe(sdPrompt("ff09ee11"));
  });

  test("keeps the bare prompt when no run id is given", () => {
    expect(sdPrompt("")).toBe("dogfood smoke");
  });
});

describe("ladderSteps run variation", () => {
  const bodyOf = async (step: ReturnType<typeof ladderSteps>[number]): Promise<string> => {
    const req = step.request("http://localhost", "sd:x.safetensors");
    return JSON.stringify(await req.json());
  };

  test("two runs with different run ids produce different sd prompts", async () => {
    const slugs = { sd: "sd:x.safetensors" };
    const a = await bodyOf(ladderSteps(slugs, { runId: "run-a" })[0]!);
    const b = await bodyOf(ladderSteps(slugs, { runId: "run-b" })[0]!);
    expect(a).toContain("dogfood smoke run-a");
    expect(b).toContain("dogfood smoke run-b");
    expect(a).not.toBe(b);
  });

  test("default call shape keeps the bare prompt", async () => {
    expect(await bodyOf(ladderSteps({ sd: "sd:x.safetensors" })[0]!)).toContain("dogfood smoke");
  });

  test("stt leg uses the voiced fixture bytes when provided", async () => {
    const voiced = tinyWavBytes(64);
    const step = ladderSteps({ stt: "stt:x.bin" }, { sttAudio: voiced })[0]!;
    const form = await step.request("http://localhost", "stt:x.bin").formData();
    expect(form.get("file")).toBeInstanceOf(Blob);
    expect((form.get("file") as Blob).size).toBe(voiced.byteLength);
  });

  test("stt leg falls back to the silent WAV without a fixture", async () => {
    const step = ladderSteps({ stt: "stt:x.bin" })[0]!;
    const form = await step.request("http://localhost", "stt:x.bin").formData();
    expect((form.get("file") as Blob).size).toBe(tinyWavBytes().byteLength);
  });
});

describe("resolveSttAudio", () => {
  test("returns undefined without an env value", async () => {
    expect(await resolveSttAudio(undefined)).toBeUndefined();
  });

  test("reads the fixture bytes for an existing file", async () => {
    const dir = await mkdtemp(join(tmpdir(), "dogfood-stt-"));
    const wav = join(dir, "voiced.wav");
    await Bun.write(wav, tinyWavBytes(64));
    try {
      const bytes = await resolveSttAudio(wav);
      expect(bytes).toBeInstanceOf(Uint8Array);
      expect(bytes!.byteLength).toBe(tinyWavBytes(64).byteLength);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  test("throws a named error for a missing fixture", async () => {
    const missing = join(tmpdir(), "dogfood-stt-missing.wav");
    expect(resolveSttAudio(missing)).rejects.toThrow(
      "HONKBOX_DOGFOOD_STT_WAV points at a missing file",
    );
  });
});

describe("selectPerFamily", () => {
  const entry = (over: Partial<CatalogEntry> & { slug: string; }): CatalogEntry => ({
    kind: "llm",
    ...over,
  });
  const byFamily = (entries: CatalogEntry[], opts?: SelectOptions) =>
    Object.fromEntries(selectPerFamily(entries, opts).map((d) => [d.family, d]));

  test("prefers managed-root paths over smaller HF entries", () => {
    const picked = byFamily([
      entry({
        slug: "llm:hub/tiny.gguf",
        bytes: 1_200_000,
        path: "/home/o/.cache/huggingface/hub/tiny.gguf",
      }),
      entry({
        slug: "llm:qwen2.5-0.5b.gguf",
        bytes: 491_000_000,
        path: "/home/o/.local/state/honkbox/models/llm/qwen2.5-0.5b.gguf",
      }),
    ], { dataDir: "/home/o/.local/state/honkbox" });
    expect(picked.llm?.action).toBe("run");
    expect(picked.llm?.slug).toBe("llm:qwen2.5-0.5b.gguf");
  });

  test("skips llm candidates over the smoke cap and picks the smallest under it", () => {
    const picked = byFamily([
      entry({ slug: "llm:huge.gguf", bytes: 47_000_000_000 }),
      entry({ slug: "llm:small.gguf", bytes: 300_000_000 }),
    ]);
    expect(picked.llm?.slug).toBe("llm:small.gguf");
  });

  test("reports over-size-cap when every candidate exceeds the cap", () => {
    const picked = byFamily([entry({ slug: "llm:huge.gguf", bytes: 47_000_000_000 })]);
    expect(picked.llm?.action).toBe("skip");
    expect(picked.llm?.reason).toBe("over-size-cap");
  });

  test("drops vision-projector and speculative-decoder kinds", () => {
    const picked = byFamily([
      entry({ slug: "llm:mmproj.gguf", kind: "vision-projector", bytes: 10 }),
      entry({ slug: "llm:draft.gguf", kind: "speculative-decoder", bytes: 10 }),
      entry({ slug: "llm:main.gguf", bytes: 10 }),
    ]);
    expect(picked.llm?.slug).toBe("llm:main.gguf");
  });

  test("dedupes HF snapshots by category+basename keeping the first", () => {
    const picked = byFamily([
      entry({
        slug: "llm:hub/aaa/model.gguf",
        category: "hub",
        path: "/h/aaa/model.gguf",
        bytes: 500,
      }),
      entry({
        slug: "llm:hub/bbb/model.gguf",
        category: "hub",
        path: "/h/bbb/model.gguf",
        bytes: 100,
      }),
    ]);
    // Same category+basename: first kept even though the second is smaller.
    expect(picked.llm?.slug).toBe("llm:hub/aaa/model.gguf");
  });

  test("tts picks the kokoro .pth, not a voice .pt", () => {
    const picked = byFamily([
      entry({ slug: "tts:voice.pt", kind: "tts", bytes: 500_000, path: "/m/tts/voice.pt" }),
      entry({
        slug: "tts:kokoro-v1_0.pth",
        kind: "tts",
        bytes: 327_000_000,
        path: "/m/tts/kokoro-v1_0.pth",
      }),
    ]);
    expect(picked.tts?.slug).toBe("tts:kokoro-v1_0.pth");
  });

  test("tts with only voice .pt files is unsupported-kind", () => {
    const picked = byFamily([
      entry({ slug: "tts:voice.pt", kind: "tts", bytes: 500_000, path: "/m/tts/voice.pt" }),
    ]);
    expect(picked.tts?.action).toBe("skip");
    expect(picked.tts?.reason).toBe("unsupported-kind");
  });

  test("embedding present as kind llm skips naming the [[models.entry]] remedy", () => {
    const picked = byFamily([
      entry({
        slug: "llm:bge-small.gguf",
        bytes: 133_000_000,
        capabilities: { chat: true, embeddings: false },
      }),
    ]);
    expect(picked.embedding?.action).toBe("skip");
    expect(picked.embedding?.reason).toBe("unsupported-kind");
    expect(picked.embedding?.detail).toContain("[[models.entry]]");
  });

  test("embedding runs when capabilities.embeddings is true", () => {
    const picked = byFamily([
      entry({
        slug: "llm:emb.gguf",
        bytes: 100_000_000,
        capabilities: { chat: false, embeddings: true },
      }),
    ]);
    expect(picked.embedding?.action).toBe("run");
    expect(picked.embedding?.slug).toBe("llm:emb.gguf");
  });

  test("absent families skip with reason absent", () => {
    const picked = byFamily([]);
    for (const family of ["llm", "sd", "stt", "tts", "ocr", "embedding"]) {
      expect(picked[family]?.action).toBe("skip");
      expect(picked[family]?.reason).toBe("absent");
    }
  });

  test("ocr skips feature-not-built when the engine is not compiled in", () => {
    const picked = byFamily(
      [entry({ slug: "ocr:det.rten", kind: "ocr", bytes: 2_500_000, path: "/m/ocr/det.rten" })],
      { ocrBuilt: false },
    );
    expect(picked.ocr?.reason).toBe("feature-not-built");
  });

  test("--full raises the llm cap to 2GB", () => {
    const entries = [entry({ slug: "llm:1.5gb.gguf", bytes: 1_500_000_000 })];
    expect(byFamily(entries).llm?.reason).toBe("over-size-cap");
    expect(byFamily(entries, { full: true }).llm?.action).toBe("run");
  });
});

describe("backendFlags", () => {
  test("emits real flags only for RUN families with backends", () => {
    const flags = backendFlags(selectPerFamily([
      { slug: "llm:a.gguf", kind: "llm", bytes: 100 },
      { slug: "sd:b.safetensors", kind: "sd", bytes: 100 },
    ]));
    expect(flags).toEqual([
      "--llm-backend",
      "llama-cpp",
      "--llm-model",
      "llm:a.gguf",
      "--sd-backend",
      "sd-cpp",
      "--sd-model",
      "sd:b.safetensors",
    ]);
  });
});

describe("artifact validators", () => {
  test("pngInfo reads IHDR dims and rejects non-PNG bytes", () => {
    const png = tinyPngBytes();
    expect(pngInfo(png)).toEqual({ ok: true, width: 1, height: 1 });
    expect(pngInfo(new Uint8Array([1, 2, 3])).ok).toBe(false);
    expect(pngInfo(tinyWavBytes()).ok).toBe(false);
  });

  test("isWav accepts tinyWavBytes and rejects a PNG", () => {
    expect(isWav(tinyWavBytes())).toBe(true);
    expect(isWav(tinyPngBytes())).toBe(false);
  });

  test("parseBusyRejections sums the busy-rejection series", () => {
    const metrics = [
      "# TYPE honkbox_gpu_slot_busy_rejections_total counter",
      "honkbox_gpu_slot_busy_rejections_total{reason=\"queue_full\"} 2",
      "honkbox_gpu_slot_busy_rejections_total{reason=\"no_wait\"} 1",
      "honkbox_requests_total{route=\"/v1/models\",code=\"200\"} 9",
    ].join("\n");
    expect(parseBusyRejections(metrics)).toBe(3);
    expect(parseBusyRejections("")).toBe(0);
  });

  test("queueWaitSecs reads the nested queue block", () => {
    expect(queueWaitSecs({ queue: { queue_wait_secs: 10 } })).toBe(10);
    expect(queueWaitSecs({ capabilities: { queue: { queue_wait_secs: 0 } } })).toBe(0);
    expect(queueWaitSecs({})).toBeNull();
    expect(queueWaitSecs(undefined)).toBeNull();
  });

  test("ocrBuilt detects advertised OCR engines", () => {
    expect(ocrBuilt({ recognition: { ocr: { available: true } } })).toBe(true);
    expect(ocrBuilt({ recognition: { ocr: { available: false } } })).toBe(false);
    expect(ocrBuilt({ features: { ocr: true } })).toBe(true);
    expect(ocrBuilt(null)).toBe(false);
  });

  test("legTimeoutMs follows the ANALYSIS budget", () => {
    expect(legTimeoutMs("sd")).toBe(600_000);
    expect(legTimeoutMs("llm")).toBe(180_000);
    expect(legTimeoutMs("embedding")).toBe(120_000);
  });

  test("findAshLlmSlug prefers qwen35 over qwen4", () => {
    const slug = findAshLlmSlug([
      { slug: "llm:Qwen4-35B.gguf", kind: "llm", bytes: 20_000_000_000 },
      { slug: "llm:Qwen3.5-9B.gguf", kind: "llm", bytes: 5_500_000_000 },
      { slug: "llm:other.gguf", kind: "llm", bytes: 100 },
    ]);
    expect(slug).toBe("llm:Qwen3.5-9B.gguf");
  });

  test("findAshLlmSlug skips mmproj sidecars and prefers q4_k_m mains", () => {
    const slug = findAshLlmSlug([
      { slug: "llm:hub/Qwen3.5-9B-GGUF/mmproj-Qwen3.5-9B.gguf", kind: "llm", bytes: 800_000_000 },
      { slug: "llm:hub/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf", kind: "llm", bytes: 9_500_000_000 },
      { slug: "llm:hub/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf", kind: "llm", bytes: 5_271_900_000 },
    ]);
    expect(slug).toBe("llm:hub/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf");
  });
});

describe("selectPerFamily regressions (2026-12-21 run)", () => {
  const byFamily = (entries: CatalogEntry[], opts?: SelectOptions) =>
    Object.fromEntries(selectPerFamily(entries, opts).map((d) => [d.family, d]));

  test("drops VL main weights from llm picks", () => {
    const picked = byFamily([
      {
        slug: "llm:LFM2.5-VL-450M-Q4_K_M.gguf",
        kind: "llm",
        bytes: 60,
        path: "/h/LFM2.5-VL-450M-Q4_K_M.gguf",
      },
      {
        slug: "llm:qwen2.5-0.5b.gguf",
        kind: "llm",
        bytes: 491_000_000,
        path: "/m/models/llm/qwen2.5-0.5b.gguf",
      },
    ], { dataDir: "/home/o/.local/state/honkbox" });
    expect(picked.llm?.slug).toBe("llm:qwen2.5-0.5b.gguf");
  });

  test("drops sd candidates under loras/ component paths", () => {
    const picked = byFamily([
      {
        slug: "comfy:loras/krea2/filter.safetensors",
        kind: "sd",
        bytes: 65_991,
        path: "/c/loras/krea2/filter.safetensors",
      },
      {
        slug: "comfy:checkpoints/dream.safetensors",
        kind: "sd",
        bytes: 2_000_000_000,
        path: "/c/checkpoints/dream.safetensors",
      },
    ]);
    expect(picked.sd?.slug).toBe("comfy:checkpoints/dream.safetensors");
  });

  test("symlink-length bytes never outrank a real managed file", () => {
    const picked = byFamily([
      { slug: "llm:hub/tiny.gguf", kind: "llm", bytes: 60, path: "/h/hub/models--x/tiny.gguf" },
      {
        slug: "llm:managed.gguf",
        kind: "llm",
        bytes: 491_000_000,
        path: "/d/models/llm/managed.gguf",
      },
    ], { dataDir: "/d" });
    expect(picked.llm?.slug).toBe("llm:managed.gguf");
  });

  test("snapshot sha containing e5 does not read as an embedding model", () => {
    const picked = byFamily([
      {
        slug: "llm:hub/x/snapshots/2d993c81dfdc6f41e57a9a9/Inkling-Q4.gguf",
        kind: "llm",
        bytes: 100_000_000,
        path: "/h/snapshots/2d993c81dfdc6f41e57a9a9/Inkling-Q4.gguf",
      },
    ]);
    expect(picked.embedding?.reason).toBe("absent");
  });

  test("unknown-size candidates still run when nothing is known-under-cap", () => {
    const picked = byFamily([
      { slug: "llm:hub/a.gguf", kind: "llm", bytes: 60, path: "/h/hub/a.gguf" },
    ]);
    expect(picked.llm?.action).toBe("run");
  });
});

describe("defaultDataDir", () => {
  test("mirrors server resolution: XDG_STATE_HOME else ~/.local/state", () => {
    expect(defaultDataDir({ XDG_STATE_HOME: "/xdg-state" }, "/home/o")).toBe("/xdg-state/honkbox");
    expect(defaultDataDir({}, "/home/o")).toBe("/home/o/.local/state/honkbox");
    expect(defaultDataDir({ XDG_STATE_HOME: "" }, "/home/o")).toBe("/home/o/.local/state/honkbox");
  });
});
