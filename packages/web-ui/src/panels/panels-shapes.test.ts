import { describe, expect, test } from "bun:test";
import type {
  BlockDescriptor,
  ExternalTool,
  GenerationRecord,
  MachineHardwareProfile,
  ManagedApp,
  ModelFitReport,
  QueueSnapshot,
  RunningModel,
  ScenarioDescriptor,
} from "../gen/api-types";
import { appLines } from "./apps";
import { blockLines } from "./blocks";
import { externalToolsLine } from "./external-tools";
import { recordLines } from "./job-records";
import { parseMetrics } from "./metrics";
import { fitLines, profileLine } from "./model-fit";
import { queueLines, queueSummary } from "./queue";
import { runningLines } from "./running";
import { scenarioLines } from "./scenarios";

describe("parseMetrics", () => {
  test("keeps labelled samples and skips comments and help text", () => {
    const text = [
      "# HELP honkbox_requests_total requests",
      "# TYPE honkbox_requests_total counter",
      "honkbox_requests_total{route=\"/health\",code=\"200\"} 3",
      "honkbox_build_info{version=\"0.1.0\"} 1",
      "honkbox_gpu_slots 2",
      "",
    ].join("\n");

    expect(parseMetrics(text)).toEqual([
      { name: "honkbox_requests_total", labels: "route=\"/health\",code=\"200\"", value: 3 },
      { name: "honkbox_build_info", labels: "version=\"0.1.0\"", value: 1 },
      { name: "honkbox_gpu_slots", labels: "", value: 2 },
    ]);
  });

  test("ignores lines without a numeric value", () => {
    expect(parseMetrics("not_a_metric\nhonkbox_x abc\n")).toEqual([]);
  });

  test("parses a label value containing spaces", () => {
    expect(parseMetrics("m{path=\"/tmp/a b\"} 7")).toEqual([
      { name: "m", labels: "path=\"/tmp/a b\"", value: 7 },
    ]);
  });

  test("parses multiple label values containing spaces", () => {
    expect(parseMetrics("k{a=\"x y\",b=\"z\"} 1.5")).toEqual([
      { name: "k", labels: "a=\"x y\",b=\"z\"", value: 1.5 },
    ]);
  });

  test("never throws on malformed exposition text", () => {
    expect(parseMetrics("garbage {unclosed\nx{a=} 1\n\n###\nno_value_here")).toEqual([
      { name: "x", labels: "a=", value: 1 },
    ]);
  });

  test("keeps quoted label values containing spaces", () => {
    expect(parseMetrics("m{path=\"/tmp/a b\"} 7")).toEqual([
      { name: "m", labels: "path=\"/tmp/a b\"", value: 7 },
    ]);
    expect(parseMetrics("k{a=\"x y\",b=\"z\"} 1.5")).toEqual([
      { name: "k", labels: "a=\"x y\",b=\"z\"", value: 1.5 },
    ]);
  });

  test("honours escapes and literal braces inside quoted label values", () => {
    expect(parseMetrics("e{msg=\"say \\\"hi\\\" there\"} 2")).toEqual([
      { name: "e", labels: "msg=\"say \\\"hi\\\" there\"", value: 2 },
    ]);
    expect(parseMetrics("g{v=\"}\"} 3")).toEqual([{ name: "g", labels: "v=\"}\"", value: 3 }]);
  });

  test("skips unterminated quotes and non-finite values, keeps brace-less lines", () => {
    expect(
      parseMetrics(
        "bad{a=\"1 2\nfoo_bar 1\nbaz 2.5\n# HELP x\n\nup{instance=\"a\"} 1\nNaN_metric NaN",
      ),
    ).toEqual([
      { name: "foo_bar", labels: "", value: 1 },
      { name: "baz", labels: "", value: 2.5 },
      { name: "up", labels: "instance=\"a\"", value: 1 },
    ]);
  });
});

describe("externalToolsLine", () => {
  test("names the unavailable reason and the probed capabilities", () => {
    expect(
      externalToolsLine({
        id: "blender",
        version: "4.2",
        capabilities: ["op:render"],
        devices: ["cpu"],
        available: true,
        unavailable: null,
      }),
    ).toBe("blender · available · version 4.2 · caps op:render · devices cpu");
  });

  test("shows why a tool cannot serve", () => {
    expect(
      externalToolsLine({
        id: "comfyui",
        version: null,
        capabilities: [],
        devices: [],
        available: false,
        unavailable: "not installed",
      }),
    ).toBe("comfyui · unavailable (not installed)");
  });
});

describe("queue shaping", () => {
  const snapshot = {
    jobs: [{
      id: "job_1",
      kind: "chat",
      model: "llm:local",
      state: "queued",
      position: 0,
      ttl_secs: 30n,
    }],
    gpu_slots: 1n,
    queued: 1n,
    queue_wait_secs: 20n,
    resources: {
      capacities: { gpu_slots: 1, vram_bytes: null, ram_bytes: null, cpu_threads: null },
      committed: { gpu_slots: 0n, vram_bytes: 0n, ram_bytes: 0n, cpu_threads: 0n },
      per_kind: [],
    },
  };

  test("summary counts slots and waiters", () => {
    expect(queueSummary(snapshot)).toBe("gpu slots 1 · queued 1 · wait bound 20s");
  });

  test("unadmitted tickets have no id", () => {
    expect(queueLines(snapshot)[0]).toBe(
      "#0 chat · llm:local · queued · ttl 30s · job_1",
    );
    expect(queueLines({ ...snapshot, jobs: [{ ...snapshot.jobs[0]!, id: null }] })[0]).toContain(
      "unadmitted",
    );
  });
});

describe("appLines", () => {
  test("shows state, endpoint and failure reason", () => {
    expect(
      appLines([{
        id: "comfyui",
        state: "failed",
        launch: "path",
        resource_kind: "comfy",
        endpoint: null,
        version: null,
        error: "spawn failed",
        prompt_cache: null,
      }]),
    ).toEqual(["comfyui · failed · path · comfy · error: spawn failed"]);
  });
});

describe("runningLines", () => {
  test("pinned entries have no ttl", () => {
    expect(
      runningLines([{
        model: "llm:local",
        state: "running",
        ttl_secs: null,
        pinned: true,
        weights_bytes: 1024n,
        projector_bytes: null,
        kv_bytes: null,
        scratch_bytes: null,
        ram_bytes: null,
        total_bytes: null,
        measured: false,
        demand_source: null,
        eviction_reason: null,
      }]),
    ).toEqual(["llm:local · running · pinned · weights 1.0 KiB"]);
  });
});

describe("blockLines", () => {
  test("names the missing requirements when unavailable", () => {
    const line = blockLines([{
      id: "image.generate",
      version: "1",
      sha256: "0".repeat(64),
      title: "Generate an image",
      description: "",
      inputs: [],
      outputs: [],
      effects: [],
      resource_profile: "",
      requirements: [],
      retryable: false,
      cancellable: false,
      limits: {},
      verification: { state: "registered" },
      availability: {
        available: false,
        state: "registered",
        missing_requirements: ["sd_pipeline"],
      },
    }])[0];

    expect(line).toBe(
      "image.generate@1 · Generate an image · registered · unavailable (sd_pipeline)",
    );
  });
});

describe("scenarioLines", () => {
  test("lists the pinned blocks of the scenario", () => {
    const line = scenarioLines([{
      id: "image.basic",
      version: "1",
      sha256: "0".repeat(64),
      title: "Basic image",
      description: "",
      blocks: [{ id: "image.generate", version: "1" }],
      slots: [],
      outputs: [],
      resource_envelope: "",
      verification: { state: "registered" },
      availability: { available: true, state: "runtime_available" },
    }])[0];

    expect(line).toBe(
      "image.basic@1 · Basic image · registered · available · blocks: image.generate@1",
    );
  });
});

describe("fit and record shaping", () => {
  test("profile line names the machine and its budgets", () => {
    expect(
      profileLine({
        accelerator: "cpu_only",
        cpu_arch: "x86_64",
        cpu_cores: 8,
        vram_bytes: null,
        total_ram_bytes: 8589934592n,
        available_ram_bytes: null,
        unified_memory: false,
      }),
    ).toBe("cpu_only · x86_64 · 8 cores · no vram budget · ram 8.0 GiB");
  });

  test("fit line states the verdict and its byte floor", () => {
    expect(
      fitLines([{
        slug: "qwen",
        fit_level: "good",
        run_mode: "gpu",
        confidence: "measured",
        required_bytes: 1024n,
        available_bytes: null,
        vram_budget_bytes: null,
        ram_budget_bytes: null,
        recommended_quant: null,
        recommended_context: null,
        assumptions: [],
        reasons: [],
      }])[0],
    ).toBe("qwen · good · gpu · measured · needs 1.0 KiB");
  });

  test("record line states the seed", () => {
    expect(
      recordLines([{
        id: "bundle_1",
        prompt: "hi",
        seed: 7n,
        model_slug: "sd",
        model_sha256: null,
        engine_version: null,
        inputs_sha256: "a".repeat(64),
        determinism_profile: null,
      }])[0],
    ).toBe("bundle_1 · sd · seed 7");
  });
});

/** Degenerate fixtures: DTO fields a stale or partial server response may omit. */
describe("missing or unknown DTO fields never render undefined or NaN", () => {
  const noBadText = (lines: (string | undefined)[]): void => {
    for (const line of lines) {
      expect(line).toBeDefined();
      expect(line!).not.toContain("undefined");
      expect(line!).not.toContain("NaN");
    }
  };

  test("queue summary and ticket lines fall back to stable placeholders", () => {
    const snapshot = {
      jobs: [{
        id: undefined,
        kind: "chat",
        model: undefined,
        state: undefined,
        position: undefined,
        ttl_secs: undefined,
      }],
      gpu_slots: undefined,
      queued: undefined,
      queue_wait_secs: undefined,
    } as unknown as QueueSnapshot;

    expect(queueSummary(snapshot)).toBe("gpu slots 0 · queued 0 · wait bound 0s");
    const lines = queueLines(snapshot);
    noBadText(lines);
    expect(lines[0]).toBe("#0 chat · unknown · ttl 0s · unadmitted");
  });

  test("profile and fit lines fall back for absent fields and unknown enums", () => {
    const profile = {
      accelerator: undefined,
      cpu_arch: undefined,
      cpu_cores: null,
      vram_bytes: null,
      total_ram_bytes: null,
      unified_memory: false,
    } as unknown as MachineHardwareProfile;
    noBadText([profileLine(profile)]);
    expect(profileLine(profile)).toBe("unknown · ? · ? cores · no vram budget · ram unknown");

    const report = {
      slug: "mystery",
      fit_level: "some_future_band",
      run_mode: undefined,
      confidence: undefined,
      required_bytes: undefined,
      available_bytes: null,
    } as unknown as ModelFitReport;
    const lines = fitLines([report]);
    noBadText(lines);
    // A present but unknown enum value still renders verbatim.
    expect(lines[0]).toBe("mystery · some_future_band · unknown · unknown · needs 0 B");
  });

  test("record lines fall back for absent identity fields", () => {
    const record = {
      id: "bundle_9",
      model_slug: undefined,
      seed: undefined,
      engine_version: null,
      determinism_profile: null,
    } as unknown as GenerationRecord;
    const lines = recordLines([record]);
    noBadText(lines);
    expect(lines[0]).toBe("bundle_9 · ? · seed 0");
  });

  test("running lines fall back for absent state fields", () => {
    const model = {
      model: "llm:local",
      state: undefined,
      ttl_secs: null,
      pinned: true,
      weights_bytes: null,
      kv_bytes: null,
    } as unknown as RunningModel;
    const lines = runningLines([model]);
    noBadText(lines);
    expect(lines[0]).toBe("llm:local · unknown · pinned");
  });

  test("block lines fall back for absent identity and verification", () => {
    const block = {
      id: "image.generate",
      version: undefined,
      title: undefined,
      verification: undefined,
      availability: { available: false, state: "registered", missing_requirements: undefined },
    } as unknown as BlockDescriptor;
    const lines = blockLines([block]);
    noBadText(lines);
    expect(lines[0]).toBe("image.generate@? · ? · unknown · unavailable (requirements missing)");
  });

  test("scenario lines fall back when the block list is absent", () => {
    const scenario = {
      id: "image.basic",
      version: "1",
      title: undefined,
      blocks: undefined,
      verification: undefined,
      availability: undefined,
    } as unknown as ScenarioDescriptor;
    const lines = scenarioLines([scenario]);
    noBadText(lines);
    expect(lines[0]).toBe("image.basic@1 · ? · unknown · blocks: ");
  });

  test("app lines fall back for absent identity and launch fields", () => {
    const app = {
      id: undefined,
      state: "ready",
      launch: undefined,
      resource_kind: undefined,
      endpoint: undefined,
      version: undefined,
      error: undefined,
    } as unknown as ManagedApp;
    const lines = appLines([app]);
    noBadText(lines);
    expect(lines[0]).toBe("? · ready · unknown · unknown");
  });

  test("external tool lines fall back when probe arrays are absent", () => {
    const tool = {
      id: "blender",
      version: undefined,
      capabilities: undefined,
      devices: undefined,
      available: false,
      unavailable: undefined,
    } as unknown as ExternalTool;
    const line = externalToolsLine(tool);
    noBadText([line]);
    expect(line).toBe("blender · unavailable");
  });

  test("metrics parsing skips malformed lines instead of throwing", () => {
    const samples = parseMetrics("junk line\nbroken{unterminated 5\nbad_metric not_a_number 3");
    noBadText(samples.map((sample) => `${sample.name} ${sample.value}`));
    expect(samples).toEqual([]);
  });
});
