import { describe, expect, test } from "bun:test";
import { appLines } from "./apps";
import { blockLines } from "./blocks";
import { externalToolsLine } from "./external-tools";
import { parseMetrics } from "./metrics";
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
