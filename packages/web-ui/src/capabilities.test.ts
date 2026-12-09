import { expect, test } from "bun:test";
import { capabilityLines } from "./capabilities";
import type { Capabilities } from "./gen/api-types";

function fixture(): Capabilities {
  return {
    api_version: "v1",
    server: { name: "honkbox", version: "0.1.0" },
    features: {
      vision: { built: false, models: 0n, remote_urls: false },
      controlnet: { available: false, models: 0n },
      lora: true,
      video: false,
      decisions: false,
      realtime: {
        sse: false,
        websocket: false,
        webtransport: false,
        binary_frames: false,
        datagrams: false,
      },
      vae_clip: false,
      audio_cpp: { built: false, stt_families: [], tts_families: [], diarization: [] },

      jobs: true,
      events: true,
      moe_cache: false,
      kv_quant: ["bf16", "f16", "iq4_nl", "q4_0", "q8_0"],
      spec_decoding: { enabled: false, max_draft: 0, modes: [] },
      vad: false,
      experimental_ash_sd: false,
      blender: false,
      openscad: false,
      artifact_delivery: false,
      rerank: false,
      rag: false,
      python_sidecar: false,
      fizgig: false,
      texture_postprocess: false,
      residency_control: false,
    },
    recognition: { barcode: true, ocr: { available: false, engines: [] }, face: false },
    queue: {
      gpu_slots: 1,
      queue_wait_secs: 30n,
      retry_after_secs: 5n,
      kinds: [{ kind: "sd", queue_cap: 2n, ttl_secs: 30n, reserved: false }],
    },
    formats: {
      read: ["png", "jpeg"],
      write: [{ format: "png", compression: false }],
      limits: {
        output_compression: { min: 1, max: 100, applies_to: "jpeg" },
        body_bytes: 10485760n,
      },
    },
    auth: { mode: "none" },
    image_ops: null,
    tools: null,
    external_tools: null,
    storage: null,
    texture_postprocess: null,
    nsfw: null,
    mesh: null,
    signed_urls: null,
    scopes: null,
    licenses: null,
    blender_limits: null,
    openscad_limits: null,
    command_blocks: null,
    tokenize: null,
    cancel_checkpoints: null,
    determinism: null,
    provenance: null,
    openapi: "/v1/openapi.json",
    models: "/v1/models",
  };
}

test("capability lines render the five server sections from generated types", () => {
  const lines = capabilityLines(fixture()).map((line) => line.text);
  for (const section of ["features", "recognition", "queue", "formats", "auth"]) {
    expect(lines).toContain(section);
  }
  expect(lines).toContain("queue.gpu_slots: 1");
  expect(lines).toContain("formats.read: png, jpeg");
  expect(lines).toContain("auth.mode: none");
  expect(lines).toContain("recognition.barcode: enabled");
});

test("disabled flags show the server gate instead of looking broken", () => {
  const lines = capabilityLines(fixture());
  expect(lines.find((line) => line.text.startsWith("features.video:"))).toEqual({
    text: "features.video: disabled — server reports features.video = false",
    disabled: true,
  });
  expect(lines.find((line) => line.text.startsWith("features.jobs:"))).toEqual({
    text: "features.jobs: enabled",
    disabled: false,
  });
  expect(lines.find((line) => line.text.startsWith("recognition.ocr.available:"))?.disabled).toBe(
    true,
  );
});

test("capability lines render every generated field, not just five sections", () => {
  const lines = capabilityLines(fixture()).map((line) => line.text);
  for (
    const key of [
      "image_ops",
      "tools",
      "external_tools",
      "storage",
      "texture_postprocess",
      "nsfw",
      "mesh",
      "signed_urls",
      "scopes",
      "licenses",
      "blender_limits",
      "openscad_limits",
      "command_blocks",
    ]
  ) {
    expect(lines).toContain(key);
    expect(lines).toContain(`${key}: not advertised by this server`);
  }

  expect(lines).toContain("openapi: /v1/openapi.json");
  expect(lines).toContain("models: /v1/models");
});

test("capability lines render advertised tool fidelity from the DTO", () => {
  const caps = fixture();
  caps.tools = {
    tool_choice_honored: ["auto"],
    tool_choice_clamped: ["required"],
    tool_choice_named_function_clamped: true,
    parallel_tool_calls: false,
  };

  const lines = capabilityLines(caps);
  expect(lines).toContainEqual({ text: "tools.tool_choice_honored: auto", disabled: false });
  expect(lines).toContainEqual({
    text: "tools.parallel_tool_calls: disabled — server reports tools.parallel_tool_calls = false",
    disabled: true,
  });
});

test("capability lines render the LLM feature section from generated types", () => {
  const caps = fixture();
  caps.features.spec_decoding.modes = ["mtp", "eagle3", "dflash"];
  const lines = capabilityLines(caps).map((line) => line.text);
  expect(lines).toContainEqual("features.kv_quant: bf16, f16, iq4_nl, q4_0, q8_0");
  expect(lines).toContainEqual("features.spec_decoding.max_draft: 0");
  expect(lines).toContainEqual("features.spec_decoding.modes: mtp, eagle3, dflash");

  // Compiled-out flags stay visible as the server-reported `false`, and a
  // build that wired no draft mechanism advertises none — never a guess.
  caps.features.spec_decoding.modes = [];
  const gated = capabilityLines(caps);
  expect(gated.find((line) => line.text.startsWith("features.moe_cache:"))).toEqual({
    text: "features.moe_cache: disabled — server reports features.moe_cache = false",
    disabled: true,
  });
  expect(gated.find((line) => line.text.startsWith("features.spec_decoding.enabled:"))).toEqual({
    text:
      "features.spec_decoding.enabled: disabled — server reports features.spec_decoding.enabled = false",
    disabled: true,
  });
  expect(gated.map((line) => line.text)).toContainEqual("features.spec_decoding.modes: (none)");
});
