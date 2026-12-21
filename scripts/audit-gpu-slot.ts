#!/usr/bin/env bun
// Audit the server test suites for GPU-slot serialization gaps.
//
// The residency ledger's GPU slot is ONE process-global counter
// (`capacities.gpu_slots = 1`), so two tests that both take a GPU lease
// race: the loser gets a 429 (or blocks on the admission queue). Every
// test binary therefore serializes its GPU requests on a per-binary lock.
//
// This script is the gate that keeps that contract from rotting:
//
//   - the GPU-contending route list is DERIVED from the salvo
//     `Router::with_path(...)` chains in `crates/server/src/salvo_routes/`;
//     a route whose handler acquires a non-`Rag` resource kind takes a GPU
//     slot; `Rag` demand is `gpu_slots: 0`, so it never contends), so a new
//     GPU route is covered the moment it is mounted;
//   - for every `#[tokio::test]`, it asks whether the test issues a request
//     to one of those routes (directly or through a helper) and whether it
//     serializes (holds a lock, directly or through a helper);
//   - an unserialized GPU request fails the build.
//
// Detection notes:
//   - A GPU route counts as requested when its URI string appears in the
//     function body OUTSIDE assertion macros and `for x in [...]` route lists
//     (those document the OpenAPI document, they are not calls). This catches
//     both `.uri("/v1/...")` and `raw_post(app, "/v1/...", ...)`.
//   - Helpers are resolved transitively: a helper that calls a locked helper
//     is locked; a helper that calls a GPU-requesting helper requests the GPU.
//   - The lock check is deliberately broad (any `.lock()` call counts): a
//     false positive would block every developer's build, so the gate biases
//     toward missing a gap over inventing one.
//
// Exit code 0 = no findings, 1 = findings, 2 = bad usage (`--help` prints usage).

import { object } from "@optique/core/constructs";
import { readdirSync } from "node:fs";
import { runCli } from "./lib/cli";
import { blank, callees, type FnItem, fnItems, matchPair, stripDocContext } from "./lib/rust-text";

const ROUTES_SRC = "crates/server/src/routes.rs";
const ROUTES_DIR = "crates/server/src/routes";
const SALVO_ROUTES_DIR = "crates/server/src/salvo_routes";
const TESTS_DIR = "crates/server/tests";
const PIN = "x-job-id";

/**
 * Routes whose handler refuses the request BEFORE it reaches the slot, keyed
 * by test file; each listed test must pin the no-slot invariant marker (the
 * absence of `X-Job-Id`) or the exemption is lost. The chat/transcribe/
 * synthesize/blender/image-ops/openscad/prepare/recognition/panorama/consent
 * handlers all validate or refuse before a ledger job or slot is touched.
 */
const PINNED_NO_SLOT: Record<string, string[]> = {
  "embeddings.rs": ["embeddings_model_refused_by_chat_completions"],
  "models.rs": [
    "transcribe_validates_model_first",
    "chat_stream_prefix_layout_checksum_mismatch_is_409",
  ],
  "audio.rs": ["synthesize_input_over_cap_is_rejected"],
  "blender_jobs.rs": [
    "the_request_shape_is_checked_before_the_store",
    "an_unstored_mesh_is_a_404",
    "a_digest_mismatch_is_a_400",
    "without_an_engine_the_route_is_a_named_501",
    "model_formats_gate_rejects_truncated_glb_before_the_engine",
    "model_formats_gate_writes_sidecar_for_accepted_glb",
  ],
  "image_ops.rs": ["unknown_blender_stage_op_is_a_named_400"],
  "salvo_middleware.rs": ["salvo_openscad_malformed_json_uses_the_typed_error_envelope"],
  "download_contract_http.rs": ["prepare_gate_refuses_downloading_slug_before_any_job"],
  "recognition.rs": [
    "barcode_round_trip_recovers_payload",
    "unknown_engine_is_a_named_501",
    "vlm_engine_without_vision_model_is_named_501",
    "no_barcode_is_a_clean_empty_result",
    "invalid_requests_carry_named_codes",
    "undecodable_container_is_invalid_input",
    "unserved_kind_is_named_501_matching_capabilities",
    "face_kind_without_wired_backend_is_named_501_matching_capabilities",
  ],
  "location_panorama.rs": ["invalid_requests_are_named_400s", "no_data_dir_is_a_named_503"],
  "policy_decisions.rs": ["face_consent_denial_is_recorded_with_its_named_reason"],
  "geometry_screen_wire.rs": [
    "sidecar_carries_geometry_screening_for_a_screened_mesh",
    "degenerate_mesh_records_rejections_and_is_still_accepted",
    "sidecar_carries_geometry_screening_for_a_screened_ply",
    "degenerate_ply_records_rejections_and_is_still_accepted",
  ],
  "mesh_provider_manifest.rs": ["manifest_lists_ids_kinds_and_admitting_routes_only"],
  "error_envelope.rs": [
    "generation_mount_bad_json_is_envelope_400",
    "fizgig_train_bad_json_is_envelope_400",
  ],
};

const GATED_BEFORE_SLOT = new Map<string, string>(
  Object.entries(PINNED_NO_SLOT).flatMap(([file, tests]) =>
    tests.map((name) => [`${file}:${name}`, PIN] as const)
  ),
);

const SALVO_PATH_RE = /Router::with_path\(\s*"([^"]+)"\s*\)/g;
const SALVO_VERB_RE = /^\s*\.\s*(?:get|post|put|delete|patch)\s*\(\s*([A-Za-z0-9_:]+)/;
const ACQUIRE_RE = /admission::acquire\(/g;
const RESOURCE_KIND_RE = /ResourceKind::([A-Za-z]+)/;

/**
 * The GPU-contending routes, derived from the server source: a route whose
 * handler (or a handler it calls) acquires a non-`Rag` resource kind takes a
 * GPU slot. `Rag` demand is `gpu_slots: 0` (`Demand::for_kind`), so it never
 * contends with the shared slot.
 */
function gpuRoutes(sources: { module: string; src: string; }[]): {
  uris: string[];
  handlers: string[];
} {
  // Handlers live in `routes/*.rs` after the size-lint split; the salvo
  // adapters in `salvo_routes/*.rs` wrap them under the same names. Merge
  // every module so plain names still resolve, and keep a qualified
  // `module::name` map for the adapters' full-path delegations.
  const fns = new Map<string, FnItem>();
  const qfns = new Map<string, FnItem>();
  for (const { module, src } of sources) {
    for (const [name, item] of fnItems(src)) {
      fns.set(name, item);
      qfns.set(`${module}::${name}`, item);
    }
  }

  const acquiresGpu = new Map<string, boolean>();
  const resolvesItem = (key: string, fn: FnItem, seen: Set<string>): boolean => {
    const cached = acquiresGpu.get(key);
    if (cached !== undefined) return cached;
    if (seen.has(key)) return false;
    seen.add(key);
    let gpu = false;
    // The resource kind is named inside the acquire call, after the
    // argument: `admission::acquire(honkbox_residency::ResourceKind::Llm)`.
    for (const m of fn.clean.matchAll(ACQUIRE_RE)) {
      const kind = RESOURCE_KIND_RE.exec(fn.clean.slice(m.index, m.index + 160))?.[1];
      if (kind !== undefined && kind !== "Rag") gpu = true;
    }

    for (const callee of callees(fn.clean)) {
      const target = fns.get(callee) ?? qfns.get(callee);
      if (target && !gpu && resolvesItem(callee, target, seen)) gpu = true;
    }

    acquiresGpu.set(key, gpu);
    return gpu;
  };

  const resolves = (name: string): boolean => {
    // A verb handler may carry a full crate path; resolve to the owning module.
    const key = name.includes("::") ? name.slice(name.lastIndexOf("::") + 2) : name;
    const fn = fns.get(key) ?? qfns.get(key);
    return fn !== undefined && resolvesItem(key, fn, new Set());
  };

  // The handler travels WITH its route: the two lists are printed as pairs,
  // so de-duplicating and sorting them apart would print a route next to the
  // wrong handler. Salvo batch routers: `Router::with_path("URI").verb(fn)`;
  // scan every with_path occurrence independently, consuming each verb call
  // so a following verb on the same chain stays visible.
  const byUri = new Map<string, string>();
  for (const { src } of sources) {
    SALVO_PATH_RE.lastIndex = 0;
    let sm: RegExpExecArray | null;
    while ((sm = SALVO_PATH_RE.exec(src)) !== null) {
      let rest = src.slice(matchPair(src, src.indexOf("(", sm.index)));
      for (;;) {
        const vm = SALVO_VERB_RE.exec(rest);
        if (!vm) break;
        if (resolves(vm[1]!)) {
          byUri.set(sm[1]!, vm[1]!);
          break;
        }

        rest = rest.slice(matchPair(rest, rest.indexOf("(", vm.index)));
      }
    }
  }

  const pairs = [...byUri.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1));
  return { uris: pairs.map(([uri]) => uri), handlers: pairs.map(([, handler]) => handler) };
}

/** Findings for one test file. */
async function auditFile(path: string, uris: readonly string[]): Promise<string[]> {
  const src = await Bun.file(path).text();
  const fns = fnItems(src);
  const findings: string[] = [];

  const resolves = (name: string, seen: Set<string>): { gpu: boolean; locked: boolean; } => {
    if (seen.has(name)) return { gpu: false, locked: false };
    seen.add(name);
    const fn = fns.get(name);
    if (!fn) return { gpu: false, locked: false };
    let gpu = uris.some((u) => stripDocContext(blank(fn.body, true)).includes(u));
    let locked = /\.lock\s*\(\s*\)/.test(fn.clean);
    for (const callee of callees(fn.clean)) {
      if (!fns.has(callee)) continue;
      const r = resolves(callee, seen);
      gpu = gpu || r.gpu;
      locked = locked || r.locked;
    }

    return { gpu, locked };
  };

  for (const fn of fns.values()) {
    if (fn.attrs !== "tokio::test" && fn.attrs !== "test") continue;
    const own = resolves(fn.name, new Set());
    if (!own.gpu || own.locked) continue;

    const key = `${path.split("/").pop()}:${fn.name}`;
    const pin = GATED_BEFORE_SLOT.get(key);
    if (pin !== undefined) {
      if (fn.body.includes(pin)) continue;
      findings.push(`${key} — exemption lost: the no-slot invariant is no longer pinned`);
    } else {
      findings.push(`${key} — unserialized GPU request`);
    }
  }

  return findings;
}

if (import.meta.main) {
  runCli(object({}), {
    programName: "bun scripts/audit-gpu-slot.ts",
    errorExitCode: 2,
  });

  await main();
}

/** Audit every server test harness against the GPU routes derived from source. */
async function main(): Promise<void> {
  const rustSources = (dir: string) =>
    Promise.all(
      readdirSync(dir).sort().filter((file) => file.endsWith(".rs")).map(async (file) => ({
        module: file.replace(/.rs$/, ""),
        src: await Bun.file(`${dir}/${file}`).text(),
      })),
    );

  const routeSources = [
    { module: "routes", src: await Bun.file(ROUTES_SRC).text() },
    ...await rustSources(ROUTES_DIR),
    ...await rustSources(SALVO_ROUTES_DIR),
  ];

  const { uris, handlers } = gpuRoutes(routeSources);
  if (uris.length === 0) {
    console.error("honkbox gpu-slot audit: no GPU-contending route derived — parser broken");
    process.exit(1);
  }

  console.log(`GPU-contending routes derived from ${ROUTES_SRC} + ${SALVO_ROUTES_DIR}:`);
  uris.forEach((uri, i) => console.log(`  ${uri} (${handlers[i] ?? "?"})`));

  // The per-file audits are independent and read-only: their reads run
  // concurrently, and the (fast, CPU-bound) parsing stays on this thread.
  const files = readdirSync(TESTS_DIR).sort().filter((file) => file.endsWith(".rs"));
  const findings = (await Promise.all(files.map((file) => auditFile(`${TESTS_DIR}/${file}`, uris))))
    .flat();

  if (findings.length > 0) {
    console.error("\nGPU-SLOT SERIALIZATION FINDINGS:");
    for (const f of findings) console.error(`  ${f}`);
    console.error("\nserialize the request on a per-binary lock (SLOT_LOCK / OP_LOCK), or pin the");
    console.error("no-slot invariant in GATED_BEFORE_SLOT and assert it in the test");
    process.exit(1);
  }

  console.log("\nOK: every GPU-requesting test is serialized by a lock");
}
