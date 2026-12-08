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
// Exit code 0 = no findings, 1 = findings.

import { readdirSync } from "node:fs";

const ROUTES_SRC = "crates/server/src/routes.rs";
const ROUTES_DIR = "crates/server/src/routes";
const SALVO_ROUTES_DIR = "crates/server/src/salvo_routes";
const TESTS_DIR = "crates/server/tests";

/**
 * Routes whose handler refuses the request BEFORE it reaches the slot, keyed
 * by `file.rs:test_name`. The value is the marker the test must assert to
 * pin the invariant: the exemption is honored only while the pin is there, so
 * it cannot rot silently.
 */
const GATED_BEFORE_SLOT: Record<string, string> = {
  // The chat route gates on the model capability before it registers a job
  // or acquires the slot, so the request never touches the ledger.
  "embeddings.rs:embeddings_model_refused_by_chat_completions": "x-job-id",
  // The transcribe route validates the model before it registers a job.
  "models.rs:transcribe_validates_model_first": "x-job-id",
  // The synthesize route checks the input cap before it registers a job.
  "audio.rs:synthesize_input_over_cap_is_rejected": "x-job-id",
  // The blender route refuses a malformed manifest, an unknown stage op, an
  // unstored mesh, a wrong digest and a missing engine BEFORE it registers a
  // request never reaches the ledger.
  "blender_jobs.rs:the_request_shape_is_checked_before_the_store": "x-job-id",
  "blender_jobs.rs:an_unstored_mesh_is_a_404": "x-job-id",
  "blender_jobs.rs:a_digest_mismatch_is_a_400": "x-job-id",
  "blender_jobs.rs:without_an_engine_the_route_is_a_named_501": "x-job-id",
  // The image-ops blender entry refuses an unknown stage `op` during request
  // deserialization, before any job is registered or the slot is touched.
  "image_ops.rs:unknown_blender_stage_op_is_a_named_400": "x-job-id",
  // The openscad handler rejects a malformed JSON body during request
  // parsing, before a job is registered or the slot is touched (the test
  // pins the absent X-Job-Id).
  "salvo_middleware.rs:salvo_openscad_malformed_json_uses_the_typed_error_envelope": "x-job-id",
  // The prepare gate refuses a model whose download is still in flight
  // BEFORE resolution, admission or registration; the test pins the
  // absent X-Job-Id and the empty /v1/jobs registry.
  "download_contract_http.rs:prepare_gate_refuses_downloading_slug_before_any_job": "x-job-id",
  "recognition.rs:barcode_round_trip_recovers_payload": "x-job-id",
  "recognition.rs:unknown_engine_is_a_named_501": "x-job-id",
  "recognition.rs:vlm_engine_without_vision_model_is_named_501": "x-job-id",
  "recognition.rs:no_barcode_is_a_clean_empty_result": "x-job-id",
  "recognition.rs:invalid_requests_carry_named_codes": "x-job-id",
  "recognition.rs:undecodable_container_is_invalid_input": "x-job-id",
  "recognition.rs:unserved_kind_is_named_501_matching_capabilities": "x-job-id",
  "recognition.rs:face_kind_without_wired_backend_is_named_501_matching_capabilities": "x-job-id",
  // Panorama validation and storage checks refuse before a ledger job or slot.
  "location_panorama.rs:invalid_requests_are_named_400s": "x-job-id",
  "location_panorama.rs:no_data_dir_is_a_named_503": "x-job-id",
  // Face consent is denied before recognition registers a job or slot.
  "policy_decisions.rs:face_consent_denial_is_recorded_with_its_named_reason": "x-job-id",
};

const FN_RE = /^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)/gm;
const CALL_RE = /\b([a-z_][A-Za-z0-9_]*)\s*\(/g;
const STR_RE = /"(?:[^"\\]|\\.)*"/g;
const SALVO_PATH_RE = /Router::with_path\(\s*"([^"]+)"\s*\)/g;
const SALVO_VERB_RE = /^\s*\.\s*(?:get|post|put|delete|patch)\s*\(\s*([A-Za-z0-9_:]+)/;
const ACQUIRE_RE = /admission::acquire\(/g;
const RESOURCE_KIND_RE = /ResourceKind::([A-Za-z]+)/;

/** Blank out comments and string literals (or comments only). */
function blank(src: string, keepStrings: boolean): string {
  let out = "";
  let i = 0;
  const n = src.length;
  while (i < n) {
    const c = src[i]!;
    if (c === "/" && src[i + 1] === "/") {
      // Keep the length: the cleaned text is sliced with the SAME offsets as
      // the original, so a dropped character would shift every body.
      while (i < n && src[i] !== "\n") {
        out += " ";
        i++;
      }

      continue;
    }

    if (c === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }

      out += "  ";
      i += 2;
      continue;
    }

    if (c === "\"") {
      const m = STR_RE.exec(src.slice(i));
      STR_RE.lastIndex = 0;
      if (m) {
        out += keepStrings ? m[0] : " ".repeat(m[0].length);
        i += m[0].length;
        continue;
      }
    }

    out += c;
    i++;
  }

  return out;
}

/** Index just past the pair opened at `start` (`(` or `[`). */
function matchPair(src: string, start: number): number {
  const opener = src[start]!;
  const closer = opener === "(" ? ")" : "]";
  let depth = 0;
  let i = start;
  while (i < src.length) {
    const c = src[i]!;
    if (c === "\"") {
      const m = STR_RE.exec(src.slice(i));
      STR_RE.lastIndex = 0;
      if (m) {
        i += m[0].length;
        continue;
      }
    }

    if (c === opener) depth++;
    else if (c === closer) {
      depth--;
      if (depth === 0) return i + 1;
    }

    i++;
  }

  return src.length;
}

/** Remove assertion macro bodies and `for x in [...]` route lists. */
function stripDocContext(src: string): string {
  let out = "";
  let i = 0;
  // Sticky: the pattern must match AT the cursor, not anywhere after it.
  const assert = /\bassert(?:_eq|_ne|_matches)?!\s*\(/y;
  const forList = /\bfor\s+[A-Za-z_][A-Za-z0-9_]*\s+in\s*\[/y;
  while (i < src.length) {
    // Sticky regexes keep `lastIndex` across calls; reset so each match must
    // start AT the cursor.
    assert.lastIndex = 0;
    forList.lastIndex = 0;
    const m = assert.exec(src.slice(i)) ?? forList.exec(src.slice(i));
    if (m) {
      const end = matchPair(src, i + m[0].length - 1);
      out += " ".repeat(end - i);
      i = end;
      continue;
    }

    out += src[i];
    i++;
  }

  return out;
}

interface FnItem {
  name: string;
  body: string;
  clean: string;
  attrs: string;
}

/** Every `fn` item in a Rust source file, with its brace-matched body. */
function fnItems(src: string): Map<string, FnItem> {
  const clean = blank(src, false);
  const out = new Map<string, FnItem>();
  FN_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = FN_RE.exec(clean)) !== null) {
    const name = m[1]!;
    const open = clean.indexOf("{", m.index + m[0].length);
    if (open === -1) continue;
    let depth = 0;
    let j = open;
    for (; j < clean.length; j++) {
      if (clean[j] === "{") depth++;
      else if (clean[j] === "}") {
        depth--;
        if (depth === 0) break;
      }
    }

    const head = clean.slice(Math.max(0, m.index - 200), m.index);
    const attrs = [...head.matchAll(/#\[([A-Za-z0-9_:]+)\]/g)].pop()?.[1] ?? "";
    out.set(name, { name, body: src.slice(open, j + 1), clean: clean.slice(open, j + 1), attrs });
  }

  return out;
}

/** The identifiers called from a body, plus `module::handler` qualified calls. */
function callees(clean: string): Set<string> {
  const out = new Set([...clean.matchAll(CALL_RE)].map((m) => m[1]!));
  for (const m of clean.matchAll(/\b([a-z_][A-Za-z0-9_]*)::([a-z_][A-Za-z0-9_]*)\s*\(/g)) {
    out.add(`${m[1]}::${m[2]}`);
  }

  return out;
}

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
  // adapters in `salvo_routes/*.rs` wrap them under the same names.
  // Merge every module so plain names still resolve, and keep a qualified
  // `module::name` map for the adapters' full-path delegations (a salvo
  // wrapper shares its wrapped handler's plain name).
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

    if (!gpu) {
      for (const callee of callees(fn.clean)) {
        const target = fns.get(callee) ?? qfns.get(callee);
        if (target && resolvesItem(callee, target, seen)) {
          gpu = true;
          break;
        }
      }
    }

    acquiresGpu.set(key, gpu);
    return gpu;
  };

  const resolves = (name: string): boolean => {
    // A verb handler may carry a full crate path; the map keys stop at the
    // owning module, so resolve against the last `::` segment.
    const key = name.includes("::") ? name.slice(name.lastIndexOf("::") + 2) : name;
    const fn = fns.get(key) ?? qfns.get(key);
    return fn !== undefined && resolvesItem(key, fn, new Set());
  };

  // The handler travels WITH its route: the two lists are printed as
  // pairs, so de-duplicating and sorting them apart would print a route
  // next to the wrong handler.
  const byUri = new Map<string, string>();
  // Salvo batch routers: `Router::with_path("URI").verb(handler)` chains in
  // `salvo_routes/*.rs`. Scan every with_path occurrence independently; a
  // verb handler may be qualified (`image_ops_route::post_image_ops_endpoint`).
  for (const { src } of sources) {
    SALVO_PATH_RE.lastIndex = 0;
    let sm: RegExpExecArray | null;
    while ((sm = SALVO_PATH_RE.exec(src)) !== null) {
      const uri = sm[1]!;
      const open = src.indexOf("(", sm.index); // with_path's own paren
      // matchPair returns the index just past the closer.
      let rest = src.slice(matchPair(src, open));
      for (;;) {
        const vm = SALVO_VERB_RE.exec(rest);
        if (!vm) break;
        const name = vm[1]!;
        if (resolves(name)) {
          byUri.set(uri, name);
          break;
        }
        // Consume the whole verb call so a following `.post(...)` or
        // `.delete(...)` on the same Router::with_path chain stays visible.
        const verbOpen = rest.indexOf("(", vm.index);
        rest = rest.slice(matchPair(rest, verbOpen));
      }
    }
  }

  const pairs = [...byUri.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1));
  return {
    uris: pairs.map(([uri]) => uri),
    handlers: pairs.map(([, handler]) => handler),
  };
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
    if (!own.gpu) continue;
    if (own.locked) continue;

    const key = `${path.split("/").pop()}:${fn.name}`;
    const pin = GATED_BEFORE_SLOT[key];
    if (pin !== undefined) {
      if (fn.body.includes(pin)) continue;
      findings.push(`${key} — exemption lost: the no-slot invariant is no longer pinned`);
    } else {
      findings.push(`${key} — unserialized GPU request`);
    }
  }

  return findings;
}

const routesSrc = await Bun.file(ROUTES_SRC).text();
const routeFiles = readdirSync(ROUTES_DIR)
  .filter((file) => file.endsWith(".rs"))
  .sort();

const salvoFiles = readdirSync(SALVO_ROUTES_DIR)
  .filter((file) => file.endsWith(".rs"))
  .sort();

const routeSources = [
  { module: "routes", src: routesSrc },
  ...(await Promise.all(
    routeFiles.map(async (file) => ({
      module: file.replace(/.rs$/, ""),
      src: await Bun.file(`${ROUTES_DIR}/${file}`).text(),
    })),
  )),
  ...(await Promise.all(
    salvoFiles.map(async (file) => ({
      module: file.replace(/.rs$/, ""),
      src: await Bun.file(`${SALVO_ROUTES_DIR}/${file}`).text(),
    })),
  )),
];

const { uris, handlers } = gpuRoutes(routeSources);
if (uris.length === 0) {
  console.error("honkbox gpu-slot audit: no GPU-contending route derived — the parser is broken");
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
