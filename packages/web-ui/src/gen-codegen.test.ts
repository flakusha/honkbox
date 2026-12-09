import { expect, test } from "bun:test";
import { fileURLToPath } from "node:url";
import openapi from "./gen/openapi.json";

const doc = openapi as unknown as {
  openapi: string;
  info: { title: string; };
  paths: Record<string, unknown>;
  components: { schemas: Record<string, Record<string, unknown>>; };
};

test("generated API artifacts expose the new image-ops contract", () => {
  const { schemas } = doc.components;
  expect(schemas.BlenderBakeMap!.enum).toContain("metallic");
  expect(JSON.stringify(schemas.BlenderStage)).toContain("thumbnail");
  expect(Object.keys(schemas.ImageOpOutput!.properties as object)).toContain(
    "artifact_id",
  );
});

// A truncated or hand-trimmed openapi.json still parses as JSON (the module
// import only guarantees that), so pin the shape the web UI actually relies
// on: a 3.x document, at least one documented path in server form, and at
// least one schema.
test("generated openapi.json is a structurally complete 3.x document", () => {
  expect(doc.openapi).toMatch(/^3\./);
  expect(doc.info.title).toContain("honkbox");
  const pathKeys = Object.keys(doc.paths);
  expect(pathKeys.length).toBeGreaterThan(0);
  for (const key of pathKeys) {
    expect(key.startsWith("/")).toBe(true);
  }
  expect(Object.keys(doc.components.schemas).length).toBeGreaterThan(0);
});

// A schema rename that misses one $ref leaves a dangling pointer the tsc gate
// never sees (openapi.json is data). Resolve every reference in the document.
function refs(node: unknown): string[] {
  if (Array.isArray(node)) return node.flatMap(refs);
  if (node && typeof node === "object") {
    return Object.entries(node).flatMap(([key, value]) =>
      key === "$ref" && typeof value === "string" ? [value] : refs(value)
    );
  }
  return [];
}

test("every $ref in openapi.json resolves to a defined schema", () => {
  const defined = new Set(Object.keys(doc.components.schemas));
  const dangling = refs(doc)
    .filter((ref) => ref.startsWith("#/components/schemas/"))
    .map((ref) => ref.slice("#/components/schemas/".length))
    .filter((name) => !defined.has(name));
  expect(dangling).toEqual([]);
});

// ts-rs exports api-types.ts unformatted and `codegen:check` formats the
// working tree only after the export step — so the committed files'
// formatting is otherwise unpinned. On 2026-12-09 a raw, unformatted export
// appeared unstaged in a worktree's working tree after a codegen run.
// Pin both provenance markers cheaply: the AUTO-GENERATED header that marks
// the file as untouchable, and dprint conformance of the two gen files using
// the repo-pinned dprint and its dprint.json config (run from the repo root,
// independent of where bun test was invoked).
const repoRoot = fileURLToPath(new URL("../../..", import.meta.url));
const genDir = `${import.meta.dir}/gen`;

test("api-types.ts keeps its AUTO-GENERATED header", async () => {
  const src = await Bun.file(`${genDir}/api-types.ts`).text();
  expect(src.split("\n")[0]).toContain("AUTO-GENERATED");
});

test("the generated files are dprint-formatted", async () => {
  const proc = Bun.spawn(
    ["bunx", "--no-install", "dprint", "check", genDir],
    { cwd: repoRoot, stdout: "pipe", stderr: "pipe" },
  );
  const [stderr, code] = await Promise.all([new Response(proc.stderr).text(), proc.exited]);
  expect(stderr).toBe("");
  expect(code).toBe(0);
});
