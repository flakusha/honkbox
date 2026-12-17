import { scanMountedRoutes } from "./openapi-route-scan";

// Regenerates packages/web-ui/src/gen/openapi.json from the server's
// OpenAPI export. Drift is gated by the `git diff --exit-code` step in
// the `codegen:check` script — this file always writes.
//
// This script REWRITES the generated files on every run (even when the
// content is unchanged), so it must not run concurrently with the checks
// that READ them: `format` (dprint check) and `typecheck` (tsc) would see a
// half-written file. That is why the `check` chain in package.json is
// sequential and ends with this step.
const out = "packages/web-ui/src/gen/openapi.json";
const proc = Bun.spawn(
  ["cargo", "run", "-q", "--locked", "-p", "honkbox-server", "--", "codegen"],
  {
    stderr: "inherit",
    stdout: "pipe",
  },
);

const body = await new Response(proc.stdout).text();
const code = await proc.exited;
if (code !== 0) {
  console.error(`honkbox codegen: openapi export failed (exit ${code})`);
  process.exit(code);
}

const payload = JSON.parse(body) as { utoipa: string; salvo: string; routes?: string[]; };
type Doc = { paths: Record<string, unknown>; components: { schemas: Record<string, unknown>; }; };
const doc = JSON.parse(payload.utoipa) as Doc;
const salvo = JSON.parse(payload.salvo) as Doc;
Object.assign(doc.paths, salvo.paths);
Object.assign(doc.components.schemas, salvo.components.schemas);
await Bun.write(out, `${JSON.stringify(doc, null, 2)}\n`);
console.log(`wrote ${out}`);

// Coverage: every mounted route must appear in the generated document. The
// `git diff --exit-code` drift gate above cannot see this class — a route
// missing from the `#[openapi(paths(...))]` list regenerates identically every
// time, so the served reference just silently loses the endpoint.
// Production routes are mounted by `salvo_app.rs`; the codegen JSON exposes
// only a subset, so read the router builders themselves. Derive the list from
// the mounts so a router outside `salvo_routes/` (e.g. `routes/docs.rs`)
// cannot silently escape coverage.
const appSource = await Bun.file("crates/server/src/salvo_app.rs").text();
const routerFiles = new Set<string>();
for (
  const mount of appSource.matchAll(
    /\.push\(((?:crate::)?(?:salvo_routes|routes))::(\w+)::router\(\)\)/g,
  )
) {
  const prefix = mount[1] as string;
  const module = mount[2] as string;
  routerFiles.add(
    prefix.startsWith("crate::")
      ? `crates/server/src/routes/${module}.rs`
      : `crates/server/src/salvo_routes/${module}.rs`,
  );
}

if (routerFiles.size === 0) {
  console.error("honkbox codegen: no mounted routers found in salvo_app.rs");
  process.exit(1);
}

const salvoSources = await Promise.all(
  [...routerFiles].map((file) => Bun.file(file).text()),
);

// Const-mounted paths (`Router::with_path(crate::…::CONST)`) are invisible to
// a literal-only regex; resolve `const NAME: &str = "…"` across the server
// source so such a mount is either covered or fails loudly below.
const consts = new Map<string, string>();
for (const path of new Bun.Glob("crates/server/src/**/*.rs").scanSync()) {
  const src = await Bun.file(path).text();
  for (const m of src.matchAll(/const\s+([A-Z][A-Z0-9_]*)\s*:\s*&str\s*=\s*"([^"]+)"/g)) {
    consts.set(m[1] as string, m[2] as string);
  }
}

const { mounted: salvoMounted, unresolved } = scanMountedRoutes(salvoSources, consts);
if (unresolved.length > 0) {
  console.error(
    `honkbox codegen: mounted route(s) not resolvable to a path: ${unresolved.join(", ")}`,
  );

  console.error(
    "spell the path as a string literal or a named `const NAME: &str` under crates/server/src",
  );

  process.exit(1);
}

// Normalize Salvo `<name>` params to the `{name}` spelling used in OpenAPI.
// A tail wildcard (`{**id}`) matches slashed ids but is documented as one
// OpenAPI path parameter (`{id}`).
const normalize = (path: string) => {
  const braced = path
    .replace(/<([^<>]+)>/g, "{$1}")
    .replace(/\{\*\*([^}]+)\}/g, "{$1}");

  return braced.startsWith("/") ? braced : `/${braced}`;
};

const mounted = [
  ...new Set(
    [...salvoMounted, ...(payload.routes ?? [])].map(normalize),
  ),
];

const documented = new Set(Object.keys(doc.paths));
const missing = mounted.filter((path) => !documented.has(path)).sort();
if (missing.length > 0) {
  console.error(
    `honkbox codegen: ${missing.length} mounted route(s) missing from the OpenAPI document: ${
      missing.join(", ")
    }`,
  );

  console.error(
    "add them to the `#[openapi(paths(...))]` list in routes/openapi.rs or a salvo `#[endpoint]` router",
  );

  process.exit(1);
}

console.log(`openapi covers all ${mounted.length} mounted routes`);
