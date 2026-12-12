// Mounted-route extraction for scripts/codegen-openapi-check.ts, kept pure so
// it can be tested without building the server binary.

export interface MountScan {
  mounted: string[];
  unresolved: string[];
}

// `Router::with_path(...)` arguments: string literals pass through, const
// references resolve through `consts` (const name -> path), anything else is
// reported as unresolved so the caller can fail instead of silently losing a
// route from the coverage gate.
export function scanMountedRoutes(sources: string[], consts: Map<string, string>): MountScan {
  const mounted: string[] = [];
  const unresolved: string[] = [];
  for (const src of sources) {
    for (const match of src.matchAll(/Router::with_path\(\s*([^)]+?)\s*\)/g)) {
      const arg = (match[1] as string).trim();
      const literal = /^"([^"]+)"$/.exec(arg);
      if (literal) {
        mounted.push(literal[1] as string);
        continue;
      }

      const name = arg.split("::").pop()?.trim() ?? "";
      const resolved = consts.get(name);
      if (resolved !== undefined) mounted.push(resolved);
      else unresolved.push(arg);
    }
  }

  return { mounted, unresolved };
}
