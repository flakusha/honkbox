import { existsSync, readdirSync } from "node:fs";
import { basename, dirname, join } from "node:path";

// Multi-OS libclang discovery for the cargo wrapper (scripts/cargo.ts).
// Pure candidate enumeration is injectable (platform/env/fs) so tests can
// cover darwin/win32 shapes on any host. Missing everywhere => undefined,
// and libclangEnv leaves the environment unchanged (caller's preset wins).

export interface ProbeDeps {
  platform?: string;
  env?: Record<string, string | undefined>;
  exists?: (path: string) => boolean;
  readDir?: (path: string) => string[];
  joinPath?: (...parts: string[]) => string;
}

interface SearchEntry {
  base: string;
  /** Expand numeric version subdirs (<base>/<ver>/<sub>/), newest first. */
  versioned: boolean;
  subdirs: string[];
  file: string;
}

const LINUX_ENTRIES: SearchEntry[] = [
  "/usr/lib/llvm",
  "/usr/local/lib/llvm",
  "/opt/llvm",
  "/usr/lib64/llvm",
].flatMap((base) => [
  { base, versioned: true, subdirs: ["lib64", "lib"], file: "libclang.so" },
  { base, versioned: false, subdirs: ["lib64", "lib"], file: "libclang.so" },
]);

function darwinEntries(
  env: Record<string, string | undefined>,
  j: (...p: string[]) => string,
): SearchEntry[] {
  const entries: SearchEntry[] = [
    "/opt/homebrew/opt/llvm/lib",
    "/usr/local/opt/llvm/lib",
    "/Library/Developer/CommandLineTools/usr/lib",
    "/Applications/Xcode.app/Contents/Developer/usr/lib",
  ].map((base) => ({ base, versioned: false, subdirs: [], file: "libclang.dylib" }));

  if (env.SDKROOT) {
    entries.push({
      base: j(env.SDKROOT, "usr/lib"),
      versioned: false,
      subdirs: [],
      file: "libclang.dylib",
    });
  }

  return entries;
}

function win32Entries(
  env: Record<string, string | undefined>,
  j: (...p: string[]) => string,
): SearchEntry[] {
  const bases = ["C:\\Program Files\\LLVM\\lib", "C:\\Program Files (x86)\\LLVM\\lib"];
  if (env.LOCALAPPDATA) bases.push(j(env.LOCALAPPDATA, "Programs", "LLVM", "lib"));
  return bases.map((base) => ({ base, versioned: false, subdirs: [], file: "libclang.dll" }));
}

export function searchEntries(
  platform: string,
  env: Record<string, string | undefined>,
  joinPath: (...parts: string[]) => string = join,
): SearchEntry[] {
  if (platform === "darwin") return darwinEntries(env, joinPath);
  if (platform === "win32") return win32Entries(env, joinPath);
  return LINUX_ENTRIES;
}

/** A preset LIBCLANG_PATH: a libclang file yields its directory, a dir yields itself. */
export function presetLibclangDir(
  preset: string | undefined,
  exists: (path: string) => boolean,
): string | undefined {
  if (!preset || !exists(preset)) return undefined;
  return /(^|[\\/])libclang\.(so|dylib|dll)/.test(basename(preset)) ? dirname(preset) : preset;
}

export function probeLibclang(deps: ProbeDeps = {}): string | undefined {
  const exists = deps.exists ?? existsSync;
  const readDir = deps.readDir
    ?? ((path: string) => {
      try {
        return readdirSync(path);
      } catch {
        return [];
      }
    });

  const j = deps.joinPath ?? join;
  const env = deps.env ?? process.env;

  const preset = presetLibclangDir(env.LIBCLANG_PATH, exists);
  if (preset) return preset;

  for (const entry of searchEntries(deps.platform ?? process.platform, env, j)) {
    const dirs = entry.versioned
      ? readDir(entry.base)
        .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }))
        .map((ver) => j(entry.base, ver))
      : [entry.base];

    for (const dir of dirs) {
      for (const sub of entry.subdirs.length > 0 ? entry.subdirs : [""]) {
        const candidateDir = sub ? j(dir, sub) : dir;
        if (exists(j(candidateDir, entry.file))) return candidateDir;
      }
    }
  }

  return undefined;
}

export function libclangEnv(
  env: NodeJS.ProcessEnv = process.env,
  deps: Omit<ProbeDeps, "env"> = {},
): NodeJS.ProcessEnv {
  const out = { ...env };
  const found = probeLibclang({ ...deps, env });
  if (found) out.LIBCLANG_PATH = found;
  return out;
}
