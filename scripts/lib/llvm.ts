import { existsSync, readdirSync } from "node:fs";

export function probeLibclang(): string | undefined {
  if (process.env.LIBCLANG_PATH && existsSync(process.env.LIBCLANG_PATH)) {
    return process.env.LIBCLANG_PATH;
  }
  const base = "/usr/lib/llvm";
  if (!existsSync(base)) return undefined;
  let entries: string[] = [];
  try {
    entries = readdirSync(base);
  } catch {
    return undefined;
  }
  const versions = entries
    .filter((name) => existsSync(`${base}/${name}/lib64/libclang.so`))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  if (versions.length === 0) return undefined;
  return `${base}/${versions[versions.length - 1]}/lib64`;
}

export function libclangEnv(): NodeJS.ProcessEnv {
  const env = { ...process.env };
  const found = probeLibclang();
  if (found) env.LIBCLANG_PATH = found;
  return env;
}
