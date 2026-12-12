import { afterAll, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// scripts/docs-api-check.ts has no exports: at import it checks the relative
// paths `web-dist/api-docs/index.html` and
// `web-dist/api-docs/types/OcrIngestRequest.html`, requires the second page
// to carry the "Path-free input" source doc comment, then exits. Each case
// gets a throwaway `.tmp/` fixture with that shape and drives the script via
// a child process with `cwd` set to the fixture root.

const SCRIPT = join(import.meta.dir, "docs-api-check.ts");
const ROOT = mkdtempSync(join(import.meta.dir, "..", ".tmp", "docs-api-check-"));

const INDEX = join(ROOT, "web-dist", "api-docs", "index.html");
const OCR_PAGE = join(ROOT, "web-dist", "api-docs", "types", "OcrIngestRequest.html");

function writeOcrPage(body: string): void {
  mkdirSync(join(ROOT, "web-dist", "api-docs", "types"), { recursive: true });
  writeFileSync(INDEX, "<html>index</html>");
  writeFileSync(OCR_PAGE, body);
}

function run(): { exitCode: number; stderr: string; stdout: string; } {
  const res = Bun.spawnSync(["bun", SCRIPT], { cwd: ROOT });
  return {
    exitCode: res.exitCode,
    stderr: res.stderr.toString(),
    stdout: res.stdout.toString(),
  };
}

afterAll(() => rmSync(ROOT, { recursive: true, force: true }));

test.serial("a complete docs pair with the doc comment passes", () => {
  writeOcrPage("<html>Path-free input for OCR ingestion</html>");
  const res = run();
  expect(res.exitCode).toBe(0);
  expect(res.stdout).toContain("2 files verified");
});

test.serial("a missing generated page fails naming the file", () => {
  writeOcrPage("<html>Path-free input</html>");
  rmSync(OCR_PAGE);
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("api docs: missing");
  expect(res.stderr).toContain("OcrIngestRequest.html");
});

test.serial("a page without the source doc comment fails", () => {
  writeOcrPage("<html>hollow output, no comment</html>");
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("source doc comments did not reach the output");
});

test.serial("an empty web-dist tree fails naming index.html", () => {
  rmSync(join(ROOT, "web-dist"), { recursive: true, force: true });
  mkdirSync(join(ROOT, "web-dist"), { recursive: true });
  const res = run();
  expect(res.exitCode).toBe(1);
  expect(res.stderr).toContain("api docs: missing web-dist/api-docs/index.html");
});
