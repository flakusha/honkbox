import { afterAll, expect, test } from "bun:test";
import {
  errMessage,
  HttpError,
  httpJson,
  humanBytes,
  num,
  openaiErrorMessage,
  safeStorageGet,
  safeStorageSet,
  swapObjectUrl,
} from "./util";

// Local transport, not a global fetch stub: files run in parallel in one
// process, so a shared global fetch replacement would race.
const server = Bun.serve({
  port: 0,
  fetch(req: Request): Response {
    const path = new URL(req.url).pathname;
    if (path === "/named-501") {
      return Response.json({
        error: { code: "video_unsupported", message: "video jobs are not compiled in this build" },
      }, { status: 501 });
    }
    if (path === "/named-404") {
      return Response.json({ error: { message: "no such job" } }, { status: 404 });
    }
    if (path === "/ok") return Response.json({ ok: true });
    return Response.json({ error: { message: "plain failure" } }, { status: 500 });
  },
});

afterAll(() => server.stop());

function testUrl(path: string): string {
  return `http://127.0.0.1:${server.port}${path}`;
}

test("humanBytes scales to human units", () => {
  expect(humanBytes(0)).toBe("0 B");
  expect(humanBytes(999)).toBe("999 B");
  expect(humanBytes(1024)).toBe("1.0 KiB");
  expect(humanBytes(1536)).toBe("1.5 KiB");
  expect(humanBytes(5 * 1024 ** 3)).toBe("5.0 GiB");
  expect(humanBytes(1024 ** 4 * 3)).toBe("3.0 TiB");
});

test("humanBytes tolerates junk sizes", () => {
  expect(humanBytes(-5)).toBe("0 B");
  expect(humanBytes(Number.NaN)).toBe("0 B");
});

test("num coerces generated bigint fields", () => {
  expect(num(42)).toBe(42);
  expect(num(BigInt(42))).toBe(42);
});

test("openaiErrorMessage reads the envelope human message", () => {
  expect(openaiErrorMessage({ error: { code: "x", message: "engine missing" } }))
    .toBe("engine missing");
  expect(openaiErrorMessage({ error: {} })).toBeNull();
  expect(openaiErrorMessage("nope")).toBeNull();
});

test("httpJson keeps the server 501/404 error.message", async () => {
  const cases = [
    ["/named-501", 501, "video jobs are not compiled in this build"],
    ["/named-404", 404, "no such job"],
  ] as const;
  for (const [path, status, message] of cases) {
    let caught: unknown;
    try {
      await httpJson(testUrl(path));
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(HttpError);
    if (!(caught instanceof HttpError)) throw new Error("expected HttpError");
    expect(caught.status).toBe(status);
    expect(errMessage(caught)).toContain(message);
  }
});

test("httpJson keeps the server message for every failure status", async () => {
  let caught: unknown;
  try {
    await httpJson(testUrl("/bad"));
  } catch (err) {
    caught = err;
  }
  expect(errMessage(caught)).toBe(`GET ${testUrl("/bad")} → 500 · plain failure`);
});

test("swapObjectUrl revokes the previous blob URL", () => {
  const originalCreate = URL.createObjectURL;
  const originalRevoke = URL.revokeObjectURL;
  const revoked: string[] = [];
  URL.createObjectURL = () => "blob:new";
  URL.revokeObjectURL = (url: string) => revoked.push(url);
  try {
    expect(swapObjectUrl(null, new Blob())).toBe("blob:new");
    expect(revoked).toEqual([]);
    expect(swapObjectUrl("blob:old", new Blob())).toBe("blob:new");
    expect(revoked).toEqual(["blob:old"]);
  } finally {
    URL.createObjectURL = originalCreate;
    URL.revokeObjectURL = originalRevoke;
  }
});

test("httpJson still returns JSON bodies on success", async () => {
  expect(await httpJson(testUrl("/ok"))).toEqual({ ok: true });
});

test("safeStorage degrades to null/no-op where storage access throws", () => {
  const original = globalThis.localStorage;
  const throwing = {
    getItem: (): string => {
      throw new Error("blocked");
    },
    setItem: (): void => {
      throw new Error("blocked");
    },
  };
  globalThis.localStorage = throwing as unknown as Storage;
  try {
    expect(safeStorageGet("k")).toBeNull();
    expect(() => safeStorageSet("k", "v")).not.toThrow();
  } finally {
    globalThis.localStorage = original;
  }
});

test("safeStorage passes values through when storage works", () => {
  const store = new Map<string, string>();
  const original = globalThis.localStorage;
  globalThis.localStorage = {
    getItem: (key: string): string | null => store.get(key) ?? null,
    setItem: (key: string, value: string): void => {
      store.set(key, value);
    },
  } as unknown as Storage;
  try {
    expect(safeStorageGet("k")).toBeNull();
    safeStorageSet("k", "v");
    expect(safeStorageGet("k")).toBe("v");
  } finally {
    globalThis.localStorage = original;
  }
});
