import { describe, expect, test } from "bun:test";
import {
  docsEntryPath,
  docsHash,
  docsIndexPath,
  loadDoc,
  loadDocsIndex,
  parseDocsIndex,
  rewriteDocLink,
  splitDocArg,
} from "./docs";
import type { FetchLike } from "./playground-checks";
import { HttpError } from "./util";

function jsonFetch(body: unknown, status = 200): FetchLike {
  return async () =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    });
}

function textFetch(text: string, status = 200): FetchLike {
  return async () => new Response(text, { status });
}

describe("splitDocArg", () => {
  test("splits path from query/fragment suffix", () => {
    expect(splitDocArg("guide/configuration.md#models")).toEqual({
      path: "guide/configuration.md",
      suffix: "#models",
    });
    expect(splitDocArg("guide/configuration.md?plain=1")).toEqual({
      path: "guide/configuration.md",
      suffix: "?plain=1",
    });
  });

  test("keeps a plain path intact", () => {
    expect(splitDocArg("guide/configuration.md")).toEqual({
      path: "guide/configuration.md",
      suffix: "",
    });
  });
});

describe("path building", () => {
  test("index path", () => {
    expect(docsIndexPath()).toBe("/v1/docs");
  });

  test("entry path keeps segments and encodes each one", () => {
    expect(docsEntryPath("guide/configuration.md")).toBe("/v1/docs/guide/configuration.md");
    expect(docsEntryPath("/guide/a b.md")).toBe("/v1/docs/guide/a%20b.md");
    expect(docsEntryPath("guide/a b.md#models")).toBe("/v1/docs/guide/a%20b.md");
  });

  test("entry path drops .. segments from a crafted hash", () => {
    expect(docsEntryPath("../../etc/x.md")).toBe("/v1/docs/etc/x.md");
    expect(docsEntryPath("guide/../../x.md")).toBe("/v1/docs/guide/x.md");
  });

  test("hash mirrors the selection and keeps the suffix", () => {
    expect(docsHash("guide/configuration.md")).toBe("#/docs/guide/configuration.md");
    expect(docsHash("guide/configuration.md#models")).toBe("#/docs/guide/configuration.md#models");
  });
});

describe("parseDocsIndex", () => {
  test("accepts the server shape", () => {
    const body = {
      root: "docs",
      entries: [{ path: "guide/configuration.md", title: "Configuration", bytes: 42 }],
    };
    expect(parseDocsIndex(body)).toEqual(body);
  });

  test("defaults missing fields and skips malformed entries", () => {
    const parsed = parseDocsIndex({
      entries: [
        { path: "a.md" },
        { title: "no path" },
        null,
        { path: "", title: "empty" },
        { path: "b.md", title: "", bytes: "12" },
      ],
    });
    expect(parsed).toEqual({
      root: "docs",
      entries: [
        { path: "a.md", title: "a.md", bytes: 0 },
        { path: "b.md", title: "b.md", bytes: 0 },
      ],
    });
  });

  test("rejects bodies without an entries array", () => {
    expect(() => parseDocsIndex(null)).toThrow("expected an object");
    expect(() => parseDocsIndex({ root: "docs" })).toThrow("missing entries array");
  });
});

describe("loadDocsIndex", () => {
  test("fetches the index endpoint", async () => {
    let seen = "";
    const doFetch: FetchLike = async (input) => {
      seen = String(input);
      return new Response(JSON.stringify({ entries: [{ path: "a.md", title: "A", bytes: 1 }] }));
    };
    const index = await loadDocsIndex(doFetch);
    expect(seen).toBe("/v1/docs");
    expect(index.entries).toEqual([{ path: "a.md", title: "A", bytes: 1 }]);
  });

  test("throws HttpError on a failed response", async () => {
    const err = await loadDocsIndex(jsonFetch({}, 503)).catch((caught: unknown) => caught);
    expect(err).toBeInstanceOf(HttpError);
    expect((err as HttpError).status).toBe(503);
  });
});

describe("loadDoc", () => {
  test("fetches the encoded entry path and returns the text", async () => {
    let seen = "";
    const doFetch: FetchLike = async (input) => {
      seen = String(input);
      return new Response("# Title\n");
    };
    expect(await loadDoc(doFetch, "guide/a b.md#models")).toBe("# Title\n");
    expect(seen).toBe("/v1/docs/guide/a%20b.md");
  });

  test("throws HttpError on a failed response", async () => {
    const err = await loadDoc(textFetch("missing", 404), "guide/x.md").catch(
      (caught: unknown) => caught,
    );
    expect(err).toBeInstanceOf(HttpError);
    expect((err as HttpError).status).toBe(404);
  });
});

describe("rewriteDocLink", () => {
  const current = "guide/configuration.md";

  test("resolves sibling and parent-relative targets", () => {
    expect(rewriteDocLink(current, "models.md")).toBe("guide/models.md");
    expect(rewriteDocLink(current, "./models.md")).toBe("guide/models.md");
    expect(rewriteDocLink(current, "../api/systemone.md")).toBe("api/systemone.md");
    expect(rewriteDocLink(current, "../guide/../api/x.md")).toBe("api/x.md");
  });

  test("keeps suffixes on the resolved path", () => {
    expect(rewriteDocLink(current, "models.md#providers")).toBe("guide/models.md#providers");
    expect(rewriteDocLink(current, "../api/x.md?plain=1")).toBe("api/x.md?plain=1");
  });

  test("leaves absolute, anchored, scheme and non-markdown targets alone", () => {
    expect(rewriteDocLink(current, "/guide/models.md")).toBe("/guide/models.md");
    expect(rewriteDocLink(current, "https://example.com/x.md")).toBe("https://example.com/x.md");
    expect(rewriteDocLink(current, "#providers")).toBe("#providers");
    expect(rewriteDocLink(current, "mailto:docs@example.com")).toBe("mailto:docs@example.com");
    expect(rewriteDocLink(current, "javascript:alert(1)")).toBe("javascript:alert(1)");
    expect(rewriteDocLink(current, "diagram.png")).toBe("diagram.png");
  });

  test("drops targets that escape the docs root", () => {
    expect(rewriteDocLink(current, "../../../etc/passwd.md")).toBeNull();
    expect(rewriteDocLink("README.md", "../outside.md")).toBeNull();
  });
});
