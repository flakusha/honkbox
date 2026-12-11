import { describe, expect, test } from "bun:test";
import type { Capabilities } from "../gen/api-types";
import { recognitionRefusal, resultLines } from "./recognize";

function caps(feature: Capabilities["recognition"]): Capabilities {
  return { recognition: feature } as unknown as Capabilities;
}

describe("recognitionRefusal", () => {
  test("no advertised recognition surface refuses every kind", () => {
    expect(recognitionRefusal(caps(null), "barcode")).toContain("no recognition surface");
    expect(recognitionRefusal(caps(null), "ocr")).toContain("no recognition surface");
  });

  test("each kind is gated by its own advertised flag", () => {
    const none = caps({
      barcode: false,
      ocr: { available: false, engines: [] },
      face: false,
    });

    expect(recognitionRefusal(none, "barcode")).toContain("barcode");
    expect(recognitionRefusal(none, "ocr")).toContain("OCR");
    expect(recognitionRefusal(none, "face")).toContain("face");
  });

  test("an advertised kind is allowed", () => {
    const all = caps({
      barcode: true,
      ocr: { available: true, engines: [{ id: "ocrs-rten", bbox_support: true }] },
      face: true,
    });

    expect(recognitionRefusal(all, "barcode")).toBe("");
    expect(recognitionRefusal(all, "ocr")).toBe("");
    expect(recognitionRefusal(all, "face")).toBe("");
  });
});

describe("resultLines", () => {
  test("no pages is an explicit empty state", () => {
    expect(
      resultLines({
        kind: "barcode",
        engine: { id: "rxing", bbox_support: false },
        pages: [],
      }),
    ).toEqual(["no pages recognized"]);
  });

  test("one line per page with the region count", () => {
    expect(
      resultLines({
        kind: "ocr",
        engine: { id: "ocrs-rten", bbox_support: true },
        pages: [
          { text: "hello", regions: [{ bbox: [0, 0, 1, 1], text: "hello" }] },
          { text: "", regions: [] },
        ],
      }),
    ).toEqual(["page 1: hello · 1 regions", "page 2: (no text) · 0 regions"]);
  });
});
