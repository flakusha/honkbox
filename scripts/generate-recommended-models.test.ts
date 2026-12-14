// tests for scripts/generate-recommended-models.ts — pure render/validate
// logic over synthetic fixtures plus the checked-in inputs.
import { describe, expect, test } from "bun:test";
import {
  type Meta,
  type MetaRow,
  type ModelRow,
  render,
  renderRow,
  validateMeta,
} from "./generate-recommended-models";

const baseRow: ModelRow = {
  id: "probe-a",
  repo: "owner/repo",
  file: "model.gguf",
  kind: "llm",
  quant: "Q4_K_M",
  license: "apache-2.0",
  license_url: null,
  territory: null,
  commercial_terms: "commercial",
  gated: false,
  source_url: null,
  sha256: null,
  attribution_text: null,
  verified_date: "2026-11",
  notes: "probe row",
};

const baseMeta: MetaRow = {
  role: "Probe chat",
  tier: "default",
  reduced_refusal: false,
  opt_in: false,
  revision: null,
};

const meta = (over: Partial<MetaRow>): MetaRow => ({ ...baseMeta, ...over });
const row = (over: Partial<ModelRow>): ModelRow => ({ ...baseRow, ...over });

describe("validateMeta", () => {
  test("missing metadata for a catalog id fails cleanly", () => {
    expect(() => validateMeta([baseRow], {})).toThrow(
      /metadata missing for catalog id\(s\): probe-a/,
    );
  });

  test("stale metadata for an unknown id fails cleanly", () => {
    expect(() => validateMeta([], { "ghost": meta({}) })).toThrow(
      /metadata for unknown catalog id\(s\): ghost/,
    );
  });

  test("reduced-refusal row must be experimental and opt-in", () => {
    const catalog = [baseRow];
    expect(() => validateMeta(catalog, { "probe-a": meta({ reduced_refusal: true }) })).toThrow(
      /OD-32/,
    );
    expect(() =>
      validateMeta(catalog, { "probe-a": meta({ reduced_refusal: true, tier: "experimental" }) })
    ).toThrow(/OD-32/);
    expect(() =>
      validateMeta(catalog, {
        "probe-a": meta({ reduced_refusal: true, tier: "experimental", opt_in: true }),
      })
    ).not.toThrow();
  });

  test("checked-in inputs validate", async () => {
    const catalog = (await Bun.file("crates/server/src/catalog.json").json()) as ModelRow[];
    const metaFile = (await Bun.file("scripts/recommended-models-meta.json").json()) as {
      rows: Meta;
    };
    expect(() => validateMeta(catalog, metaFile.rows)).not.toThrow();
  });
});

describe("render", () => {
  test("unpinned row renders an explicit OD-31 blocked status", () => {
    const line = renderRow(baseRow, meta({}));
    expect(line).toContain("blocked (no pinned revision/digest; OD-31 open)");
  });

  test("pinned revision + 64-hex digest renders eligible", () => {
    const pinned = row({ sha256: "a".repeat(64) });
    const line = renderRow(pinned, meta({ revision: "v1.2.3" }));
    expect(line).toContain("ready — pinned v1.2.3");
    expect(line).toContain("a".repeat(64));
  });

  test("gated and opt-in rows render their own blocked reasons even when pinned", () => {
    const pinned = row({ sha256: "b".repeat(64), gated: true });
    expect(renderRow(pinned, meta({ revision: "abc" }))).toContain("blocked (gated)");
    const optIn = row({ sha256: "c".repeat(64) });
    expect(renderRow(optIn, meta({ revision: "abc", opt_in: true }))).toContain("blocked (opt-in)");
  });

  test("lowercase-64-hex is required; uppercase or short digests stay blocked", () => {
    const bad = row({ sha256: "A".repeat(64) });
    expect(renderRow(bad, meta({ revision: "abc" }))).toContain("OD-31 open");
    const short = row({ sha256: "a".repeat(63) });
    expect(renderRow(short, meta({ revision: "abc" }))).toContain("OD-31 open");
  });

  test("every lineage field renders deterministically", () => {
    const full = row({
      license_url: "https://example.com/license",
      territory: "excludes-eu-uk-kr",
      commercial_terms: "non-commercial",
      gated: true,
      source_url: "https://example.com/source",
      sha256: "d".repeat(64),
      attribution_text: "Attribution required",
    });
    const line = renderRow(full, meta({}));
    for (
      const fragment of [
        "https://example.com/license",
        "territory: excludes-eu-uk-kr",
        "non-commercial",
        "gated",
        "owner/repo/model.gguf",
        "https://example.com/source",
        "d".repeat(64),
        "Attribution required",
        "(default",
      ]
    ) {
      expect(line).toContain(fragment);
    }
    expect(renderRow(full, meta({}))).toBe(line);
  });

  test("nullable lineage fields render as em-dash placeholders", () => {
    const line = renderRow(baseRow, meta({}));
    expect(line).toContain("| — |");
    expect(line).not.toContain("null");
  });

  test("rows sort by modality then id, and rendering is deterministic", () => {
    const catalog = [
      row({ id: "b-zeta", kind: "sd" }),
      row({ id: "a-alpha", kind: "llm" }),
      row({ id: "a-beta", kind: "llm" }),
    ];
    const doc = render(catalog, {
      "a-alpha": meta({}),
      "a-beta": meta({}),
      "b-zeta": meta({}),
    });
    expect(doc.indexOf("a-alpha")).toBeLessThan(doc.indexOf("a-beta"));
    expect(doc.indexOf("a-beta")).toBeLessThan(doc.indexOf("b-zeta"));
    expect(render(catalog, {
      "a-alpha": meta({}),
      "a-beta": meta({}),
      "b-zeta": meta({}),
    })).toBe(doc);
  });

  test("generated doc carries the auto-generated marker and policy callout", async () => {
    const catalog = (await Bun.file("crates/server/src/catalog.json").json()) as ModelRow[];
    const metaFile = (await Bun.file("scripts/recommended-models-meta.json").json()) as {
      rows: Meta;
    };
    const doc = render(catalog, metaFile.rows);
    expect(doc).toContain("Generated by scripts/generate-recommended-models.ts");
    expect(doc).toContain("OD-31");
    expect(doc).toContain("OD-32");
    expect(doc).toContain(
      "## Curated catalog",
    );
  });
});
