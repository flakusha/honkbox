import { describe, expect, test } from "bun:test";
import {
  cameraPosition,
  checkPointCap,
  detectSplatFormat,
  initialCamera,
  MAX_CAMERA_DISTANCE,
  MAX_CAMERA_PITCH,
  MIN_CAMERA_DISTANCE,
  orbitCamera,
  parsePly,
  parseSplat,
  parseSplatScene,
  projectPoint,
  SPLAT_MAX_POINTS,
  SPLAT_RECORD_BYTES,
  zoomCamera,
} from "./splat-viewer";
import { SPLAT_FIXTURE, SPLAT_FIXTURE_NAME, SPLAT_FIXTURE_POINTS } from "./splat-viewer-fixture";

function assertClose(actual: number, expected: number, tolerance = 1e-5): void {
  expect(Math.abs(actual - expected)).toBeLessThan(tolerance);
}

describe("parseSplat", () => {
  test("decodes the 32-byte antimatter15 record layout", () => {
    const bytes = new Uint8Array(SPLAT_RECORD_BYTES * 2);
    const view = new DataView(bytes.buffer);
    view.setFloat32(0, 1, true);
    view.setFloat32(4, -2, true);
    view.setFloat32(8, 3, true);
    view.setFloat32(12, 0.25, true);
    view.setFloat32(16, 0.5, true);
    view.setFloat32(20, 0.75, true);
    bytes.set([255, 128, 0, 255, 255, 128, 128, 128], 24);
    view.setFloat32(32, -1, true);
    view.setFloat32(36, 4, true);
    view.setFloat32(40, 0, true);
    bytes.set([0, 0, 255, 64], 56);

    const scene = parseSplat(bytes);
    expect(scene.format).toBe("splat");
    expect(scene.count).toBe(2);
    expect(Array.from(scene.positions.slice(0, 3))).toEqual([1, -2, 3]);
    expect(Array.from(scene.positions.slice(3, 6))).toEqual([-1, 4, 0]);
    expect(Array.from(scene.scales.slice(0, 3))).toEqual([0.25, 0.5, 0.75]);
    expect(scene.colors[0]).toBe(1);
    assertClose(scene.colors[1]!, 128 / 255);
    expect(scene.colors[2]).toBe(0);
    assertClose(scene.colors[3]!, 1);
    assertClose(scene.colors[7]!, 64 / 255);
  });

  test("rejects empty and misaligned splat containers", () => {
    expect(() => parseSplat(new Uint8Array())).toThrow("no records");
    expect(() => parseSplat(new Uint8Array(31))).toThrow("32-byte record stride");
  });
});

describe("parsePly", () => {
  test("parses ASCII Gaussian-splat PLY attributes", () => {
    const ascii = [
      "ply",
      "format ascii 1.0",
      "element vertex 2",
      "property float x",
      "property float y",
      "property float z",
      "property float f_dc_0",
      "property float f_dc_1",
      "property float f_dc_2",
      "property float opacity",
      "property float scale_0",
      "property float scale_1",
      "property float scale_2",
      "end_header",
      "0 1 2 0 0 0 0 0 0 0",
      "1 0 -1 2 2 2 0 -1 -1 -1",
    ].join("\n");
    const scene = parsePly(new TextEncoder().encode(ascii));
    expect(scene.format).toBe("ply");
    expect(scene.count).toBe(2);
    expect(Array.from(scene.positions)).toEqual([0, 1, 2, 1, 0, -1]);
    expect(scene.colors[0]).toBeCloseTo(0.5, 6);
    expect(scene.colors[3]).toBeCloseTo(0.5, 6);
    expect(scene.colors[4]).toBeCloseTo(1, 6);
    expect(scene.colors[5]).toBeCloseTo(1, 6);
    expect(scene.colors[6]).toBeCloseTo(1, 6);
    expect(scene.scales[0]).toBeCloseTo(1, 6);
    expect(scene.scales[3]).toBeCloseTo(Math.exp(-1), 6);
  });

  test("parses binary_little_endian PLY vertex records and rejects big-endian", () => {
    const header = [
      "ply",
      "format binary_little_endian 1.0",
      "element vertex 1",
      "property float x",
      "property float y",
      "property float z",
      "property uchar red",
      "property uchar green",
      "property uchar blue",
      "property uchar alpha",
      "end_header",
      "",
    ].join("\n");
    const headerBytes = new TextEncoder().encode(header);
    const bytes = new Uint8Array(headerBytes.length + 16);
    bytes.set(headerBytes);
    const view = new DataView(bytes.buffer);
    const base = headerBytes.length;
    view.setFloat32(base, 2.5, true);
    view.setFloat32(base + 4, -1.5, true);
    view.setFloat32(base + 8, 0.5, true);
    bytes.set([255, 128, 0, 64], base + 12);

    const scene = parsePly(bytes);
    expect(scene.count).toBe(1);
    expect(Array.from(scene.positions)).toEqual([2.5, -1.5, 0.5]);
    expect(scene.colors[0]).toBe(1);
    assertClose(scene.colors[1]!, 128 / 255);
    expect(scene.colors[2]).toBe(0);
    assertClose(scene.colors[3]!, 64 / 255);
    expect(scene.scales[0]).toBe(0);

    const bigEndian = new TextEncoder().encode(
      "ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n",
    );
    expect(() => parsePly(bigEndian)).toThrow("binary_little_endian only");
  });
});

describe("fixture and format detection", () => {
  test("the deterministic local fixture parses as a .splat scene", () => {
    expect(SPLAT_FIXTURE.length % SPLAT_RECORD_BYTES).toBe(0);
    const scene = parseSplatScene(SPLAT_FIXTURE, SPLAT_FIXTURE_NAME);
    expect(scene.format).toBe("splat");
    expect(scene.count).toBe(SPLAT_FIXTURE_POINTS);
    expect(scene.positions[0]).toBeCloseTo(1.25, 5);
    expect(scene.colors[3]).toBe(1);
  });

  test("SPZ containers are recognised but refused honestly in this spike", () => {
    const spz = new TextEncoder().encode("NGSP\u0004\u0000\u0000\u0000");
    expect(detectSplatFormat(spz, "scene.spz")).toBe("spz");
    expect(() => parseSplatScene(spz, "scene.spz")).toThrow("SPZ playback is not supported");
    expect(detectSplatFormat(new Uint8Array([1, 2, 3]), "scene.bin")).toBeNull();
  });
});

describe("orbit and zoom camera", () => {
  test("orbit moves the camera within the pitch clamp while keeping the target centred", () => {
    const scene = parseSplatScene(SPLAT_FIXTURE, SPLAT_FIXTURE_NAME);
    const initial = initialCamera(scene);
    const centered = projectPoint(initial, initial.target, 1.5);
    expect(Math.abs(centered[0])).toBeLessThan(1e-5);
    expect(Math.abs(centered[1])).toBeLessThan(1e-5);
    expect(centered[3]).toBeGreaterThan(0);
    expect(centered[2]).toBeGreaterThan(-1);
    expect(centered[2]).toBeLessThan(1);

    const orbited = orbitCamera(initial, 100, 100000);
    expect(orbited.yaw).not.toBe(initial.yaw);
    expect(orbited.pitch).toBe(MAX_CAMERA_PITCH);
    const moved = cameraPosition(orbited);
    const before = cameraPosition(initial);
    expect(Math.hypot(
      moved[0] - before[0],
      moved[1] - before[1],
      moved[2] - before[2],
    )).toBeGreaterThan(0.1);
    const afterOrbit = projectPoint(orbited, orbited.target, 1.5);
    expect(Math.abs(afterOrbit[0])).toBeLessThan(1e-5);
    expect(Math.abs(afterOrbit[1])).toBeLessThan(1e-5);
  });

  test("zoom scales distance within bounds and changes framing", () => {
    const scene = parseSplatScene(SPLAT_FIXTURE, SPLAT_FIXTURE_NAME);
    const initial = initialCamera(scene);
    const closer = zoomCamera(initial, 0.5);
    expect(closer.distance).toBeCloseTo(initial.distance * 0.5, 6);
    expect(zoomCamera(initial, 1e-9).distance).toBe(MIN_CAMERA_DISTANCE);
    expect(zoomCamera(initial, 1e9).distance).toBe(MAX_CAMERA_DISTANCE);
    expect(zoomCamera(initial, 0)).toBe(initial);

    const corner = [
      initial.target[0] + 1,
      initial.target[1],
      initial.target[2],
    ] as const;
    const initialX = projectPoint(initial, corner, 1.5)[0];
    const closerX = projectPoint(closer, corner, 1.5)[0];
    expect(Math.abs(closerX)).toBeGreaterThan(Math.abs(initialX));
  });
});

describe("point cap", () => {
  function plyHeaderWithVertexCount(count: number): Uint8Array {
    const header = [
      "ply",
      "format binary_little_endian 1.0",
      `element vertex ${count}`,
      "property float x",
      "property float y",
      "property float z",
      "end_header",
      "",
    ].join("\n");
    return new TextEncoder().encode(header);
  }

  test("checkPointCap accepts counts up to and including the cap and refuses above it", () => {
    expect(() => checkPointCap(SPLAT_MAX_POINTS - 1, "splat container")).not.toThrow();
    expect(() => checkPointCap(SPLAT_MAX_POINTS, "splat container")).not.toThrow();
    expect(() => checkPointCap(SPLAT_MAX_POINTS + 1, "splat container")).toThrow(
      `${SPLAT_MAX_POINTS}-point cap`,
    );
    expect(() => checkPointCap(SPLAT_MAX_POINTS + 1, "splat container")).toThrow(
      `${SPLAT_MAX_POINTS + 1}`,
    );
    expect(() => checkPointCap(SPLAT_MAX_POINTS + 1, "PLY vertex")).toThrow("PLY vertex");
  });

  test("refuses a PLY header declaring more than the cap before reading the body", () => {
    expect(() => parsePly(plyHeaderWithVertexCount(SPLAT_MAX_POINTS + 1))).toThrow(
      `${SPLAT_MAX_POINTS}-point cap`,
    );
    expect(() => parsePly(plyHeaderWithVertexCount(SPLAT_MAX_POINTS + 1))).toThrow(
      `${SPLAT_MAX_POINTS + 1}`,
    );
  });

  test("a PLY header at exactly the cap passes the cap gate", () => {
    // The body is empty, so parsing still fails — but with the truncation
    // error, proving the cap check (strictly greater-than) accepted the
    // header without materialising 16M+ records.
    expect(() => parsePly(plyHeaderWithVertexCount(SPLAT_MAX_POINTS))).toThrow(
      "PLY payload is truncated",
    );
  });
});
