// Deterministic local static fixture for the splat viewer spike
// (TASK-splat-viewer-spike). Generated in code rather than checked in as a
// binary so it needs no file-layout change and stays byte-identical.
// Layout: antimatter15/PlayCanvas headerless 32-byte records (position 3xf32,
// scale 3xf32, colour 4xu8, quaternion 4xu8). Synthetic, not a trained scene.
export const SPLAT_FIXTURE_NAME = "splat-fixture.splat";
export const SPLAT_FIXTURE_RECORD_BYTES = 32;
export const SPLAT_FIXTURE_POINTS = 24;

export function buildSplatFixture(): Uint8Array {
  const bytes = new Uint8Array(SPLAT_FIXTURE_POINTS * SPLAT_FIXTURE_RECORD_BYTES);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < SPLAT_FIXTURE_POINTS; i += 1) {
    const angle = (i / SPLAT_FIXTURE_POINTS) * Math.PI * 2;
    const radius = 1 + Math.cos(i * 0.5) * 0.25;
    const y = Math.sin(i * 0.7) * 0.5;
    const base = i * SPLAT_FIXTURE_RECORD_BYTES;
    view.setFloat32(base, Math.cos(angle) * radius, true);
    view.setFloat32(base + 4, y, true);
    view.setFloat32(base + 8, Math.sin(angle) * radius, true);
    view.setFloat32(base + 12, 0.12, true);
    view.setFloat32(base + 16, 0.12, true);
    view.setFloat32(base + 20, 0.12, true);
    bytes[base + 24] = 128 + Math.round(Math.cos(angle) * 110);
    bytes[base + 25] = 128 + Math.round(Math.sin(angle * 2) * 110);
    bytes[base + 26] = 180;
    bytes[base + 27] = 255;
    // Quaternion bytes are stored (unused by the point-splat rasteriser):
    // identity w=1, x=y=z=0 encoded as q*128+128.
    bytes[base + 28] = 255;
    bytes[base + 29] = 128;
    bytes[base + 30] = 128;
    bytes[base + 31] = 128;
  }

  return bytes;
}

export const SPLAT_FIXTURE = buildSplatFixture();
