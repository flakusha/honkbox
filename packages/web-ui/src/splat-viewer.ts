// size-allow: 700
// Minimal self-contained Gaussian-splat viewer spike (TASK-splat-viewer-spike).
// Clean-room in-repo code (AGPL-3.0-or-later); no third-party viewer source
// bundled, so no external licence needs recording. Read-only: orbit/zoom
// camera only, no scene editing/export. Rasterisation may vary across GPUs
// and browsers; this module makes no byte-identical output claim.
import { el } from "./chat";

export type SplatScene = {
  format: "splat" | "ply";
  count: number;
  /** xyz triples. */
  positions: Float32Array;
  /** xyz triples; zero means "use the renderer fallback size". */
  scales: Float32Array;
  /** rgba quads in 0..1. */
  colors: Float32Array;
};

export const SPLAT_RECORD_BYTES = 32;
// Browser-side mirror of the server splat admission ceiling: every splat
// FormatBudget in crates/server/src/formats/registry.rs (ply :236, splat :258,
// spz :283) caps entries at 16_777_216. Parsing refuses files whose derived
// point count exceeds this BEFORE allocating any derived typed arrays. SPZ is
// refused before decode in this spike, so its points are never counted here.
export const SPLAT_MAX_POINTS = 16_777_216;

/**
 * Refuses a derived point count above SPLAT_MAX_POINTS before any derived
 * typed arrays are allocated. `source` names how the count was obtained
 * (byte length for .splat, the header element vertex line for PLY).
 */
export function checkPointCap(count: number, source: string): void {
  if (count <= SPLAT_MAX_POINTS) return;
  throw new Error(
    `${source} point count ${count} exceeds the ${SPLAT_MAX_POINTS}-point cap`,
  );
}

export const MIN_CAMERA_DISTANCE = 0.05;
export const MAX_CAMERA_DISTANCE = 500;
export const MAX_CAMERA_PITCH = Math.PI / 2 - 0.01;
const SH_C0 = 0.28209479177387814;

export type SplatFormat = "splat" | "ply" | "spz";

const PLY_TYPE_SIZE: Record<string, number> = {
  char: 1,
  int8: 1,
  uchar: 1,
  uint8: 1,
  short: 2,
  int16: 2,
  ushort: 2,
  uint16: 2,
  int: 4,
  int32: 4,
  uint: 4,
  uint32: 4,
  float: 4,
  float32: 4,
  double: 8,
  float64: 8,
};

export function detectSplatFormat(bytes: Uint8Array, name = ""): SplatFormat | null {
  if (
    bytes.length >= 4 && bytes[0] === 0x4e && bytes[1] === 0x47 && bytes[2] === 0x53
    && bytes[3] === 0x50
  ) {
    return "spz";
  }

  if (
    bytes.length >= 4 && bytes[0] === 0x70 && bytes[1] === 0x6c && bytes[2] === 0x79
    && bytes[3] === 0x0a
  ) {
    return "ply";
  }

  const lower = name.toLowerCase();
  if (lower.endsWith(".ply")) return "ply";
  if (lower.endsWith(".spz")) return "spz";
  if (lower.endsWith(".splat")) return "splat";
  return bytes.length > 0 && bytes.length % SPLAT_RECORD_BYTES === 0 ? "splat" : null;
}

export function parseSplat(bytes: Uint8Array): SplatScene {
  if (bytes.length === 0) throw new Error("splat container holds no records");
  if (bytes.length % SPLAT_RECORD_BYTES !== 0) {
    throw new Error(
      `splat size ${bytes.length} is not a multiple of the ${SPLAT_RECORD_BYTES}-byte record stride`,
    );
  }

  const count = bytes.length / SPLAT_RECORD_BYTES;
  checkPointCap(
    count,
    `splat container (derived from byte length / ${SPLAT_RECORD_BYTES})`,
  );

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const colors = new Float32Array(count * 4);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < count; i += 1) {
    const base = i * SPLAT_RECORD_BYTES;
    for (let axis = 0; axis < 3; axis += 1) {
      positions[i * 3 + axis] = view.getFloat32(base + axis * 4, true);
      scales[i * 3 + axis] = view.getFloat32(base + 12 + axis * 4, true);
    }

    for (let channel = 0; channel < 4; channel += 1) {
      colors[i * 4 + channel] = bytes[base + 24 + channel]! / 255;
    }
  }

  return { format: "splat", count, positions, scales, colors };
}

type PlyProperty = { type: string; name: string; };
type PlyElement = { name: string; count: number; properties: PlyProperty[]; };

function plyHeaderEnd(bytes: Uint8Array): number {
  const decoder = new TextDecoder();
  let start = 0;
  while (start < bytes.length) {
    const nl = bytes.indexOf(0x0a, start);
    if (nl === -1) break;
    let end = nl;
    if (end > start && bytes[end - 1] === 0x0d) end -= 1;
    const line = decoder.decode(bytes.subarray(start, end));
    if (line.trim() === "end_header") return nl + 1;
    start = nl + 1;
  }

  throw new Error("PLY header never completes (no end_header)");
}

function parsePlyHeader(header: string): {
  encoding: "ascii" | "binary_little_endian";
  elements: PlyElement[];
} {
  const elements: PlyElement[] = [];
  let encoding: "ascii" | "binary_little_endian" | null = null;
  for (const raw of header.split(/\r?\n/)) {
    const line = raw.trim();
    if (line === "" || line === "ply") continue;
    if (line === "end_header") break;
    const tokens = line.split(/\s+/);
    const directive = tokens[0];
    if (directive === "comment" || directive === "obj_info") continue;
    if (directive === "format") {
      if (tokens[1] === "ascii") encoding = "ascii";
      else if (tokens[1] === "binary_little_endian") encoding = "binary_little_endian";
      else {
        throw new Error(
          `PLY encoding ${
            tokens[1] ?? "(missing)"
          } is not supported (ascii or binary_little_endian only)`,
        );
      }

      continue;
    }

    if (directive === "element") {
      const count = Number(tokens[2]);
      if (!Number.isInteger(count) || count < 0) throw new Error("malformed PLY element count");
      elements.push({ name: tokens[1] ?? "", count, properties: [] });
      continue;
    }

    if (directive === "property") {
      if (tokens[1] === "list") {
        throw new Error("PLY list properties are not supported by the splat viewer");
      }

      const owner = elements[elements.length - 1];
      const type = tokens[1];
      const name = tokens[2];
      if (owner === undefined || type === undefined || name === undefined) {
        throw new Error("malformed PLY property line");
      }

      if (PLY_TYPE_SIZE[type] === undefined) throw new Error(`unknown PLY property type ${type}`);
      owner.properties.push({ type, name });
      continue;
    }

    throw new Error(`unsupported PLY header directive ${directive ?? ""}`);
  }

  if (encoding === null) throw new Error("PLY header has no format line");
  return { encoding, elements };
}

function normalizeChannel(value: number, type: string | undefined): number {
  if (type === "uchar" || type === "uint8") return clamp01(value / 255);
  if (type === "ushort" || type === "uint16") return clamp01(value / 65535);
  return clamp01(value);
}

function appendVertex(
  positions: number[],
  scales: number[],
  colors: number[],
  get: (name: string) => number | undefined,
  typeOf: (name: string) => string | undefined,
): void {
  const x = get("x");
  const y = get("y");
  const z = get("z");
  if (x === undefined || y === undefined || z === undefined) {
    throw new Error("PLY vertex is missing x, y, or z");
  }

  positions.push(x, y, z);
  for (const name of ["scale_0", "scale_1", "scale_2"]) {
    const value = get(name);
    scales.push(value === undefined ? 0 : Math.min(Math.exp(value), 1000));
  }

  const red = get("red");
  const green = get("green");
  const blue = get("blue");
  let r: number;
  let g: number;
  let b: number;
  if (red !== undefined && green !== undefined && blue !== undefined) {
    r = normalizeChannel(red, typeOf("red"));
    g = normalizeChannel(green, typeOf("green"));
    b = normalizeChannel(blue, typeOf("blue"));
  } else {
    r = clamp01(0.5 + SH_C0 * (get("f_dc_0") ?? 0));
    g = clamp01(0.5 + SH_C0 * (get("f_dc_1") ?? 0));
    b = clamp01(0.5 + SH_C0 * (get("f_dc_2") ?? 0));
  }

  const alpha = get("alpha");
  const opacity = get("opacity");
  const a = alpha !== undefined
    ? normalizeChannel(alpha, typeOf("alpha"))
    : opacity !== undefined
    ? 1 / (1 + Math.exp(-opacity))
    : 1;

  colors.push(r, g, b, a);
}

function readBinary(view: DataView, offset: number, type: string): number {
  switch (type) {
    case "char":
    case "int8":
      return view.getInt8(offset);
    case "uchar":
    case "uint8":
      return view.getUint8(offset);
    case "short":
    case "int16":
      return view.getInt16(offset, true);
    case "ushort":
    case "uint16":
      return view.getUint16(offset, true);
    case "int":
    case "int32":
      return view.getInt32(offset, true);
    case "uint":
    case "uint32":
      return view.getUint32(offset, true);
    case "float":
    case "float32":
      return view.getFloat32(offset, true);
    case "double":
    case "float64":
      return view.getFloat64(offset, true);
    default:
      throw new Error(`unknown PLY property type ${type}`);
  }
}

export function parsePly(bytes: Uint8Array): SplatScene {
  const headerEnd = plyHeaderEnd(bytes);
  const { encoding, elements } = parsePlyHeader(
    new TextDecoder().decode(bytes.subarray(0, headerEnd)),
  );

  const vertex = elements.find((element) => element.name === "vertex");
  if (vertex === undefined || vertex.count === 0) {
    throw new Error("PLY has no vertex records");
  }

  checkPointCap(vertex.count, "PLY vertex (from the header element vertex line)");

  const positions: number[] = [];
  const scales: number[] = [];
  const colors: number[] = [];
  if (encoding === "binary_little_endian") {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let offset = headerEnd;
    for (const element of elements) {
      const propOffsets = new Map<string, { offset: number; type: string; }>();
      let width = 0;
      for (const prop of element.properties) {
        const size = PLY_TYPE_SIZE[prop.type];
        if (size === undefined) throw new Error(`unknown PLY property type ${prop.type}`);
        propOffsets.set(prop.name, { offset: width, type: prop.type });
        width += size;
      }

      if (offset + width * element.count > bytes.length) {
        throw new Error("PLY payload is truncated");
      }

      if (element.name === "vertex") {
        for (let row = 0; row < element.count; row += 1) {
          const rowBase = offset + row * width;
          const get = (name: string): number | undefined => {
            const col = propOffsets.get(name);
            return col === undefined ? undefined : readBinary(view, rowBase + col.offset, col.type);
          };

          const typeOf = (name: string): string | undefined => propOffsets.get(name)?.type;
          appendVertex(positions, scales, colors, get, typeOf);
        }
      }

      offset += width * element.count;
    }
  } else {
    const lines = new TextDecoder().decode(bytes.subarray(headerEnd)).split(/\r?\n/).filter((
      line,
    ) => line.trim() !== "");

    let lineIndex = 0;
    for (const element of elements) {
      if (lineIndex + element.count > lines.length) throw new Error("PLY payload is truncated");
      if (element.name === "vertex") {
        for (let row = 0; row < element.count; row += 1) {
          const tokens = (lines[lineIndex + row] ?? "").trim().split(/\s+/);
          if (tokens.length < element.properties.length) {
            throw new Error("PLY vertex row has too few values");
          }

          const get = (name: string): number | undefined => {
            const index = element.properties.findIndex((prop) => prop.name === name);
            return index === -1 ? undefined : Number(tokens[index]);
          };

          const typeOf = (name: string): string | undefined =>
            element.properties.find((prop) => prop.name === name)?.type;

          appendVertex(positions, scales, colors, get, typeOf);
        }
      }

      lineIndex += element.count;
    }
  }

  return {
    format: "ply",
    count: positions.length / 3,
    positions: new Float32Array(positions),
    scales: new Float32Array(scales),
    colors: new Float32Array(colors),
  };
}

export function parseSplatScene(bytes: Uint8Array, name = ""): SplatScene {
  const format = detectSplatFormat(bytes, name);
  if (format === "spz") {
    throw new Error(
      "SPZ playback is not supported in this spike (NGSP decode deferred: the repo records the reference codec licence as unresolved)",
    );
  }

  if (format === "ply") return parsePly(bytes);
  if (format === "splat") return parseSplat(bytes);
  throw new Error("unsupported splat scene format (expected .splat, .ply, or .spz)");
}

export type OrbitCamera = {
  yaw: number;
  pitch: number;
  distance: number;
  target: readonly [number, number, number];
};

export type Vec3 = readonly [number, number, number];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

export function initialCamera(scene: SplatScene): OrbitCamera {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < scene.count; i += 1) {
    const x = scene.positions[i * 3]!;
    const y = scene.positions[i * 3 + 1]!;
    const z = scene.positions[i * 3 + 2]!;
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    minZ = Math.min(minZ, z);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
    maxZ = Math.max(maxZ, z);
  }

  const center: Vec3 = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
  let radius = 0;
  for (let i = 0; i < scene.count; i += 1) {
    const dx = scene.positions[i * 3]! - center[0];
    const dy = scene.positions[i * 3 + 1]! - center[1];
    const dz = scene.positions[i * 3 + 2]! - center[2];
    radius = Math.max(radius, Math.hypot(dx, dy, dz));
  }

  return { yaw: 0.5, pitch: 0.25, distance: radius > 0 ? radius * 2.5 : 2, target: center };
}

export function orbitCamera(camera: OrbitCamera, deltaX: number, deltaY: number): OrbitCamera {
  return {
    ...camera,
    yaw: camera.yaw - deltaX * 0.01,
    pitch: clamp(camera.pitch + deltaY * 0.01, -MAX_CAMERA_PITCH, MAX_CAMERA_PITCH),
  };
}

export function zoomCamera(camera: OrbitCamera, factor: number): OrbitCamera {
  if (!Number.isFinite(factor) || factor <= 0) return camera;
  return {
    ...camera,
    distance: clamp(camera.distance * factor, MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE),
  };
}

export function cameraPosition(camera: OrbitCamera): Vec3 {
  const cosPitch = Math.cos(camera.pitch);
  return [
    camera.target[0] + camera.distance * cosPitch * Math.sin(camera.yaw),
    camera.target[1] + camera.distance * Math.sin(camera.pitch),
    camera.target[2] + camera.distance * cosPitch * Math.cos(camera.yaw),
  ];
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize(a: Vec3): Vec3 {
  const length = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / length, a[1] / length, a[2] / length];
}

function multiply4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;
      for (let k = 0; k < 4; k += 1) sum += a[k * 4 + row]! * b[col * 4 + k]!;
      out[col * 4 + row] = sum;
    }
  }

  return out;
}

export function viewProjection(camera: OrbitCamera, aspect: number): Float32Array {
  const eye = cameraPosition(camera);
  const forward = normalize(sub(camera.target, eye));
  const right = normalize(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  const view = new Float32Array([
    right[0],
    up[0],
    -forward[0],
    0,
    right[1],
    up[1],
    -forward[1],
    0,
    right[2],
    up[2],
    -forward[2],
    0,
    -dot(right, eye),
    -dot(up, eye),
    dot(forward, eye),
    1,
  ]);

  const fov = Math.PI / 3;
  const near = Math.max(0.001, camera.distance * 0.01);
  const far = Math.max(100, camera.distance * 100);
  const f = 1 / Math.tan(fov / 2);
  const nf = 1 / (near - far);
  const projection = new Float32Array([
    f / Math.max(aspect, 0.001),
    0,
    0,
    0,
    0,
    f,
    0,
    0,
    0,
    0,
    (far + near) * nf,
    -1,
    0,
    0,
    2 * far * near * nf,
    0,
  ]);

  return multiply4(projection, view);
}

export function projectPoint(
  camera: OrbitCamera,
  point: Vec3,
  aspect = 1,
): [number, number, number, number] {
  const m = viewProjection(camera, aspect);
  const x = point[0], y = point[1], z = point[2];
  const clipX = m[0]! * x + m[4]! * y + m[8]! * z + m[12]!;
  const clipY = m[1]! * x + m[5]! * y + m[9]! * z + m[13]!;
  const clipZ = m[2]! * x + m[6]! * y + m[10]! * z + m[14]!;
  const clipW = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
  return [clipX / clipW, clipY / clipW, clipZ / clipW, clipW];
}

export type SplatViewerSource =
  | { url: string; name?: string; }
  | { bytes: Uint8Array; name?: string; };

export type ViewerFetch = (
  input: RequestInfo | URL,
  init?: RequestInit,
) => Promise<Response>;

export type SplatViewerHandle = {
  canvas: HTMLCanvasElement;
  load: () => Promise<void>;
  dispose: () => void;
};

const VERTEX_SHADER = `
attribute vec3 a_position;
attribute vec3 a_scale;
attribute vec4 a_color;
uniform mat4 u_viewProjection;
uniform float u_viewportHeight;
uniform float u_fallbackScale;
varying vec4 v_color;

void main() {
  vec4 clip = u_viewProjection * vec4(a_position, 1.0);
  if (clip.w <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
  } else {
    gl_Position = clip;
    float scale = max(max(a_scale.x, max(a_scale.y, a_scale.z)), u_fallbackScale);
    gl_PointSize = clamp((scale * u_viewportHeight) / clip.w, 2.0, 96.0);
  }
  v_color = a_color;
}
`;

const FRAGMENT_SHADER = `
precision mediump float;
varying vec4 v_color;

void main() {
  vec2 delta = gl_PointCoord - vec2(0.5);
  float radius2 = dot(delta, delta);
  if (radius2 > 0.25) discard;
  float falloff = exp(-12.0 * radius2);
  gl_FragColor = vec4(v_color.rgb, v_color.a * falloff);
}
`;

function compileProgram(gl: WebGLRenderingContext): WebGLProgram {
  const compile = (type: number, source: string): WebGLShader => {
    const shader = gl.createShader(type);
    if (shader === null) throw new Error("could not create WebGL shader");
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) ?? "WebGL shader compile failed");
    }

    return shader;
  };

  const program = gl.createProgram();
  if (program === null) throw new Error("could not create WebGL program");
  const vertex = compile(gl.VERTEX_SHADER, VERTEX_SHADER);
  const fragment = compile(gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program) ?? "WebGL program link failed");
  }

  return program;
}

function fallbackScale(scene: SplatScene): number {
  let radius = 0;
  const center = initialCamera(scene).target;
  for (let i = 0; i < scene.count; i += 1) {
    radius = Math.max(
      radius,
      Math.hypot(
        scene.positions[i * 3]! - center[0],
        scene.positions[i * 3 + 1]! - center[1],
        scene.positions[i * 3 + 2]! - center[2],
      ),
    );
  }

  return radius > 0 ? radius * 0.04 : 0.05;
}

export function mountSplatViewer(
  host: HTMLElement,
  source: SplatViewerSource,
  doFetch: ViewerFetch = fetch,
): SplatViewerHandle {
  const canvas = el("canvas");
  canvas.className = "splat-viewer-canvas";
  canvas.width = 640;
  canvas.height = 420;
  const note = el(
    "p",
    "Read-only splat preview (orbit: drag, zoom: wheel). Rasterisation may differ across GPUs/browsers; no byte-identical output claim.",
  );

  note.className = "splat-viewer-note";
  const status = el("p", "loading splat…");
  status.className = "splat-viewer-status";
  host.append(canvas, note, status);

  // dispose removes every node this mount created (canvas, note, status);
  // no wrapper node exists and nothing caller-owned is removed.
  const removeDom = (): void => {
    canvas.remove();
    note.remove();
    status.remove();
  };

  const handle: SplatViewerHandle = {
    canvas,
    load: () => Promise.resolve(),
    dispose: removeDom,
  };

  const gl = typeof canvas.getContext === "function"
    ? canvas.getContext("webgl") ?? canvas.getContext("experimental-webgl")
    : null;

  if (gl === null) {
    status.textContent = "WebGL unavailable in this browser — splat preview not loaded";
    canvas.style.display = "none";
    return handle;
  }

  let program: WebGLProgram;
  try {
    program = compileProgram(gl as WebGLRenderingContext);
  } catch (err: unknown) {
    status.textContent = err instanceof Error ? err.message : "WebGL setup failed";
    canvas.style.display = "none";
    return handle;
  }

  const context = gl as WebGLRenderingContext;
  let camera: OrbitCamera | null = null;
  let pointCount = 0;
  let pointFallback = 0.05;
  let dragging = false;
  let lastX = 0;
  let lastY = 0;
  const positionBuffer = context.createBuffer();
  const scaleBuffer = context.createBuffer();
  const colorBuffer = context.createBuffer();
  const positionLoc = context.getAttribLocation(program, "a_position");
  const scaleLoc = context.getAttribLocation(program, "a_scale");
  const colorLoc = context.getAttribLocation(program, "a_color");
  const viewProjectionLoc = context.getUniformLocation(program, "u_viewProjection");
  const viewportHeightLoc = context.getUniformLocation(program, "u_viewportHeight");
  const fallbackLoc = context.getUniformLocation(program, "u_fallbackScale");

  const bind = (
    buffer: WebGLBuffer | null,
    location: number,
    size: number,
  ): void => {
    if (buffer === null || location < 0) return;
    context.bindBuffer(context.ARRAY_BUFFER, buffer);
    context.enableVertexAttribArray(location);
    context.vertexAttribPointer(location, size, context.FLOAT, false, 0, 0);
  };

  const draw = (): void => {
    if (camera === null) return;
    context.viewport(0, 0, canvas.width, canvas.height);
    context.clearColor(0, 0, 0, 0);
    context.clear(context.COLOR_BUFFER_BIT);
    context.useProgram(program);
    context.enable(context.BLEND);
    context.blendFunc(context.SRC_ALPHA, context.ONE_MINUS_SRC_ALPHA);
    bind(positionBuffer, positionLoc, 3);
    bind(scaleBuffer, scaleLoc, 3);
    bind(colorBuffer, colorLoc, 4);
    context.uniformMatrix4fv(
      viewProjectionLoc,
      false,
      viewProjection(camera, canvas.width / canvas.height),
    );

    context.uniform1f(viewportHeightLoc, canvas.height);
    context.uniform1f(fallbackLoc, pointFallback);
    context.drawArrays(context.POINTS, 0, pointCount);
  };

  const onDown = (event: PointerEvent): void => {
    dragging = true;
    lastX = event.clientX;
    lastY = event.clientY;
    canvas.setPointerCapture?.(event.pointerId);
  };

  const onMove = (event: PointerEvent): void => {
    if (!dragging || camera === null) return;
    camera = orbitCamera(camera, event.clientX - lastX, event.clientY - lastY);
    lastX = event.clientX;
    lastY = event.clientY;
    draw();
  };

  const onUp = (): void => {
    dragging = false;
  };

  const onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    if (camera === null) return;
    camera = zoomCamera(camera, Math.exp(event.deltaY * 0.001));
    draw();
  };

  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  handle.dispose = (): void => {
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
    canvas.removeEventListener("wheel", onWheel);
    context.deleteBuffer(positionBuffer);
    context.deleteBuffer(scaleBuffer);
    context.deleteBuffer(colorBuffer);
    context.deleteProgram(program);
    removeDom();
  };

  handle.load = async (): Promise<void> => {
    try {
      let bytes: Uint8Array;
      if ("bytes" in source) {
        bytes = source.bytes;
      } else {
        const response = await doFetch(source.url, {});
        if (!response.ok) throw new Error(`HTTP ${response.status} loading splat scene`);
        bytes = new Uint8Array(await response.arrayBuffer());
      }

      const name = source.name ?? ("url" in source ? source.url : "");
      const scene = parseSplatScene(bytes, name);
      const upload = (buffer: WebGLBuffer | null, data: Float32Array): void => {
        if (buffer === null) return;
        context.bindBuffer(context.ARRAY_BUFFER, buffer);
        context.bufferData(context.ARRAY_BUFFER, data, context.STATIC_DRAW);
      };

      upload(positionBuffer, scene.positions);
      upload(scaleBuffer, scene.scales);
      upload(colorBuffer, scene.colors);
      pointCount = scene.count;
      pointFallback = fallbackScale(scene);
      camera = initialCamera(scene);
      status.textContent = `${scene.format} scene — ${scene.count} points (read-only)`;
      draw();
    } catch (err: unknown) {
      status.textContent = `splat load failed — ${
        err instanceof Error ? err.message : String(err)
      }`;
    }
  };

  return handle;
}
