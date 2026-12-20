//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

/// One Blender asset job (`POST /v1/jobs/blender`).
///
/// The route admits the job asynchronously: it answers `202` with the
/// registry id, and the lifecycle runs through `GET /v1/jobs` and
/// `GET /v1/events` like every other job class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobRequest {
    /// The mesh the job works on.
    pub input: BlenderJobInput,
    /// Tagged `{ "op": ... }` records in execution order — the only wire
    /// shape. Array/tuple stages and internal recipe stage names are not
    /// accepted; an unknown `op` is a named 400.
    pub stages: Vec<BlenderStage>,
    /// Job-wide parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<BlenderJobParams>,
    /// The engine contract the caller expects; checked before Blender starts.
    pub engine: BlenderEngine,
    /// The output limits the caller expects.
    pub output: BlenderOutput,
    /// The manifest schema version the caller expects (currently `1`).
    pub manifest: u32,
}

/// The mesh a Blender job works on. The mesh is read from the artifact
/// store by id — the route never accepts a filesystem path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobInput {
    /// The stored artifact id: the 64-hex sha256 of the content.
    pub asset_id: String,
    /// The format the stored mesh is in.
    pub format: BlenderMeshFormat,
    /// The sha256 the caller expects; a mismatch is rejected before the
    /// Blender process starts.
    pub sha256: String,
}

/// The mesh formats a Blender job can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlenderMeshFormat {
    /// Binary glTF.
    Glb,
    /// Wavefront OBJ.
    Obj,
    /// Stanford PLY.
    Ply,
}

/// Job-wide parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobParams {
    /// The seed recorded in the manifest. The recipe is deterministic, so
    /// the seed is metadata, not entropy.
    #[serde(default)]
    pub seed: u64,
    /// The artifact name prefix; defaults to `output` (the artifacts land
    /// as `output.glb`, `output_color.png`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    /// The job's wall-clock bound in seconds (default 600, max 3600). The
    /// process group is killed when it expires.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
}

/// The engine contract a Blender job expects. Both fields are checked
/// against the installed engine before the process starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderEngine {
    /// The Blender version the caller expects (e.g. `"4.5.15"`).
    pub blender_version: String,
    /// The recipe content pin: the sha256 of the embedded recipe BYTES
    /// (`recipe_sha256()`, 64 lowercase hex). Absent = the caller pins no
    /// recipe (the server runs its current one); present = the digest must
    /// match, so a recipe change is a named 409
    /// (`blender_script_version_mismatch`) instead of a silently different
    /// result. This is a CONTENT digest only: a digest of a script path (or
    /// of any other string) can never match and is rejected the same way.
    /// A caller that cannot compute the byte digest omits the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_version: Option<String>,
}

/// The output limits a Blender job expects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderOutput {
    /// The output format the caller expects (currently `"glb"`).
    pub format: String,
    /// The byte cap for the produced artifacts.
    pub max_bytes: u64,
}

/// One stage of a Blender job, in execution order, as a tagged record
/// (`{ "op": "uv_unpack", "margin": … }`). The vocabulary is closed: these
/// `snake_case` `op` tags are the only wire names — internal Rust variant
/// names and array/tuple shapes are never part of this contract. An
/// unknown `op` is rejected as a named 400 at the route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BlenderStage {
    /// Smart UV project.
    UvUnpack {
        /// The island margin in Blender units.
        margin: f64,
    },
    /// Pack the file-backed images into the blend.
    UvPack,
    /// Voxel remesh.
    VoxelRemesh {
        /// The voxel size in Blender units.
        voxel_size: f64,
    },
    /// Quadriflow retopology.
    Quadriflow {
        /// The target face count.
        target_faces: u64,
    },
    /// Attach a texture through a `ShaderNodeTexImage`.
    AttachTexture {
        /// The stored artifact id of the image to attach.
        image_id: String,
        /// The node name to create.
        node: String,
    },
    /// Bake maps to PNG files.
    Bake {
        /// The maps to bake.
        maps: Vec<BlenderBakeMap>,
        /// The square resolution of the baked maps.
        resolution: u32,
    },
    /// Export the scene as a binary glTF.
    ExportGlb,
    /// Render a turntable preview: `frames` views around the object, tiled
    /// into one image (the workspace has no animated webp encoder, so the
    /// turntable ships as one still).
    Turntable {
        /// How many views to render (1..=8).
        frames: u32,
        /// The square resolution of each view (16..=1024).
        resolution: u32,
    },
    /// Emit one thumbnail still plus one still per turntable view.
    Thumbnail {
        /// How many views to render (1..=8).
        frames: u32,
        /// The square resolution of each view (16..=1024).
        resolution: u32,
    },
}

/// The maps a bake can produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BlenderBakeMap {
    /// The diffuse colour map.
    Color,
    /// The tangent-space normal map.
    Normal,
    /// The roughness map.
    Roughness,
    /// The metalness map (linear).
    Metallic,
    /// The ambient-occlusion map (linear).
    Ao,
    /// The height/displacement map (linear).
    Height,
}

/// 202 acceptance body (`POST /v1/jobs/blender`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct BlenderJobAccepted {
    /// Registry job id (`job_<ulid>`); matches `GET /v1/jobs`, the
    /// `X-Job-Id` header and the cancel route while the job is live.
    pub job_id: String,
    /// The state at acceptance: always `"queued"`.
    pub status: String,
    /// Bundle id (ULID) under `<data_dir>/jobs/{bundle}/` — the manifest and
    /// the artifacts land there. Absent when the server runs without a data
    /// dir (bundles are disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

/// The typed completion record of a Blender asset job: the same shape the
/// bundle's `manifest.json` carries. The writer is
/// `routes/blender_exec.rs::manifest_record`, and a unit test there pins
/// this DTO to it — the file on disk and this contract cannot drift apart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobCompletion {
    /// The manifest schema version (currently `1`).
    pub manifest: u32,
    /// The Blender version that ran the job.
    pub blender_version: String,
    /// The recipe version that ran the job.
    pub recipe_version: String,
    /// The sha256 of the recipe bytes that ran the job.
    pub recipe_sha256: String,
    /// The job, echoed back.
    pub job: BlenderJobCompletionJob,
    /// The produced artifacts, in recipe order.
    pub artifacts: Vec<BlenderJobCompletionArtifact>,
    /// Non-fatal notes from the recipe.
    pub warnings: Vec<String>,
    /// The progress events the recipe reported.
    pub progress: Vec<BlenderJobCompletionProgress>,
}

/// The echoed job inside a [`BlenderJobCompletion`]: what ran, without any
/// filesystem path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobCompletionJob {
    /// The mesh the job consumed.
    pub input: BlenderJobCompletionInput,
    /// The stages as requested (the request echo).
    pub stages: Vec<BlenderStage>,
    /// The artifact name prefix the job used.
    pub prefix: String,
    /// The seed recorded for the job (metadata, not entropy).
    pub seed: u64,
}

/// The mesh a [`BlenderJobCompletion`] records as consumed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobCompletionInput {
    /// The artifact-store id of the mesh (its sha256).
    pub artifact_id: String,
    /// The mesh format (`glb`, `obj` or `ply`).
    pub format: String,
}

/// One produced artifact in a [`BlenderJobCompletion`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobCompletionArtifact {
    /// The bundle file name (never a staging path).
    pub name: String,
    /// Content-addressed id of the promoted artifact in the registry
    /// (`GET /v1/artifacts/{id}/bytes`); the digest recorded in the
    /// bundle's `manifest.json`.
    pub artifact_id: String,
    /// What it is (`map`, `model` or the `preview` strip).
    pub kind: String,
    /// Its size in bytes (post-conversion for the preview).
    pub bytes: u64,
    /// Its sha256 (of the bundle bytes).
    pub sha256: String,
}

/// One progress event a [`BlenderJobCompletion`] records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BlenderJobCompletionProgress {
    /// The stage the event belongs to.
    pub stage: String,
    /// What happened: `start`, `done` or `cancelled`.
    pub event: String,
}

/// One closed `OpenSCAD` parametric prop (`POST /v1/jobs/openscad`). Dimensions
/// are millimetres. The server generates the recipe from these typed values;
/// raw SCAD, paths, argv, Python, shell strings and plug-ins are not accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenScadProp {
    /// A rectangular box.
    Box {
        /// Width in millimetres.
        width_mm: f64,
        /// Depth in millimetres.
        depth_mm: f64,
        /// Height in millimetres.
        height_mm: f64,
    },
    /// A circular cylinder.
    Cylinder {
        /// Diameter in millimetres.
        diameter_mm: f64,
        /// Height in millimetres.
        height_mm: f64,
        /// Number of segments around the circumference.
        segments: u32,
    },
}

/// One typed `OpenSCAD` prop job (`POST /v1/jobs/openscad`). The route admits
/// the job asynchronously and publishes one STL artifact on success.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadJobRequest {
    /// The manifest schema version the caller expects (currently `1`).
    pub manifest: u8,
    /// The closed parametric prop to generate.
    pub prop: OpenScadProp,
    /// The exact engine version contract; checked before `OpenSCAD` starts.
    pub engine: OpenScadEngine,
    /// The output limits the caller expects. STL is the only v1 output.
    pub output: OpenScadOutput,
    /// The job's wall-clock bound in seconds. Omitted uses the advertised
    /// default; the process group is killed when it expires.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
}

/// The engine contract an `OpenSCAD` job expects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadEngine {
    /// The exact `OpenSCAD` version the caller expects (e.g. `"2021.01"`).
    pub openscad_version: String,
}

/// The output limits an `OpenSCAD` job expects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadOutput {
    /// The byte cap for the produced STL artifact.
    pub max_bytes: u64,
}

/// 202 acceptance body (`POST /v1/jobs/openscad`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct OpenScadJobAccepted {
    /// Registry job id (`job_<ulid>`); matches `GET /v1/jobs`, the
    /// `X-Job-Id` header and the cancel route while the job is live.
    pub job_id: String,
    /// The state at acceptance: always `"queued"`.
    pub status: String,
    /// Bundle id (ULID) under `<data_dir>/jobs/{bundle}/` — the manifest and
    /// STL artifact land there. Absent when bundles are disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

/// The typed completion record of an `OpenSCAD` prop job: the same shape the
/// bundle's `manifest.json` carries. Every field is path-free.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadJobCompletion {
    /// The manifest schema version (currently `1`).
    pub manifest: u8,
    /// The `OpenSCAD` version that ran the job.
    pub openscad_version: String,
    /// The recipe version that ran the job (currently `"prop/v1"`).
    pub recipe_version: String,
    /// The sha256 of the generated recipe bytes that ran the job.
    pub recipe_sha256: String,
    /// The canonical job parameters, echoed back.
    pub job: OpenScadJobCompletionJob,
    /// The produced artifacts, in recipe order.
    pub artifacts: Vec<OpenScadJobCompletionArtifact>,
    /// Non-fatal notes from the recipe.
    pub warnings: Vec<String>,
    /// Geometry statistics computed from the produced STL.
    pub stats: OpenScadJobCompletionStats,
}

/// The echoed job inside an [`OpenScadJobCompletion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadJobCompletionJob {
    /// The canonical prop that ran, without any executable recipe text.
    pub prop: OpenScadProp,
}

/// One produced artifact in an [`OpenScadJobCompletion`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadJobCompletionArtifact {
    /// The bundle file name (never a staging path).
    pub name: String,
    /// What it is (`"stl"` in v1).
    pub kind: String,
    /// Its size in bytes.
    pub bytes: u64,
    /// Its sha256 (of the bundle bytes).
    pub sha256: String,
    /// Content-addressed id of the promoted artifact in the registry
    /// (`GET /v1/artifacts/{id}/bytes`).
    pub artifact_id: String,
}

/// Geometry statistics for an [`OpenScadJobCompletion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenScadJobCompletionStats {
    /// Number of triangles in the STL.
    pub triangles: u64,
    /// Minimum mesh corner `[x, y, z]`, in millimetres.
    pub min_mm: [f64; 3],
    /// Maximum mesh corner `[x, y, z]`, in millimetres.
    pub max_mm: [f64; 3],
}

/// Schema version of [`EngineBundleManifest`]; bump on any breaking
/// wire-shape change so importers can refuse manifests they do not
/// understand. Additive optional fields keep the version: a reader must
/// default absent fields to unknown.
pub const ENGINE_BUNDLE_SCHEMA_VERSION: u32 = 1;

/// Engine target profile of an export bundle
/// (`FEAT-game-engine-export-bundles`). The profile selects the glTF
/// extension allowlist the verifier enforces: the Bevy profile hard-denies
/// compression/animation extensions and splat payloads, which ride the
/// web/Godot profiles only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EngineBundleProfile {
    /// Godot 4 headless-import target (`godot --headless --import`).
    Godot,
    /// Bevy target: strict extension allowlist, no splats.
    Bevy,
    /// Web-viewer target: same manifest, splats allowed.
    Web,
}

/// One hashed file recorded in an [`EngineBundleManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleFile {
    /// Bundle-relative file name (never a path); `manifest.json` itself is
    /// never listed.
    pub name: String,
    /// Lowercase hex SHA-256 of the file bytes.
    pub sha256: String,
}

/// The bundle's glTF payload: hash plus the extension vocabulary the
/// verifier gates per [`EngineBundleProfile`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleGlb {
    /// Bundle-relative GLB file name (never a path).
    pub name: String,
    /// Lowercase hex SHA-256 of the GLB bytes.
    pub sha256: String,
    /// `extensionsUsed` vocabulary of the GLB (exact extension names, e.g.
    /// `"KHR_materials_clearcoat"`); the verifier denies profile-forbidden
    /// entries by name.
    pub extensions: Vec<String>,
}

/// Texture-map role: the per-map contract the Godot importer needs (a
/// normal map mistagged sRGB double-gammas on import).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EngineTextureRole {
    /// Base color (sRGB).
    Albedo,
    /// Tangent-space normal (linear).
    Normal,
    /// Roughness (linear).
    Roughness,
    /// Metalness (linear).
    Metalness,
    /// Ambient occlusion (linear).
    Ao,
    /// Height/displacement (linear).
    Height,
    /// Packed occlusion/roughness/metalness (linear).
    Orm,
    /// Emissive (sRGB).
    Emissive,
}

/// Per-map colorspace: color maps are sRGB, data maps are linear. The
/// manifest carries it so importers never re-derive it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EngineTextureColorspace {
    /// Color map (albedo, emissive).
    Srgb,
    /// Data map (normal, roughness, metalness, AO, height, ORM).
    Linear,
}

/// One texture map in an export bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleTexture {
    /// Bundle-relative file name (never a path).
    pub name: String,
    /// Lowercase hex SHA-256 of the file bytes.
    pub sha256: String,
    /// Map role (selects the importer slot).
    pub role: EngineTextureRole,
    /// Map colorspace (selects the importer decode).
    pub colorspace: EngineTextureColorspace,
    /// Map width in pixels.
    pub width: u32,
    /// Map height in pixels.
    pub height: u32,
}

/// The versioned export-bundle manifest: the `manifest.json` written beside
/// the artifacts and consumed by loop-lore/Godot (honkbox emits it, never
/// imports engine projects). Every listed file is hash-pinned; the verifier
/// re-hashes each one from disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleManifest {
    /// Manifest schema version ([`ENGINE_BUNDLE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Engine target profile (selects the extension allowlist).
    pub profile: EngineBundleProfile,
    /// The bundle's glTF payload.
    pub glb: EngineBundleGlb,
    /// PBR texture maps (may be empty for untextured meshes).
    pub textures: Vec<EngineBundleTexture>,
    /// Splat payloads (must be empty for the Bevy profile).
    pub splats: Vec<EngineBundleFile>,
    /// Producing honkbox version (`CARGO_PKG_VERSION` at write time).
    pub honkbox_version: String,
    /// Producing tool and version (e.g. `"blender:4.2"`, `"oiiotool:3.0"`,
    /// `"honkbox-synthetic:1"` for test fixtures).
    pub producer: String,
    /// Unit system of the geometry (`origin` offsets and LOD levels are in
    /// it). Omitted when the producer did not record it: absent means
    /// unknown, not zero and not an implied unit. An importer MAY choose a
    /// fallback (glTF's default is metres) but the manifest does not imply
    /// one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<String>,
    /// Up axis the geometry was authored against; omitted when unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up_axis: Option<EngineBundleUpAxis>,
    /// Import-time origin offset; omitted when no offset is recorded (never
    /// an implicit zero triple).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<EngineBundleOrigin>,
    /// The LOD fragment shipped beside the manifest, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lod_set: Option<EngineBundleLodSetRef>,
    /// Source-asset provenance, if the producer recorded it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<EngineBundleProvenance>,
    /// Animation readiness, if the producer assessed it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub animation_readiness: Option<EngineBundleAnimationReadiness>,
}

/// The verification result for one bundle directory: what was checked. Any
/// failure is a typed error, never a partial report — a bundle either
/// verifies whole or it does not ship.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleReport {
    /// Manifest schema version that verified.
    pub schema_version: u32,
    /// Engine target profile that verified.
    pub profile: EngineBundleProfile,
    /// Files re-hashed from disk (GLB + textures + splats + LOD fragment).
    pub files_checked: u64,
}

/// Up axis a bundle's geometry was authored against. glTF, Godot and Bevy
/// are Y-up; Blender and `OpenSCAD` are Z-up. Closed set: any other value is
/// refused at parse time, never silently reinterpreted as Y-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EngineBundleUpAxis {
    /// `+Y` up (glTF 2.0, Godot, Bevy).
    YUp,
    /// `+Z` up (Blender, `OpenSCAD`).
    ZUp,
}

/// Import-time origin offset of a bundle's geometry, expressed in the
/// manifest's `units` and against its `up_axis`. Every component must be
/// finite; the writer and verifier refuse NaN/±Infinity by name.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleOrigin {
    /// X offset.
    pub x: f64,
    /// Y offset.
    pub y: f64,
    /// Z offset.
    pub z: f64,
}

/// Reference to the versioned LOD fragment shipped beside the manifest: the
/// `LodSet` shape from `honkbox-external-tools::lod`, with the fragment
/// version carried here so a future ladder shape is not mistaken for this
/// one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleLodSetRef {
    /// LOD fragment manifest version (`LOD_MANIFEST_VERSION` at write time).
    pub manifest_version: u32,
    /// Bundle-relative fragment file name (never a path).
    pub name: String,
    /// Lowercase hex SHA-256 of the fragment bytes.
    pub sha256: String,
}

/// Where a bundle came from. Content-addressed and path-free: the source is
/// named by digest, never by a filesystem location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EngineBundleProvenance {
    /// Lowercase hex SHA-256 of the source asset, when the producer can
    /// attest it; omitted when unknown (never a zero digest).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    /// Ordered tool chain, each entry `<tool>:<version>`.
    #[serde(default)]
    pub toolchain: Vec<String>,
}

/// What an importer can expect from a bundle's animation data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EngineBundleAnimationReadiness {
    /// No rig and no clips: a static mesh.
    Static,
    /// A skeleton/skin is present; no clips are exported.
    Rigged,
    /// A rig plus exported animation clips.
    Animated,
}

/// Admission request for `POST /v1/scene-specs/plan`
/// (TASK-scene-spec-schema). `scene_spec` stays an untyped
/// [`serde_json::Value`] on the wire so the closed `scene-spec/v1` validator
/// — not this DTO — produces the exact named diagnostics at every nesting
/// level (`deny_unknown_fields` here would only name the top level).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneSpecPlanRequest {
    /// A `scene-spec/v1` document, validated in full before any artifact read.
    pub scene_spec: serde_json::Value,
    /// Persist the canonical bytes as a content-addressed artifact.
    #[serde(default)]
    pub persist: bool,
}

/// Deterministic seed plan for one view (`POST /v1/scene-specs/plan`).
///
/// The three seeds are the first draws of the server's `stage_stream` KDF for
/// `scene-spec/v1/<stage>/<view_id>` (stages `setup`, `render`, `post`), so
/// they match what the job layer derives without re-deriving anything.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneSpecViewSeedPlan {
    /// Id of the view this plan belongs to.
    pub view_id: String,
    /// Id of the camera the view renders through.
    pub camera_id: String,
    /// Output width in pixels (1 through 8192).
    pub width: u32,
    /// Output height in pixels (1 through 8192).
    pub height: u32,
    /// First ordered safe scene-relative output name of the view.
    pub output_name: String,
    /// First draw of the view's `setup` stage stream.
    pub setup_seed: u64,
    /// First draw of the view's `render` stage stream.
    pub render_seed: u64,
    /// First draw of the view's `post` stage stream.
    pub post_seed: u64,
}

/// One declared scene asset the server resolved against the artifact store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneSpecResolvedAsset {
    /// Stable id, equal to the [`SceneSpecResolvedAsset::sha256`].
    pub asset_id: String,
    /// Lowercase hex `SHA-256` of the stored bytes.
    pub sha256: String,
    /// Snake-case semantic role (`mesh`, `albedo`, ...).
    pub role: String,
    /// Stored byte count.
    pub bytes: u64,
}

/// `200` body of `POST /v1/scene-specs/plan`: the canonical scene digest, the
/// resolved asset closure and the ordered per-view seed plan. No job id,
/// timestamp, duration or queue data ever appears here — the same input
/// always produces byte-identical canonical JSON, the same digest and the
/// same ordered plan, with zero LLM or Blender invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SceneSpecPlanResponse {
    /// Echoed schema identifier (`scene-spec/v1`).
    pub schema_version: String,
    /// Echoed closed engine target (`blender_cycles_cpu`).
    pub engine_target: String,
    /// Lowercase hex `SHA-256` of the canonical JSON bytes.
    pub scene_sha256: String,
    /// Canonical JSON byte count.
    pub canonical_bytes: u64,
    /// Content-addressed id of the persisted canonical bytes
    /// (`persist: true` with a configured data dir only).
    pub canonical_artifact_id: Option<String>,
    /// Every declared asset, resolved against the artifact store.
    pub assets: Vec<SceneSpecResolvedAsset>,
    /// Ordered seed plan of every declared view.
    pub views: Vec<SceneSpecViewSeedPlan>,
}
