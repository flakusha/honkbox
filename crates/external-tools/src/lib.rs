//! External tool registry (`TASK-external-tool-registry`).
//!
//! Discovers the external engines honkbox can drive — the Blender CLI,
//! `Material Maker`, a `ComfyUI` server, a `llama-server` and `Tesseract` — once,
//! caches the result, and re-probes only on an explicit reload. Nothing here links an
//! engine into the workspace and nothing here starts an engine: this crate
//! only *discovers*.
//!
//! Discovery is honest by construction: a missing tool reports
//! [`Unavailable::NotInstalled`], a present-but-misbehaving tool reports
//! [`Unavailable::ProbeFailed`] with the reason, and a capability is claimed
//! only after the probe that proves it succeeded. The server surface (DTO in
//! `crates/api-types`, the capabilities block, the 501 for a missing tool) is
//! wired by a follow-up hunk; this crate is the discovery half.
//!
//! Probes are startup/reload work, never per-request work: the Blender probe
//! spawns a process and the `ComfyUI` probe is an HTTP call, both bounded by
//! [`Config::timeout`].
//!
//! Limitation, stated plainly: a timed-out probe kills the direct child only,
//! not a process group — `killpg` lives in `libc` and the workspace forbids
//! `unsafe` everywhere. Process-group lifecycle is the job of
//! `TASK-process-supervisor`; the Blender probe itself spawns no helpers.

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Bound on how long the probe path waits for its drain threads after the
/// child is gone (a grandchild holding the pipes keeps them alive; past this
/// grace the output is discarded and the probe returns). Mirrors the process
/// supervisor's RF-F4 join bound.
const DRAIN_JOIN_GRACE: Duration = Duration::from_secs(2);

mod blender_addons;
mod blender_assets;
pub mod blender_rigging;
pub mod critique;
pub mod external_edit;
pub mod external_process;
pub mod external_upscale;
pub mod imagemagick;
pub mod llama_server;
mod lod;
pub mod material_generator;
pub mod model_bundle;
pub mod openscad;
pub mod polyhaven;
pub mod recipe;
pub mod render_verify;
pub mod scene_render;
pub mod scene_spec;
mod sdcpp_ladder;
pub mod shader_validate;
pub mod sherpa_diar;
pub mod sidecar_pin;
pub mod splat_turntable;
pub mod svg_generator;
pub mod tesseract;
mod texture_postprocess;
pub mod unirig;
pub mod vkgs;

pub use blender_addons::{AddonInfo, AddonTier, BlenderAddons, OperatorInfo};
pub use blender_assets::{
    AssetArtifact, AssetError, AssetJob, AssetManifest, AssetSource, AssetStage, BakeArtifact,
    BakeContract, BakeManifest, BakeMap, BakeSettings, BakeTarget, BakeType, BakeView, MeshFormat,
    Primitive, ProgressEvent, RECIPE_VERSION, RecipeFiles, build_bake_manifest, build_manifest,
    plan_bake, prepare, recipe_bake_pass, recipe_sha256, run as run_asset_job, structured_error,
    write_bake_manifest,
};
pub use critique::{
    CRITIQUE_SCHEMA, CritiqueError, CritiqueV1, EnginePins, RenderRef, RenderSet, apply_edits,
    validate_sidecar,
};
pub use honkbox_residency::{bucket_dir, scratch_dir, tmp_root};
pub use lod::{
    Decimation, LOD_MANIFEST_VERSION, LodError, LodLevel, LodSet, MAX_LEVELS, ValidatedLodSet,
    canonical_json as lod_canonical_json, level_name, split_file_name, split_level_name,
    validate as lod_validate,
};
pub use render_verify::{
    IterationRecord, RenderArtifact, ReplayPart, RoundOutput, replay as replay_render,
};
pub use scene_render::{
    MAX_ROUNDS, NoCritic, RecordedCritic, RenderError as SceneRenderError, RenderJob, RenderLoop,
    RenderRound,
};
pub use scene_spec::{
    Asset, AssetRole, Camera, EngineTarget, Light, LightType, Material, ObjectSpec, Projection,
    SCHEMA_ID, SceneSpec, SceneSpecError, TextureSlot, ValidatedScene, View, ViewPlan,
    canonical_json, stage_seed, validate,
};
pub use sdcpp_ladder::{
    SdCppLadderError, SdCppLadderStep, SdCppProbeRow, SdCppProbeStatus, SdCppSelection, SdCppSkip,
    SdCppSkipReason, select_sdcpp,
};
pub use texture_postprocess::{
    ColorSpace, DEFAULT_TILE_SIZE, InputMap, MapRole, MapSetReport, OiioTool, OrmPack, OutputMap,
    PostprocessError, PostprocessJob, PostprocessManifest, check_generated_map_set,
    probe as probe_texture_tools, run as run_texture_postprocess, status as texture_tools_status,
    validate_map_set,
};

/// Default `ComfyUI` base URL (loopback — honkbox is local-first).
pub const DEFAULT_COMFYUI_URL: &str = "http://127.0.0.1:8188";

/// Environment variable naming the operator-supplied `FFmpeg` binary.
pub const FFMPEG_ENV: &str = "HONKBOX_FFMPEG";

/// Binary used for `FFmpeg` when [`FFMPEG_ENV`] is unset.
pub const DEFAULT_FFMPEG: &str = "ffmpeg";

/// Environment variable naming the operator-supplied `FFprobe` binary.
pub const FFPROBE_ENV: &str = "HONKBOX_FFPROBE";

/// Binary used for `FFprobe` when [`FFPROBE_ENV`] is unset.
pub const DEFAULT_FFPROBE: &str = "ffprobe";

/// Marker the Blender Cycles probe prints before its JSON payload.
const CYCLES_MARKER: &str = "HONKBOX_CYCLES=";

/// Python expression that makes Blender print its Cycles device list.
const CYCLES_PROBE_EXPR: &str = "import bpy,json;p=bpy.context.preferences.addons['cycles'].preferences;p.get_devices();print('HONKBOX_CYCLES='+json.dumps([{'name':d.name,'type':d.type} for d in p.devices]))";

/// Closed vocabulary of external engines honkbox can drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToolId {
    /// Blender, driven headless through its command line.
    Blender,
    /// `ComfyUI`, driven through its HTTP API.
    ComfyUi,
    /// Material Maker, driven headless through its CLI export.
    MaterialMaker,
    /// The OIIO texture toolchain (`oiiotool` + `maketx`), driven as binaries.
    Oiio,
    /// The prebuilt `vk_gaussian_splatting` renderer (external binary).
    SplatRenderer,
    /// The external headless shader compile validator.
    ShaderValidator,
    /// The external `UniRig` auto-rigger (external binary).
    Unirig,
    /// Operator-provisioned `OpenSCAD`, driven through its command line.
    OpenScad,
    /// Operator-licensed `sbsrender` (Substance batch renderer), driven
    /// headless as an external process. Never parsed natively.
    SbsRender,
    /// A user-installed `llama-server` (PATH binary, optionally attached over
    /// its `OpenAI`-compatible HTTP API).
    LlamaServer,
    /// Operator-provisioned `Tesseract` OCR, driven through its CLI as a
    /// supervised external process (never linked).
    Tesseract,
    /// Operator-supplied `FFmpeg`: the registry discovers availability and
    /// version only; ad-hoc call sites still resolve their own binary.
    Ffmpeg,
    /// Operator-supplied `FFprobe`: the registry discovers availability and
    /// version only; call sites resolving it keep their own binary lookup.
    Ffprobe,
    /// Operator-installed `ImageMagick` CLI, driven through its command line
    /// as a supervised external process (never linked). It is a job tool with
    /// its own probe, not a registry-discovered capability.
    ImageMagick,
}

impl ToolId {
    /// Every tool the registry probes at discovery, in a stable order.
    pub const ALL: [ToolId; 12] = [
        ToolId::Blender,
        ToolId::ComfyUi,
        ToolId::MaterialMaker,
        ToolId::SplatRenderer,
        ToolId::ShaderValidator,
        ToolId::Unirig,
        ToolId::OpenScad,
        ToolId::SbsRender,
        ToolId::LlamaServer,
        ToolId::Tesseract,
        ToolId::Ffmpeg,
        ToolId::Ffprobe,
    ];

    /// Stable lowercase identifier (never user data).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blender => "blender",
            Self::ComfyUi => "comfyui",
            Self::MaterialMaker => "materialmaker",
            Self::Oiio => "oiio",
            Self::SplatRenderer => "splat_renderer",
            Self::ShaderValidator => "shader_validator",
            Self::Unirig => "unirig",
            Self::OpenScad => "openscad",
            Self::SbsRender => "sbsrender",
            Self::LlamaServer => "llama_server",
            Self::Tesseract => "tesseract",
            Self::Ffmpeg => "ffmpeg",
            Self::Ffprobe => "ffprobe",
            Self::ImageMagick => "imagemagick",
        }
    }
}

impl fmt::Display for ToolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A capability a tool is known to provide.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Capability {
    /// Headless rendering.
    Render,
    /// The Cycles add-on with a probed device list.
    Cycles,
    /// Workflow execution.
    Workflow,
    /// Headless `.ptex` export through the Material Maker CLI.
    MaterialMakerExport,
    /// Headless material baking through operator-licensed `sbsrender`
    /// (Substance `.sbsar` render as an external process).
    Material,
    /// A probed add-on (`"addon:<id>"`).
    Addon(String),
    /// A probed operator that runs headless (`"op:<id>"`).
    Operator(String),
    /// Tiled, MIP-mapped texture post-process (`oiiotool` + `maketx`).
    TexturePostprocess,
    /// A prebuilt Gaussian-splat renderer binary is available. A render is
    /// NOT exercised by the probe (no GPU work at discovery time).
    SplatRender,
    /// Sequencefile-driven renderer automation (camera preset, pipeline,
    /// headless screenshot).
    Sequencefile,
    /// Headless shader compile validation.
    ShaderValidate,
    /// Auto-rigging: skeleton + weights report for a generated mesh.
    AutoRig,
    /// Bounded parametric mesh generation.
    ParametricMesh,
    /// Supervised document OCR with word boxes and confidence
    /// (`tesseract`, `TASK-ocr-tesseract-cli-engine`).
    Ocr,
    /// An attached server answered `/health` and exposed `/v1/models`; the
    /// probe does NOT claim that honkbox routes inference through it yet.
    OpenAiCompat,
    /// A probed detail string (for example the sequencefile contract).
    Detail(String),
    /// The operator-installed `ImageMagick` CLI answered a version probe.
    /// Only the CLI itself is claimed; no composition operation is.
    ImageMagick,
    /// The operator-supplied `FFmpeg` CLI answered its version probe.
    /// Only the CLI itself is claimed; no mux/pack operation is.
    Ffmpeg,
    /// The operator-supplied `FFprobe` CLI answered its version probe.
    /// Only the CLI itself is claimed; no inspection operation is.
    Ffprobe,
}

impl Capability {
    /// Stable lowercase identifier (never user data).
    pub fn as_str(&self) -> &str {
        match self {
            Self::Render => "render",
            Self::Cycles => "cycles",
            Self::Workflow => "workflow",
            Self::MaterialMakerExport => "materialmaker/export",
            Self::Material => "material",
            Self::Addon(id) | Self::Operator(id) | Self::Detail(id) => id.as_str(),
            Self::TexturePostprocess => "texture_postprocess",
            Self::SplatRender => "splat_render",
            Self::Sequencefile => "sequencefile",
            Self::ShaderValidate => "shader_validate",
            Self::AutoRig => "auto_rig",
            Self::ParametricMesh => "parametric_mesh",
            Self::Ocr => "ocr",
            Self::OpenAiCompat => "openai_compat",
            Self::ImageMagick => "imagemagick",
            Self::Ffmpeg => "ffmpeg",
            Self::Ffprobe => "ffprobe",
        }
    }

    /// A probed add-on capability (`"addon:<id>"`).
    pub fn addon(id: &str) -> Self {
        Self::Addon(format!("addon:{id}"))
    }

    /// A probed headless operator capability (`"op:<id>"`).
    pub fn operator(id: &str) -> Self {
        Self::Operator(format!("op:{id}"))
    }

    /// A probed detail string, reported verbatim in capability details.
    pub fn detail(text: &str) -> Self {
        Self::Detail(text.to_owned())
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a tool cannot serve work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unavailable {
    /// The executable is not installed (or not where it was configured).
    NotInstalled,
    /// The tool is installed but the probe failed (timeout, unusable output).
    ProbeFailed(String),
}

impl fmt::Display for Unavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInstalled => f.write_str("not installed"),
            Self::ProbeFailed(reason) => write!(f, "probe failed: {reason}"),
        }
    }
}

impl std::error::Error for Unavailable {}

/// What one probe learned about one tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Status {
    /// Which tool this describes.
    pub id: ToolId,
    /// Version the tool reported, when it reported one.
    pub version: Option<String>,
    /// Capabilities the probe proved.
    pub capabilities: Vec<Capability>,
    /// Devices the tool can use (driver strings; never secrets).
    pub devices: Vec<String>,
    /// Why the tool is unavailable (`None` when it is available).
    pub unavailable: Option<Unavailable>,
}

impl Status {
    /// Whether the tool can serve work.
    pub fn is_available(&self) -> bool {
        self.unavailable.is_none()
    }
}

/// Where the tools live and how long a probe may take.
#[derive(Debug, Clone)]
pub struct Config {
    /// Blender executable (`None` → resolved on `PATH`).
    pub blender_path: Option<PathBuf>,
    /// `ComfyUI` base URL (`None` → [`DEFAULT_COMFYUI_URL`]).
    pub comfyui_url: Option<String>,
    /// Material Maker executable (`None` → resolved on `PATH`).
    pub materialmaker_path: Option<PathBuf>,
    /// Operator-licensed `sbsrender` executable (`None` → resolved on `PATH`).
    pub sbsrender_path: Option<PathBuf>,
    /// `OpenSCAD` executable (`None` → resolved on `PATH`).
    pub openscad_path: Option<PathBuf>,
    /// Optional `llama-server` base URL. `None` probes the binary only and
    /// claims no serving capability; `Some` also probes `/health` and
    /// `/v1/models` before [`Capability::OpenAiCompat`] is claimed.
    pub llama_server_url: Option<String>,
    /// `Tesseract` executable (`None` → resolved on `PATH`).
    pub tesseract_path: Option<PathBuf>,
    /// `ImageMagick` executable (`None` → resolved on `PATH`).
    pub imagemagick_path: Option<PathBuf>,
    /// Traineddata directory whose files the OCR cache identity hashes
    /// (`None` → `TESSDATA_PREFIX`, then conventional system locations).
    pub tessdata_dir: Option<PathBuf>,
    /// Per-probe timeout.
    pub timeout: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            blender_path: None,
            comfyui_url: None,
            materialmaker_path: None,
            sbsrender_path: None,
            openscad_path: None,
            llama_server_url: None,
            tesseract_path: None,
            imagemagick_path: None,
            tessdata_dir: None,
            timeout: Duration::from_secs(5),
        }
    }
}

impl Config {
    /// The `Tesseract` executable: the configured path, or `tesseract`
    /// resolved on `PATH`. Discovery and OCR jobs run the same binary.
    fn tesseract_binary(&self) -> PathBuf {
        self.tesseract_path
            .clone()
            .unwrap_or_else(|| PathBuf::from(tesseract::DEFAULT_BINARY))
    }
}

/// Registry of the external engines honkbox can drive.
#[derive(Debug)]
pub struct Registry {
    config: Config,
    client: reqwest::Client,
    statuses: Vec<Status>,
    /// Add-on and operator records of the last Blender probe.
    blender_addons: BlenderAddons,
}

/// Shared HTTP client for startup probes. Redirects stay off so a loopback
/// answer cannot move a probe off-host.
pub(crate) fn probe_client(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| {
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("redirect-free client")
        })
}

impl Registry {
    /// Probe every known tool once and cache the result.
    pub async fn discover(config: Config) -> Self {
        let client = probe_client(config.timeout);
        let mut registry = Self {
            config,
            client,
            statuses: Vec::new(),
            blender_addons: BlenderAddons::default(),
        };
        registry.reload().await;
        registry
    }

    /// A registry with fixed probe results, cached verbatim and in order —
    /// deterministic construction for test harnesses; nothing is probed.
    #[must_use]
    pub fn from_statuses(config: Config, statuses: Vec<Status>) -> Self {
        Self {
            config,
            client: probe_client(Config::default().timeout),
            statuses,
            blender_addons: BlenderAddons::default(),
        }
    }

    /// Re-probe every tool, replacing the cached statuses.
    ///
    /// The tools are independent - the Blender chain is a local subprocess
    /// chain, `ComfyUI` is an HTTP call - so they are probed CONCURRENTLY: a
    /// tool that hangs until the probe timeout must not serialize the other.
    /// The blocking chain runs on `spawn_blocking`, so it never occupies a
    /// runtime worker.
    #[allow(clippy::too_many_lines)] // thirteen bounded probes in one join
    pub async fn reload(&mut self) {
        let blender = tokio::task::spawn_blocking({
            let config = self.config.clone();
            move || probe_blender(&config)
        });
        let comfyui = probe_comfyui(&self.config, &self.client);
        let materialmaker = tokio::task::spawn_blocking({
            let config = self.config.clone();
            move || probe_materialmaker(&config)
        });
        let sbsrender = tokio::task::spawn_blocking({
            let config = self.config.clone();
            move || probe_sbsrender(&config)
        });
        let openscad = tokio::task::spawn_blocking({
            let config = self.config.clone();
            move || {
                let binary = config
                    .openscad_path
                    .clone()
                    .unwrap_or_else(|| PathBuf::from("openscad"));
                openscad::status(&binary, config.timeout)
            }
        });
        let tesseract = tokio::task::spawn_blocking({
            let config = self.config.clone();
            move || tesseract::status(&config.tesseract_binary(), config.timeout)
        });
        let timeout = self.config.timeout;
        let llama_server = tokio::task::spawn_blocking(move || {
            llama_server::probe(&llama_server::binary(), timeout)
        });
        let llama_endpoint = {
            let client = self.client.clone();
            let url = self.config.llama_server_url.clone();
            async move {
                match url {
                    Some(url) => Some(llama_server::probe_endpoint(&client, &url).await),
                    None => None,
                }
            }
        };
        let vkgs = tokio::task::spawn_blocking(move || vkgs::status(&vkgs::binary(), timeout));
        let shader = tokio::task::spawn_blocking(move || {
            shader_validate::status(&shader_validate::binary(), timeout)
        });
        let unirig =
            tokio::task::spawn_blocking(move || unirig::status(&unirig::binary(), timeout));
        let ffmpeg = tokio::task::spawn_blocking(move || {
            probe_media_tool(
                ToolId::Ffmpeg,
                Capability::Ffmpeg,
                &ffmpeg_binary(),
                timeout,
            )
        });
        let ffprobe = tokio::task::spawn_blocking(move || {
            probe_media_tool(
                ToolId::Ffprobe,
                Capability::Ffprobe,
                &ffprobe_binary(),
                timeout,
            )
        });
        let (
            blender,
            comfyui,
            materialmaker,
            sbsrender,
            llama_server,
            llama_endpoint,
            vkgs,
            shader,
            unirig,
            openscad,
            tesseract,
            ffmpeg,
            ffprobe,
        ) = tokio::join!(
            blender,
            comfyui,
            materialmaker,
            sbsrender,
            llama_server,
            llama_endpoint,
            vkgs,
            shader,
            unirig,
            openscad,
            tesseract,
            ffmpeg,
            ffprobe
        );
        let (blender_status, blender_addons) = match blender {
            Ok(probed) => probed,
            Err(join_error) => (
                unavailable_status(
                    ToolId::Blender,
                    Unavailable::ProbeFailed(join_error.to_string()),
                ),
                BlenderAddons::default(),
            ),
        };
        let materialmaker_status = materialmaker.unwrap_or_else(|err| {
            unavailable_status(
                ToolId::MaterialMaker,
                Unavailable::ProbeFailed(err.to_string()),
            )
        });
        let sbsrender_status = sbsrender.unwrap_or_else(|err| {
            unavailable_status(ToolId::SbsRender, Unavailable::ProbeFailed(err.to_string()))
        });
        let vkgs_status = vkgs.unwrap_or_else(|err| {
            unavailable_status(
                ToolId::SplatRenderer,
                Unavailable::ProbeFailed(err.to_string()),
            )
        });
        let shader_status = shader.unwrap_or_else(|err| {
            unavailable_status(
                ToolId::ShaderValidator,
                Unavailable::ProbeFailed(err.to_string()),
            )
        });
        let unirig_status = unirig.unwrap_or_else(|err| {
            unavailable_status(ToolId::Unirig, Unavailable::ProbeFailed(err.to_string()))
        });
        let openscad_status = openscad.unwrap_or_else(|err| {
            unavailable_status(ToolId::OpenScad, Unavailable::ProbeFailed(err.to_string()))
        });
        let tesseract_status = tesseract.unwrap_or_else(|err| {
            unavailable_status(ToolId::Tesseract, Unavailable::ProbeFailed(err.to_string()))
        });
        let ffmpeg_status = ffmpeg.unwrap_or_else(|err| {
            unavailable_status(ToolId::Ffmpeg, Unavailable::ProbeFailed(err.to_string()))
        });
        let ffprobe_status = ffprobe.unwrap_or_else(|err| {
            unavailable_status(ToolId::Ffprobe, Unavailable::ProbeFailed(err.to_string()))
        });
        let llama_server_status = llama_server::status(
            llama_server.unwrap_or_else(|err| Err(Unavailable::ProbeFailed(err.to_string()))),
            llama_endpoint,
        );
        let mut statuses = Vec::with_capacity(ToolId::ALL.len());
        for id in ToolId::ALL {
            statuses.push(match id {
                ToolId::Blender => blender_status.clone(),
                ToolId::ComfyUi => comfyui.clone(),
                ToolId::MaterialMaker => materialmaker_status.clone(),
                ToolId::SplatRenderer => vkgs_status.clone(),
                ToolId::ShaderValidator => shader_status.clone(),
                ToolId::Unirig => unirig_status.clone(),
                ToolId::OpenScad => openscad_status.clone(),
                ToolId::SbsRender => sbsrender_status.clone(),
                ToolId::LlamaServer => llama_server_status.clone(),
                ToolId::Tesseract => tesseract_status.clone(),
                ToolId::Ffmpeg => ffmpeg_status.clone(),
                ToolId::Ffprobe => ffprobe_status.clone(),
                // OIIO is a job tool with its own probe (`texture_tools_status`),
                // not a registry-discovered capability; it is never in `ALL`.
                ToolId::Oiio => unreachable!("OIIO is not registry-discovered"),
                // ImageMagick is a job tool with its own probe
                // (`imagemagick::status`), not a registry-discovered capability.
                ToolId::ImageMagick => unreachable!("ImageMagick is not registry-discovered"),
            });
        }
        self.statuses = statuses;
        self.blender_addons = blender_addons;
    }

    /// Add-ons the last Blender probe found (empty when it did not run).
    pub fn blender_addons(&self) -> &[AddonInfo] {
        &self.blender_addons.addons
    }

    /// Operators the last Blender probe checked (empty when it did not run).
    pub fn blender_operators(&self) -> &[OperatorInfo] {
        &self.blender_addons.operators
    }

    /// Cached status of every tool.
    pub fn statuses(&self) -> &[Status] {
        &self.statuses
    }

    /// Cached status of one tool (`None` before the first probe).
    pub fn status(&self, id: ToolId) -> Option<&Status> {
        self.statuses.iter().find(|status| status.id == id)
    }

    /// Whether one tool can serve work.
    pub fn is_available(&self, id: ToolId) -> bool {
        self.status(id).is_some_and(Status::is_available)
    }

    /// The Blender executable the probe used: the configured path, or
    /// `blender` resolved on `PATH`. The job route runs THIS binary, so
    /// the version the capabilities document reports and the binary that
    /// runs the job are the same one.
    #[must_use]
    pub fn blender_binary(&self) -> PathBuf {
        self.config
            .blender_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("blender"))
    }

    /// The `OpenSCAD` executable the probe used: the configured path, or
    /// `openscad` resolved on `PATH`. Jobs must run the same binary that was
    /// probed and advertised.
    #[must_use]
    pub fn openscad_binary(&self) -> PathBuf {
        self.config
            .openscad_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("openscad"))
    }

    /// The `Tesseract` executable the probe used: the configured path, or
    /// `tesseract` resolved on `PATH`. OCR jobs run the same binary that
    /// was probed and advertised.
    #[must_use]
    pub fn tesseract_binary(&self) -> PathBuf {
        self.config.tesseract_binary()
    }

    /// The traineddata directory whose files the OCR cache identity hashes
    /// (see [`tesseract::resolve_tessdata_dir`]); `None` when no candidate
    /// holds a `*.traineddata`, in which case OCR results are never cached.
    #[must_use]
    pub fn tesseract_tessdata_dir(&self) -> Option<PathBuf> {
        tesseract::resolve_tessdata_dir(self.config.tessdata_dir.as_deref())
    }
}

/// Probe the Blender CLI: version first, then the Cycles device list, then
/// the installed add-ons and the baseline operators.
fn probe_blender(config: &Config) -> (Status, BlenderAddons) {
    let bin = config
        .blender_path
        .as_deref()
        .unwrap_or_else(|| Path::new("blender"));
    let version_out = match run_tool(bin, &["--version"], config.timeout) {
        Ok(out) => out,
        Err(unavailable) => {
            return (
                unavailable_status(ToolId::Blender, unavailable),
                BlenderAddons::default(),
            );
        }
    };
    let Some(version) = parse_blender_version(&version_out) else {
        return (
            unavailable_status(
                ToolId::Blender,
                Unavailable::ProbeFailed("unexpected --version output".to_string()),
            ),
            BlenderAddons::default(),
        );
    };

    let mut capabilities = vec![Capability::Render];
    let mut devices = Vec::new();
    let cycles_out = run_tool(
        bin,
        &[
            "-b",
            "--factory-startup",
            "-noaudio",
            "--python-expr",
            CYCLES_PROBE_EXPR,
        ],
        config.timeout,
    );
    if let Ok(out) = cycles_out
        && let Some(found) = parse_cycles_devices(&out)
    {
        capabilities.push(Capability::Cycles);
        devices = found;
    }

    // The add-on probe is best effort: a probe that cannot run must not take
    // the renderer down with it. Nothing is claimed it did not prove.
    let mut addons = BlenderAddons::default();
    if let Ok(found) = blender_addons::probe(bin, config.timeout) {
        for addon in &found.addons {
            // A detect-only add-on (unreadable license) is recorded, never
            // offered: honkbox must not run code whose license it cannot read.
            if addon.enabled && addon.tier.is_callable() {
                capabilities.push(Capability::addon(&addon.id));
            }
        }
        for operator in &found.operators {
            if operator.headless {
                capabilities.push(Capability::operator(&operator.id));
            }
        }
        addons = found;
    }

    (
        Status {
            id: ToolId::Blender,
            version: Some(version),
            capabilities,
            devices,
            unavailable: None,
        },
        addons,
    )
}

/// Ask the CLI whether its headless export entry point exists. A real export
/// needs a `.ptex` graph, so the probe only checks the flag usage; an
/// unknown-option answer proves the opposite and claims nothing.
fn materialmaker_exports(
    bin: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<bool, Unavailable> {
    let output = run_tool_output(bin, args, timeout)?;
    let help = format!("{}\n{}", output.stdout, output.stderr).to_lowercase();
    let rejected = [
        "unknown option",
        "unrecognized option",
        "invalid option",
        "no such option",
    ]
    .iter()
    .any(|marker| help.contains(marker));
    Ok(!rejected && help.contains("--export"))
}

/// Probe Material Maker: version first, then its `--export` entry point.
fn probe_materialmaker(config: &Config) -> Status {
    let bin = config
        .materialmaker_path
        .as_deref()
        .unwrap_or_else(|| Path::new("materialmaker"));
    let version = match probe_version(bin, config.timeout) {
        Ok(version) => version,
        Err(unavailable) => return unavailable_status(ToolId::MaterialMaker, unavailable),
    };
    // Upstream spells the flag `--export-material`; the ticket asks for
    // `--export`. Either answer can prove the export surface, neither invents
    // an export result.
    let exported = match materialmaker_exports(bin, &["--export", "--help"], config.timeout) {
        Ok(true) => true,
        Ok(false) => {
            match materialmaker_exports(bin, &["--export-material", "--help"], config.timeout) {
                Ok(exported) => exported,
                Err(unavailable) => return unavailable_status(ToolId::MaterialMaker, unavailable),
            }
        }
        Err(unavailable) => return unavailable_status(ToolId::MaterialMaker, unavailable),
    };
    if !exported {
        return unavailable_status(
            ToolId::MaterialMaker,
            Unavailable::ProbeFailed("--export: CLI does not offer headless export".to_owned()),
        );
    }
    status_from_probe(
        ToolId::MaterialMaker,
        Ok((version, vec![Capability::MaterialMakerExport])),
    )
}

/// Ask the CLI whether its headless bake entry point exists. A real bake
/// needs a licensed `.sbsar`, so the probe only checks the help usage; an
/// unknown-option answer proves the opposite and claims nothing.
fn sbsrender_renders(bin: &Path, timeout: Duration) -> Result<bool, Unavailable> {
    let output = run_tool_output(bin, &["--help"], timeout)?;
    let help = format!("{}\n{}", output.stdout, output.stderr).to_lowercase();
    let rejected = [
        "unknown option",
        "unrecognized option",
        "invalid option",
        "no such option",
    ]
    .iter()
    .any(|marker| help.contains(marker));
    // The binary name itself contains "render": only a standalone token
    // (the `render` subcommand in the usage) proves the entry point.
    let renders = help
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == "render");
    Ok(!rejected && renders)
}

/// Probe `sbsrender`: version first, then its `render` entry point. The
/// binary is operator-licensed: a missing binary reports `NotInstalled`
/// (the route turns that into the named 501), and a binary without a
/// `render` entry stays unavailable with no `Material` capability claimed.
fn probe_sbsrender(config: &Config) -> Status {
    let bin = config
        .sbsrender_path
        .as_deref()
        .unwrap_or_else(|| Path::new("sbsrender"));
    let version = match probe_version(bin, config.timeout) {
        Ok(version) => version,
        Err(unavailable) => return unavailable_status(ToolId::SbsRender, unavailable),
    };
    let renders = match sbsrender_renders(bin, config.timeout) {
        Ok(renders) => renders,
        Err(unavailable) => return unavailable_status(ToolId::SbsRender, unavailable),
    };
    if !renders {
        return unavailable_status(
            ToolId::SbsRender,
            Unavailable::ProbeFailed("--help: CLI does not offer headless render".to_owned()),
        );
    }
    status_from_probe(ToolId::SbsRender, Ok((version, vec![Capability::Material])))
}
/// Probe a `ComfyUI` server through `/system_stats` (version + devices) and
/// `/object_info` (the node catalog that proves workflows can run).
async fn probe_comfyui(config: &Config, client: &reqwest::Client) -> Status {
    let base = config
        .comfyui_url
        .as_deref()
        .unwrap_or(DEFAULT_COMFYUI_URL)
        .trim_end_matches('/');
    let url = format!("{base}/system_stats");

    let Ok(response) = client.get(&url).send().await else {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{url}: unreachable")),
        );
    };
    if !response.status().is_success() {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{url}: HTTP {}", response.status())),
        );
    }
    let Ok(body) = response.json::<serde_json::Value>().await else {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{url}: invalid JSON body")),
        );
    };
    let Some(version) = body
        .pointer("/system/comfyui_version")
        .and_then(serde_json::Value::as_str)
    else {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{url}: no comfyui_version in the payload")),
        );
    };

    let devices = body
        .get("devices")
        .and_then(serde_json::Value::as_array)
        .map_or_default(|devices| {
            devices
                .iter()
                .filter_map(|device| {
                    device
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string)
                })
                .collect()
        });

    // A version alone does not prove workflows: `/object_info` must expose
    // the node catalog before `Capability::Workflow` can be claimed.
    let object_url = format!("{base}/object_info");
    let Ok(object_response) = client.get(&object_url).send().await else {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{object_url}: unreachable")),
        );
    };
    if !object_response.status().is_success() {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{object_url}: HTTP {}", object_response.status())),
        );
    }
    let Ok(nodes) = object_response.json::<serde_json::Value>().await else {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{object_url}: invalid JSON body")),
        );
    };
    if nodes.as_object().is_none_or(serde_json::Map::is_empty) {
        return unavailable_status(
            ToolId::ComfyUi,
            Unavailable::ProbeFailed(format!("{object_url}: no workflow nodes")),
        );
    }

    Status {
        id: ToolId::ComfyUi,
        version: Some(version.to_string()),
        capabilities: vec![Capability::Workflow],
        devices,
        unavailable: None,
    }
}

/// A status for a tool that could not be probed.
fn unavailable_status(id: ToolId, unavailable: Unavailable) -> Status {
    Status {
        id,
        version: None,
        capabilities: Vec::new(),
        devices: Vec::new(),
        unavailable: Some(unavailable),
    }
}

/// Turn a probe into a cacheable status, preserving the exact reason when
/// the tool cannot serve work.
pub(crate) fn status_from_probe(
    id: ToolId,
    probed: Result<(String, Vec<Capability>), Unavailable>,
) -> Status {
    match probed {
        Ok((version, capabilities)) => Status {
            id,
            version: Some(version),
            capabilities,
            devices: Vec::new(),
            unavailable: None,
        },
        Err(unavailable) => Status {
            id,
            version: None,
            capabilities: Vec::new(),
            devices: Vec::new(),
            unavailable: Some(unavailable),
        },
    }
}

/// Version token from a `--version` (or `--help`) run. Some prebuilt binaries
/// print a banner around the version; the first token carrying a digit is the
/// honest, stable part of that output.
pub(crate) fn probe_version(binary: &Path, timeout: Duration) -> Result<String, Unavailable> {
    let stdout = match run_tool(binary, &["--version"], timeout) {
        Ok(stdout) => stdout,
        Err(Unavailable::ProbeFailed(version_error)) => {
            // Prebuilt tools that do not implement `--version` still prove
            // themselves through `--help`; a truly broken binary fails both.
            match run_tool(binary, &["--help"], timeout) {
                Ok(stdout) => stdout,
                Err(Unavailable::ProbeFailed(help_error)) => {
                    return Err(Unavailable::ProbeFailed(format!(
                        "{version_error}; {help_error}"
                    )));
                }
                Err(err) => return Err(err),
            }
        }
        Err(err) => return Err(err),
    };
    first_version_token(&stdout).ok_or_else(|| {
        Unavailable::ProbeFailed(format!(
            "{}: no version token in probe output",
            binary.display()
        ))
    })
}

/// Version token from a tool's banner output: the first whitespace-separated
/// token carrying a digit.
fn first_version_token(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .flat_map(|line| line.split_whitespace())
        .find(|token| token.chars().any(|c| c.is_ascii_digit()))
        .map(str::to_string)
}

/// The configured `FFmpeg` binary (never a value from a request).
#[must_use]
pub fn ffmpeg_binary() -> PathBuf {
    std::env::var_os(FFMPEG_ENV).map_or_else(|| PathBuf::from(DEFAULT_FFMPEG), PathBuf::from)
}

/// The configured `FFprobe` binary (never a value from a request).
#[must_use]
pub fn ffprobe_binary() -> PathBuf {
    std::env::var_os(FFPROBE_ENV).map_or_else(|| PathBuf::from(DEFAULT_FFPROBE), PathBuf::from)
}

/// Probe an `FFmpeg`/`FFprobe` binary through its `-version` flag. The
/// reported version token proves the CLI answers; no media work is done.
fn probe_media_tool(
    id: ToolId,
    capability: Capability,
    binary: &Path,
    timeout: Duration,
) -> Status {
    let probed = run_tool(binary, &["-version"], timeout).and_then(|stdout| {
        first_version_token(&stdout)
            .map(|version| (version, vec![capability]))
            .ok_or_else(|| {
                Unavailable::ProbeFailed(format!(
                    "{}: no version token in probe output",
                    binary.display()
                ))
            })
    });
    status_from_probe(id, probed)
}

/// What one bounded process run produced, including a nonzero exit.
#[derive(Debug)]
pub(crate) struct ToolOutput {
    pub stdout: String,
    pub stderr: String,
    pub success: bool,
    /// `ExitStatus` display, used when a failure carries no diagnostics.
    pub status: String,
}

/// Run a tool with a timeout and return its stdout on success.
pub(crate) fn run_tool(
    bin: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<String, Unavailable> {
    let output = run_tool_output(bin, args, timeout)?;
    if !output.success {
        let detail = output.stderr.lines().next().unwrap_or_default().trim();
        let reason = if detail.is_empty() {
            output.status
        } else {
            format!("{}: {detail}", output.status)
        };
        return Err(Unavailable::ProbeFailed(reason));
    }
    Ok(output.stdout)
}

/// Run a tool with a timeout and keep both streams even on a nonzero exit.
/// Compilers routinely exit nonzero to report a normal validation failure;
/// [`run_tool`] stays the probe path, while this is the diagnostic path.
fn run_tool_output(
    bin: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<ToolOutput, Unavailable> {
    // Linux can return ETXTBSY when two probes of the same script race its
    // interpreter releasing the file. Retry that transient case only.
    let mut attempts = 0;
    let mut child = loop {
        match Command::new(bin)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => break child,
            Err(err) if err.raw_os_error() == Some(26) && attempts < 3 => {
                attempts += 1;
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                return Err(match err.kind() {
                    std::io::ErrorKind::NotFound => Unavailable::NotInstalled,
                    _ => {
                        Unavailable::ProbeFailed(format!("spawn failed: {err} ({})", bin.display()))
                    }
                });
            }
        }
    };

    // Drain both pipes on their own threads: a full pipe would block the
    // child, and the timeout below would then kill a healthy tool.
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_handle = std::thread::spawn(move || stdout.map_or_else(String::new, drain_stream));
    let err_handle = std::thread::spawn(move || stderr.map_or_else(String::new, drain_stream));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    join_drains([out_handle, err_handle]);
                    return Err(Unavailable::ProbeFailed(format!(
                        "timed out after {timeout:?}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                join_drains([out_handle, err_handle]);
                return Err(Unavailable::ProbeFailed(format!("wait failed: {err}")));
            }
        }
    };

    let [stdout, stderr] = join_drains([out_handle, err_handle]);
    Ok(ToolOutput {
        stdout,
        stderr,
        success: status.success(),
        status: status.to_string(),
    })
}

/// Join the two drain threads with a bounded wait (RF-F4, shared with the
/// process supervisor). A grandchild that inherits the pipe write ends and
/// outlives the killed direct child must not hang the probe past the grace
/// bound; on timeout the thread is detached and that stream's output is
/// discarded. Returns `[stdout, stderr]` in spawn order.
fn join_drains(handles: [std::thread::JoinHandle<String>; 2]) -> [String; 2] {
    let [stdout_handle, stderr_handle] = handles;
    let deadline = Instant::now() + DRAIN_JOIN_GRACE;
    let stdout = crate::external_process::join_bounded(Some(stdout_handle), deadline);
    let stderr = crate::external_process::join_bounded(Some(stderr_handle), deadline);
    [stdout, stderr]
}

/// Read a pipe to the end through the shared capped drain (tool output is
/// bytes; invalid UTF-8 is replaced; output past [`crate::recipe::DRAIN_CAP_BYTES`]
/// is silently discarded — see [`crate::recipe::drain`]).
fn drain_stream(stream: impl Read) -> String {
    crate::recipe::drain(stream)
}

/// Parse the `Blender <version>` token out of `blender --version` output.
fn parse_blender_version(stdout: &str) -> Option<String> {
    stdout.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("Blender ")?;
        let token = rest.split_whitespace().next()?;
        (!token.is_empty()).then(|| token.to_string())
    })
}

/// One device reported by the Blender Cycles probe.
#[derive(Debug, serde::Deserialize)]
struct CyclesDevice {
    /// Device name as the driver reports it.
    name: String,
    /// Device backend (`CUDA`, `OPTIX`, `HIP`, `ONEAPI`, `CPU`, ...).
    #[serde(rename = "type")]
    kind: String,
}

/// Parse the Cycles device list out of the Blender probe output.
fn parse_cycles_devices(stdout: &str) -> Option<Vec<String>> {
    let line = stdout
        .lines()
        .find(|line| line.trim_start().starts_with(CYCLES_MARKER))?;
    let (_, payload) = line.trim_start().split_once(CYCLES_MARKER)?;
    let devices: Vec<CyclesDevice> = serde_json::from_str(payload.trim()).ok()?;
    Some(
        devices
            .into_iter()
            .map(|device| format!("{}: {}", device.kind, device.name))
            .collect(),
    )
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
