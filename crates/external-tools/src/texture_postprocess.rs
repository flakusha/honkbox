//! Texture post-process through the OIIO command line tools
//! (`TASK-texture-postprocess-oiio`).
//!
//! Runs *after* the bake/generate stages: every map is packaged into a tiled,
//! MIP-mapped `.tx` with `maketx`, tagged with its colorspace, and recorded in
//! a sidecar with exact argv, tool versions, sha256 and dimensions. When AO,
//! roughness and metalness are all present an additional Godot-convention ORM
//! pack is emitted (R = AO, G = roughness, B = metallic).
//!
//! `maketx` docs: <https://openimageio.readthedocs.io/en/stable/maketx.html>

use std::fmt;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Capability, Status, ToolId, Unavailable, run_tool};

/// Manifest schema version.
const MANIFEST_VERSION: u32 = 1;

/// Tile edge length used when a job does not specify one (in pixels).
pub const DEFAULT_TILE_SIZE: u32 = 256;

/// The canonical complete PBR set. A job may ship any subset: `maps` is the
/// explicit declaration of what it carries, and omissions are reported in the
/// sidecar rather than silently treated as a complete set.
const REQUIRED_MAP_ROLES: [MapRole; 5] = [
    MapRole::Albedo,
    MapRole::Normal,
    MapRole::Rough,
    MapRole::Metal,
    MapRole::Ao,
];

/// Colorspace a map is tagged with in the sidecar and in the texture metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorSpace {
    /// Colour data: the albedo/base-colour map.
    Srgb,
    /// Data maps: normal, roughness, metalness, AO, height and ORM.
    Linear,
}

impl ColorSpace {
    /// The token written into the `oiio:ColorSpace` metadata tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::Linear => "linear",
        }
    }
}

impl fmt::Display for ColorSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The role a map plays in a PBR set (the vocabulary Godot import copies).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MapRole {
    /// Albedo / base colour (`sRGB`).
    Albedo,
    /// Tangent-space normal (linear).
    Normal,
    /// Roughness (linear).
    Rough,
    /// Metalness (linear).
    Metal,
    /// Ambient occlusion (linear).
    Ao,
    /// Height / displacement (linear).
    Height,
    /// Packed AO/roughness/metalness (linear).
    Orm,
}

impl MapRole {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::Normal => "normal",
            Self::Rough => "rough",
            Self::Metal => "metal",
            Self::Ao => "ao",
            Self::Height => "height",
            Self::Orm => "orm",
        }
    }

    /// The only colorspace valid for this role. Data maps are always linear;
    /// tagging one `sRGB` is a hard error (a normal map would be double-gamma'd).
    pub const fn colorspace(self) -> ColorSpace {
        match self {
            Self::Albedo => ColorSpace::Srgb,
            Self::Normal | Self::Rough | Self::Metal | Self::Ao | Self::Height | Self::Orm => {
                ColorSpace::Linear
            }
        }
    }
}

impl fmt::Display for MapRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One input map of a PBR set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputMap {
    /// What the map represents.
    pub role: MapRole,
    /// The map on disk.
    pub path: PathBuf,
    /// Explicit colorspace claim, validated against [`MapRole::colorspace`].
    /// `None` derives it from the role.
    pub colorspace: Option<ColorSpace>,
}

/// One post-process job over a PBR map set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostprocessJob {
    /// Artifact name prefix (`<name>_<role>.tx`).
    pub name: String,
    /// The maps to process.
    pub maps: Vec<InputMap>,
    /// Where the `.tx` files and the sidecar land (created when missing).
    pub output_dir: PathBuf,
    /// Tile edge length in pixels (non-zero, multiple of 16 — the `.tx`
    /// writer rejects any other tile size).
    pub tile_size: u32,
}

/// One post-processed map recorded in the sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputMap {
    /// The role of the map.
    pub role: MapRole,
    /// The tiled, MIP-mapped output.
    pub path: PathBuf,
    /// sha256 of the output file, lowercase hex.
    pub sha256: String,
    /// Width of the highest-resolution level.
    pub width: u32,
    /// Height of the highest-resolution level.
    pub height: u32,
    /// Colorspace the output is tagged with.
    pub colorspace: ColorSpace,
    /// Number of MIP levels, down to 1px.
    pub mip_levels: u32,
    /// Output size in bytes.
    pub bytes: usize,
}

/// The Godot-convention ORM pack: R = AO, G = roughness, B = metalness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrmPack {
    /// The tiled, MIP-mapped packed texture.
    pub path: PathBuf,
    /// The unpacked RGB pack, kept so a consumer can assert channel order.
    pub packed_png: PathBuf,
    /// sha256 of the packed texture, lowercase hex.
    pub sha256: String,
    /// Width of the highest-resolution level.
    pub width: u32,
    /// Height of the highest-resolution level.
    pub height: u32,
    /// Number of MIP levels, down to 1px.
    pub mip_levels: u32,
    /// Output size in bytes.
    pub bytes: usize,
    /// Source roles in R, G, B order — always AO, roughness, metalness.
    pub sources: [MapRole; 3],
}

/// Sidecar written to `<output_dir>/manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostprocessManifest {
    /// Manifest schema version.
    pub manifest: u32,
    /// `oiiotool` version, as reported by its probe.
    pub oiiotool_version: String,
    /// `maketx` version, as reported by its probe.
    pub maketx_version: String,
    /// The job, echoed back.
    pub job: PostprocessJob,
    /// Exact argv of every subprocess, in execution order (binary included).
    pub commands: Vec<Vec<String>>,
    /// One record per output map.
    pub maps: Vec<OutputMap>,
    /// The ORM pack, when all three source maps were present.
    pub orm_pack: Option<OrmPack>,
    /// Non-fatal notes (for example, why no ORM pack was emitted).
    pub warnings: Vec<String>,
    /// Required PBR roles the job did not provide. Partial sets are allowed;
    /// this is the explicit "what is missing" answer for a client.
    pub missing_required_maps: Vec<MapRole>,
    /// Roles whose bit depth the probe could not assert. Never claim a depth
    /// check succeeded for these.
    pub bit_depth_unvalidated: Vec<MapRole>,
    /// One immutable pin per sidecar binary (`oiiotool`, then `maketx`):
    /// exact version, binary SHA-256, determinism class `contract`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecars: Vec<crate::sidecar_pin::SidecarPin>,
}

/// Why a post-process job did not finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostprocessError {
    /// A required binary is absent or failed its probe. The carried
    /// [`Status`] is 501-ready: its `unavailable` names the exact reason.
    Unavailable(Status),
    /// The job is invalid (bad colorspace claim, missing input, empty set).
    InvalidJob(String),
    /// Dimensions or bit depth disagree across the map set, or a role is
    /// listed twice. A named 400 at the route.
    InvalidMapSet(String),
    /// A subprocess failed after a passing probe.
    ToolFailed(String),
    /// A filesystem error.
    Io(String),
}

impl fmt::Display for PostprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(status) => match status.unavailable.as_ref() {
                Some(reason) => write!(f, "texture post-process tool unavailable: {reason}"),
                None => f.write_str("texture post-process tool unavailable"),
            },
            Self::InvalidJob(reason) => write!(f, "invalid post-process job: {reason}"),
            Self::InvalidMapSet(reason) => write!(f, "invalid PBR map set: {reason}"),
            Self::ToolFailed(reason) => write!(f, "texture tool failed: {reason}"),
            Self::Io(reason) => write!(f, "post-process I/O failed: {reason}"),
        }
    }
}

impl std::error::Error for PostprocessError {}

impl PostprocessError {
    /// The tool status to answer a `501` with, when the tool itself failed.
    #[must_use]
    pub fn tool_status(&self) -> Option<&Status> {
        match self {
            Self::Unavailable(status) => Some(status),
            _ => None,
        }
    }
}

/// A probed OIIO toolchain (both binaries ship together).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OiioTool {
    /// `oiiotool --version` output token.
    pub oiiotool_version: String,
    /// `maketx --version` output token.
    pub maketx_version: String,
}

/// Probe both binaries without linking either one.
///
/// An absent binary is [`Unavailable::NotInstalled`]; a present binary whose
/// version probe fails is [`Unavailable::ProbeFailed`]. Both are returned, not
/// swallowed, so a caller can answer a named `501` instead of silently
/// skipping the post-process stage.
pub fn probe(oiiotool: &Path, maketx: &Path, timeout: Duration) -> Result<OiioTool, Unavailable> {
    Ok(OiioTool {
        oiiotool_version: tool_version(oiiotool, timeout)?,
        maketx_version: tool_version(maketx, timeout)?,
    })
}

/// A 501-ready status for the OIIO toolchain, shaped like the registry's
/// statuses so the server surface can reuse its existing capability gate.
#[must_use]
pub fn status(oiiotool: &Path, maketx: &Path, timeout: Duration) -> Status {
    match probe(oiiotool, maketx, timeout) {
        Ok(tool) => Status {
            id: ToolId::Oiio,
            version: Some(tool.oiiotool_version),
            capabilities: vec![Capability::TexturePostprocess],
            devices: Vec::new(),
            unavailable: None,
        },
        Err(unavailable) => unavailable_status(unavailable),
    }
}

/// The landed map-set verdict for maps a workflow generated: which required
/// roles the set leaves out, and which roles' bit depth no probe asserted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapSetReport {
    /// Required PBR roles absent from the set (a partial set is allowed).
    pub missing_required_maps: Vec<MapRole>,
    /// Roles whose bit depth was not probed. Never claim a depth check
    /// succeeded for these.
    pub bit_depth_unvalidated: Vec<MapRole>,
}

/// Validate a generated map set against the same rules [`run`] enforces,
/// without the OIIO toolchain: [`validate_map_set`], then dimensions and
/// probed bit depths must agree. `probed` gives `(width, height, bit depth)`
/// per map in order; an unreported depth is never claimed as checked.
pub fn check_generated_map_set(
    maps: &[InputMap],
    probed: &[(u32, u32, Option<String>)],
) -> Result<MapSetReport, PostprocessError> {
    if maps.len() != probed.len() {
        return Err(PostprocessError::InvalidJob(
            "probe count differs from map count".to_string(),
        ));
    }
    let missing_required_maps = validate_map_set(maps)?;
    let series: Vec<(MapRole, u32, u32, Option<String>)> = maps
        .iter()
        .zip(probed)
        .map(|(map, (width, height, depth))| (map.role, *width, *height, depth.clone()))
        .collect();
    let bit_depth_unvalidated = check_map_set(&series)?;
    Ok(MapSetReport {
        missing_required_maps,
        bit_depth_unvalidated,
    })
}

/// Run a post-process job.
///
/// The job is validated before any process starts, then the toolchain is
/// probed: if either binary is missing or broken this returns
/// [`PostprocessError::Unavailable`] with the named reason, never a partial
/// success. On success the sidecar is written to `<output_dir>/manifest.json`.
pub fn run(
    job: &PostprocessJob,
    oiiotool: &Path,
    maketx: &Path,
    timeout: Duration,
) -> Result<PostprocessManifest, PostprocessError> {
    validate(job)?;
    let tool = probe(oiiotool, maketx, timeout).map_err(probe_error)?;
    std::fs::create_dir_all(&job.output_dir).map_err(|e| io_error(&e))?;

    let mut commands = Vec::new();
    let mut warnings = Vec::new();

    let missing = missing_required_roles(&job.maps);

    // Probe every input before writing anything: a mismatched set must not
    // leave half a map series in the bundle.
    let mut probed = Vec::with_capacity(job.maps.len());
    for map in &job.maps {
        let (width, height, bit_depth) = dimensions(oiiotool, &map.path, timeout, &mut commands)?;
        probed.push((map.role, width, height, bit_depth));
    }
    let bit_depth_unvalidated = check_map_set(&probed)?;

    let mut maps = Vec::with_capacity(job.maps.len());
    for (map, (_, width, height, _)) in job.maps.iter().zip(&probed) {
        let output = job
            .output_dir
            .join(format!("{}_{}.tx", job.name, map.role.as_str()));
        let cs = map.role.colorspace();
        invoke(
            maketx,
            &maketx_args(&map.path, &output, cs, job.tile_size),
            timeout,
            &mut commands,
        )?;
        let bytes = std::fs::read(&output).map_err(|e| io_error(&e))?;
        maps.push(OutputMap {
            role: map.role,
            path: output,
            sha256: sha256_hex(&bytes),
            width: *width,
            height: *height,
            colorspace: cs,
            mip_levels: mip_levels(*width, *height),
            bytes: bytes.len(),
        });
    }

    let orm_pack = pack_orm(job, oiiotool, maketx, timeout, &mut commands, &mut warnings)?;

    // Both binaries were probed above, so a pin can only fail on a floating
    // version string or on hashing IO — both are named rejects, never silent.
    let pin = |name: &str, binary: &Path, version: &str| {
        crate::sidecar_pin::pin_or(
            name,
            binary,
            version,
            |name| PostprocessError::ToolFailed(format!("binary vanished: {name}")),
            |reason| PostprocessError::InvalidJob(format!("floating pin: {reason}")),
            PostprocessError::Io,
        )
    };
    let sidecars = vec![
        pin("oiiotool", oiiotool, &tool.oiiotool_version)?,
        pin("maketx", maketx, &tool.maketx_version)?,
    ];

    let manifest = PostprocessManifest {
        manifest: MANIFEST_VERSION,
        oiiotool_version: tool.oiiotool_version,
        maketx_version: tool.maketx_version,
        job: job.clone(),
        commands,
        maps,
        orm_pack,
        warnings,
        missing_required_maps: missing,
        bit_depth_unvalidated,
        sidecars,
    };
    let raw = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| PostprocessError::Io(format!("cannot encode the sidecar: {e}")))?;
    std::fs::write(job.output_dir.join("manifest.json"), raw).map_err(|e| io_error(&e))?;
    Ok(manifest)
}

/// Verify one map series. Dimensions and probed bit depth must agree; a depth
/// the probe did not report is returned for the sidecar to name as unvalidated.
fn check_map_set(
    probed: &[(MapRole, u32, u32, Option<String>)],
) -> Result<Vec<MapRole>, PostprocessError> {
    let (first_role, first_width, first_height, _) = &probed[0];
    let mut bit_depth_unvalidated = Vec::new();
    // Compare against the first REPORTED depth, not the first map: an unknown
    // first depth must not hide a mismatch between later maps.
    let mut first_reported: Option<(&MapRole, &str)> = None;
    for (role, width, height, depth) in probed {
        if width != first_width || height != first_height {
            return Err(PostprocessError::InvalidMapSet(format!(
                "{role} map is {width}x{height} but {first_role} is {first_width}x{first_height}"
            )));
        }
        if let Some(depth) = depth.as_deref() {
            if let Some((reported_role, first)) = first_reported {
                if depth != first {
                    return Err(PostprocessError::InvalidMapSet(format!(
                        "{role} bit depth {depth} differs from {reported_role} ({first})"
                    )));
                }
            } else {
                first_reported = Some((role, depth));
            }
        } else {
            bit_depth_unvalidated.push(*role);
        }
    }
    Ok(bit_depth_unvalidated)
}

/// Roles of the canonical PBR set a partial map set leaves out.
fn missing_required_roles(maps: &[InputMap]) -> Vec<MapRole> {
    REQUIRED_MAP_ROLES
        .iter()
        .copied()
        .filter(|role| !maps.iter().any(|map| map.role == *role))
        .collect()
}

/// The map-set rules that need neither a file nor the OIIO toolchain: a
/// non-empty set, no role listed twice, and every explicit colorspace claim
/// equal to its role's colorspace. Returns the required roles left out.
pub fn validate_map_set(maps: &[InputMap]) -> Result<Vec<MapRole>, PostprocessError> {
    if maps.is_empty() {
        return Err(PostprocessError::InvalidJob(
            "no maps to post-process".to_string(),
        ));
    }
    for (index, map) in maps.iter().enumerate() {
        if maps[..index].iter().any(|earlier| earlier.role == map.role) {
            return Err(PostprocessError::InvalidMapSet(format!(
                "duplicate map role: {}",
                map.role
            )));
        }
        let expected = map.role.colorspace();
        if let Some(claimed) = map.colorspace
            && claimed != expected
        {
            // Name only the role: the input path is host state and must
            // never reach a client error body.
            return Err(PostprocessError::InvalidJob(format!(
                "{} map is tagged {claimed} but must be {expected}",
                map.role,
            )));
        }
    }
    Ok(missing_required_roles(maps))
}

/// Reject jobs that cannot produce an honest sidecar before spawning anything.
fn validate(job: &PostprocessJob) -> Result<(), PostprocessError> {
    let bad = |reason: String| PostprocessError::InvalidJob(reason);
    let name = job.name.as_str();
    if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\') {
        return Err(bad(format!(
            "job name {name:?} is not a safe filename component"
        )));
    }
    validate_map_set(&job.maps)?;
    let tile = job.tile_size;
    if tile == 0 {
        return Err(bad("tile size must be greater than zero".to_string()));
    }
    if !tile.is_multiple_of(16) {
        return Err(bad(format!(
            "tile size {tile} must be a multiple of 16 for .tx output"
        )));
    }
    for map in &job.maps {
        if !map.path.is_file() {
            return Err(bad(format!("{} input map not found", map.role)));
        }
    }
    Ok(())
}

/// Build the Godot ORM pack when all three source maps exist; otherwise record
/// a warning rather than failing the whole map set.
fn pack_orm(
    job: &PostprocessJob,
    oiiotool: &Path,
    maketx: &Path,
    timeout: Duration,
    commands: &mut Vec<Vec<String>>,
    warnings: &mut Vec<String>,
) -> Result<Option<OrmPack>, PostprocessError> {
    let source = |role| {
        job.maps
            .iter()
            .find(|map| map.role == role)
            .map(|map| map.path.as_path())
    };
    let (Some(ao), Some(rough), Some(metal)) = (
        source(MapRole::Ao),
        source(MapRole::Rough),
        source(MapRole::Metal),
    ) else {
        warnings.push(
            "ORM pack omitted: AO, roughness and metalness maps are all required".to_string(),
        );
        return Ok(None);
    };

    let png = job.output_dir.join(format!("{}_orm.png", job.name));
    let tx = job.output_dir.join(format!("{}_orm.tx", job.name));
    let (width, height, _) = dimensions(oiiotool, ao, timeout, commands)?;
    invoke(
        oiiotool,
        &orm_args(ao, rough, metal, &png),
        timeout,
        commands,
    )?;
    invoke(
        maketx,
        &maketx_args(&png, &tx, ColorSpace::Linear, job.tile_size),
        timeout,
        commands,
    )?;
    let bytes = std::fs::read(&tx).map_err(|e| io_error(&e))?;
    Ok(Some(OrmPack {
        path: tx,
        packed_png: png,
        sha256: sha256_hex(&bytes),
        width,
        height,
        mip_levels: mip_levels(width, height),
        bytes: bytes.len(),
        sources: [MapRole::Ao, MapRole::Rough, MapRole::Metal],
    }))
}

/// Run one tool, recording the exact argv before it starts.
fn invoke(
    bin: &Path,
    args: &[String],
    timeout: Duration,
    commands: &mut Vec<Vec<String>>,
) -> Result<String, PostprocessError> {
    let mut command = Vec::with_capacity(args.len() + 1);
    command.push(bin.to_string_lossy().into_owned());
    command.extend_from_slice(args);
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run_tool(bin, &refs, timeout).map_err(|e| tool_error(&e))?;
    commands.push(command);
    Ok(out)
}

/// Read the resolution of an image through `oiiotool --info` (format-agnostic).
fn dimensions(
    oiiotool: &Path,
    image: &Path,
    timeout: Duration,
    commands: &mut Vec<Vec<String>>,
) -> Result<(u32, u32, Option<String>), PostprocessError> {
    let args = vec!["--info".to_string(), image.to_string_lossy().into_owned()];
    let out = invoke(oiiotool, &args, timeout, commands)?;
    let bit_depth = parse_bit_depth(&out).map(str::to_string);
    parse_dimensions(&out)
        .map(|(width, height)| (width, height, bit_depth))
        // Neither the image path nor raw tool output belongs in an error
        // body: both can carry the operator's host layout.
        .ok_or_else(|| PostprocessError::ToolFailed("cannot read map dimensions".to_owned()))
}

/// Bit-depth token in an `oiiotool --info` line, when the probe reports one.
/// A format we cannot recognise is not a successful check: the caller records
/// the map as unvalidated instead.
fn parse_bit_depth(info: &str) -> Option<&str> {
    info.split_whitespace()
        .map(|token| token.trim_matches(|c: char| !c.is_ascii_alphanumeric()))
        .find(|token| {
            matches!(
                *token,
                "uint8"
                    | "uint16"
                    | "uint32"
                    | "uint64"
                    | "int8"
                    | "int16"
                    | "int32"
                    | "half"
                    | "float"
                    | "double"
            )
        })
}

/// Parse the `<width> x <height>` token out of an `oiiotool --info` line.
fn parse_dimensions(info: &str) -> Option<(u32, u32)> {
    let tokens: Vec<&str> = info.split_whitespace().collect();
    for pair in tokens.windows(3) {
        if pair[1] == "x" {
            // A stray `x` token is not a dimension pair; keep scanning.
            let Some(width) = pair[0]
                .trim_matches(|c: char| !c.is_ascii_digit())
                .parse()
                .ok()
            else {
                continue;
            };
            let Some(height) = pair[2]
                .trim_matches(|c: char| !c.is_ascii_digit())
                .parse()
                .ok()
            else {
                continue;
            };
            return Some((width, height));
        }
    }
    None
}

/// MIP levels from the full-resolution level down to 1px, for any aspect.
const fn mip_levels(width: u32, height: u32) -> u32 {
    let edge = if width > height { width } else { height };
    (if edge == 0 { 1 } else { edge }).ilog2() + 1
}

/// `maketx` argv: tiled, separable, periodic-wrap, high-quality MIP chain with
/// an explicit colorspace tag. MIP-mapping is `maketx`'s default (no
/// `--nomipmap`), so the chain reaches 1px without extra flags.
fn maketx_args(input: &Path, output: &Path, cs: ColorSpace, tile: u32) -> Vec<String> {
    let edge = tile.to_string();
    vec![
        input.to_string_lossy().into_owned(),
        "--tile".to_string(),
        edge.clone(),
        edge,
        "--separate".to_string(),
        "--wrap".to_string(),
        "periodic".to_string(),
        "--filter".to_string(),
        "lanczos3".to_string(),
        "--sattrib".to_string(),
        "oiio:ColorSpace".to_string(),
        cs.as_str().to_string(),
        "-o".to_string(),
        output.to_string_lossy().into_owned(),
    ]
}

/// `oiiotool` argv packing the R channel of AO/rough/metal into R/G/B.
///
/// Each source channel is renamed before `--chappend` so the pack never has
/// duplicate channel names (all three sources contribute their `R` channel).
fn orm_args(ao: &Path, rough: &Path, metal: &Path, output: &Path) -> Vec<String> {
    vec![
        ao.to_string_lossy().into_owned(),
        "--ch".to_string(),
        "R".to_string(),
        "--chnames".to_string(),
        "R".to_string(),
        rough.to_string_lossy().into_owned(),
        "--ch".to_string(),
        "R".to_string(),
        "--chnames".to_string(),
        "G".to_string(),
        "--chappend".to_string(),
        metal.to_string_lossy().into_owned(),
        "--ch".to_string(),
        "R".to_string(),
        "--chnames".to_string(),
        "B".to_string(),
        "--chappend".to_string(),
        "-o".to_string(),
        output.to_string_lossy().into_owned(),
    ]
}

/// Version token from a `--version` run; a tool that prints no version is a
/// failed probe, not a silent success.
fn tool_version(bin: &Path, timeout: Duration) -> Result<String, Unavailable> {
    let out = run_tool(bin, &["--version"], timeout)?;
    out.lines()
        .flat_map(|line| line.split_whitespace())
        .find(|token| token.chars().any(|c| c.is_ascii_digit()))
        .map(str::to_string)
        .ok_or_else(|| {
            Unavailable::ProbeFailed(format!("{}: unexpected --version output", bin.display()))
        })
}

fn unavailable_status(unavailable: Unavailable) -> Status {
    Status {
        id: ToolId::Oiio,
        version: None,
        capabilities: Vec::new(),
        devices: Vec::new(),
        unavailable: Some(unavailable),
    }
}

fn probe_error(unavailable: Unavailable) -> PostprocessError {
    PostprocessError::Unavailable(unavailable_status(unavailable))
}

fn tool_error(unavailable: &Unavailable) -> PostprocessError {
    if matches!(unavailable, Unavailable::NotInstalled) {
        probe_error(Unavailable::NotInstalled)
    } else {
        PostprocessError::ToolFailed(unavailable.to_string())
    }
}

fn io_error(err: &std::io::Error) -> PostprocessError {
    PostprocessError::Io(err.to_string())
}

/// sha256 of a byte slice, lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
#[path = "texture_postprocess/tests.rs"]
mod tests;
