//! Fixed multi-view scene render and typed critique replay
//! (TASK-render-critique-loop) over `scene-spec/v1`.
//!
//! A [`RenderLoop`] renders one validated scene spec into named
//! front/side/top views, hands the ordered renders to a [`Critic`], and —
//! when the critic answers with a `critique/v1` sidecar — validates it,
//! replays its closed edits onto a clone of the spec, re-validates the
//! result and renders the same view plan again. No LLM, network, agent
//! framework or GUI is involved: [`NoCritic`] renders once, and
//! [`RecordedCritic`] replays sidecars that were recorded earlier.
//!
//! The loop is a step machine so the built-in runner ([`run`]) and a caller
//! that owns the process lifecycle (the server's supervisor) drive the same
//! prepare → run → collect sequence. Every round retains its canonical
//! spec, render manifest, PNGs and sidecar under `i<NNN>/`; nothing is
//! promoted before [`verify`](crate::render_verify) has checked count,
//! dimensions, PNG bytes, size caps and hashes.

#![allow(clippy::module_name_repetitions)] // the public names are fixed by the schema contract

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::ProgressEvent;
use crate::critique::{
    CritiqueError, EnginePins, RenderRef, RenderSet, apply_edits, validate_sidecar,
};
use crate::recipe::{
    RecipeError, RecipeFiles, RecipeResult, drain, parse_progress, recipe_tail, sha256_hex,
    spawn_error, tail, write_recipe,
};
use crate::render_verify::{CRITIQUE_FILE, RenderArtifact, ReplayPart, SCENE_FILE, verify_round};
use crate::scene_spec::{self, ValidatedScene};

/// The Blender recipe, embedded so a job needs no script file on disk.
pub const RECIPE: &str = include_str!("scene_render.py");

/// The recipe version recorded in every manifest and sidecar pin.
pub const RECIPE_VERSION: &str = "1";

/// The manifest schema version.
pub const MANIFEST_VERSION: u32 = 1;

/// The only engine target a render accepts.
pub const ENGINE_TARGET: &str = "blender_cycles_cpu";

/// The views v1 requires, by view id.
pub const REQUIRED_VIEWS: [&str; 3] = ["front", "side", "top"];

/// Bounds of one render job (tighter than the scene-spec schema's).
pub const MAX_VIEWS: usize = 8;
/// Most objects a render scene holds.
pub const MAX_OBJECTS: usize = 8;
/// Most materials a render scene holds.
pub const MAX_MATERIALS: usize = 8;
/// Most lights a render scene holds.
pub const MAX_LIGHTS: usize = 8;
/// Most assets a render scene refers to.
pub const MAX_ASSETS: usize = 16;
/// Longest edge of one view, in pixels.
pub const MAX_VIEW_EDGE: u32 = 1024;
/// Total rendered PNG bytes a job may produce.
pub const MAX_RENDER_BYTES: usize = 8 * 1024 * 1024;
/// Render rounds per job (the first spec plus one critique iteration).
pub const MAX_ROUNDS: usize = 2;
/// Most critic prompts a job spends.
pub const MAX_CRITIC_PROMPTS: usize = 8;
/// Cycles samples per view, pinned.
pub const SAMPLES: u32 = 16;
/// The CPU-thread bounds a job may pin.
pub const MAX_THREADS: u32 = 32;

/// One render job: the initial scene, where its assets live, and its caps.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderJob {
    /// The caller-supplied `scene-spec/v1` value.
    pub scene: Value,
    /// Stored asset id → on-disk path (resolved from the artifact store).
    pub asset_paths: BTreeMap<String, PathBuf>,
    /// Where the rounds land (created when missing).
    pub output_dir: PathBuf,
    /// The CPU threads Blender may use (1..=[`MAX_THREADS`]).
    pub threads: u32,
}

/// Something that looks at one round's renders and may propose a sidecar.
pub trait Critic: Send {
    /// `Ok(None)` ends the loop; `Ok(Some(bytes))` is a `critique/v1`
    /// sidecar that is validated before anything is applied.
    fn critique(&self, round: usize, renders: &RenderSet)
    -> Result<Option<Vec<u8>>, CritiqueError>;
}

/// Renders the first spec and stops.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoCritic;

impl Critic for NoCritic {
    fn critique(
        &self,
        _round: usize,
        _renders: &RenderSet,
    ) -> Result<Option<Vec<u8>>, CritiqueError> {
        Ok(None)
    }
}

/// Replays sidecars recorded by an earlier run, one per round boundary.
#[derive(Debug, Clone, Default)]
pub struct RecordedCritic(pub Vec<Vec<u8>>);

impl Critic for RecordedCritic {
    fn critique(
        &self,
        round: usize,
        _renders: &RenderSet,
    ) -> Result<Option<Vec<u8>>, CritiqueError> {
        Ok(self.0.get(round).cloned())
    }
}

/// One rendered round: its spec, its ordered renders, its sidecar.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderRound {
    /// Round index; `0` is the caller's spec.
    pub index: usize,
    /// The validated spec that was rendered.
    pub scene: ValidatedScene,
    /// The ordered renders, empty until the round was collected.
    pub renders: Vec<RenderRef>,
    /// The validated sidecar the critic proposed for these renders.
    pub sidecar: Option<Vec<u8>>,
}

/// Why a render loop did not finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    /// The initial spec, a sidecar or an edited spec was rejected.
    Critique(CritiqueError),
    /// The recipe process failed.
    Recipe(RecipeError),
    /// A job bound was exceeded.
    Bounds(String),
    /// A declared asset has no stored path.
    MissingAsset(String),
    /// An asset file does not exist.
    InputMissing(String),
    /// A declared view target was not rendered.
    MissingOutput(String),
    /// The recipe rendered something the view plan does not declare.
    UnexpectedOutput(String),
    /// An output is not PNG bytes.
    NotPng(String),
    /// An output does not have its declared dimensions.
    Dimensions(String),
    /// The rendered output is over [`MAX_RENDER_BYTES`].
    OutputTooLarge(usize),
    /// The recipe's manifest and the file bytes disagree.
    HashMismatch(String),
    /// The recipe's render manifest is missing or malformed.
    RecipeManifest(String),
    /// The tool version changed between rounds.
    VersionDrift,
    /// A file could not be read or written.
    Io(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Critique(source) => write!(f, "{source}"),
            Self::Recipe(source) => write!(f, "{source}"),
            Self::Bounds(field) => write!(f, "render_bounds: {field}"),
            Self::MissingAsset(id) => write!(f, "asset_not_stored: {id}"),
            Self::InputMissing(path) => write!(f, "asset not found: {path}"),
            Self::MissingOutput(path) => write!(f, "missing_render: {path}"),
            Self::UnexpectedOutput(name) => write!(f, "unexpected_render: {name}"),
            Self::NotPng(path) => write!(f, "not_png: {path}"),
            Self::Dimensions(path) => write!(f, "dimension_mismatch: {path}"),
            Self::OutputTooLarge(bytes) => write!(f, "render_output_too_large: {bytes} bytes"),
            Self::HashMismatch(path) => write!(f, "hash_mismatch: {path}"),
            Self::RecipeManifest(reason) => write!(f, "render_manifest_invalid: {reason}"),
            Self::VersionDrift => f.write_str("tool_version_drift between rounds"),
            Self::Io(reason) => write!(f, "io error: {reason}"),
        }
    }
}

impl std::error::Error for RenderError {}

/// The files one round's process needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundFiles {
    /// The recipe script, job and result paths.
    pub files: RecipeFiles,
    /// The directory this round writes into.
    pub round_dir: PathBuf,
}

impl RoundFiles {
    /// The exact argv handed to Blender.
    #[must_use]
    pub fn argv(&self, _blender_bin: &Path) -> Vec<String> {
        let mut argv: Vec<String> = ["--background", "--factory-startup", "-noaudio", "--python"]
            .iter()
            .map(|flag| (*flag).to_owned())
            .collect();
        argv.extend(
            self.files
                .script
                .iter()
                .map(|script| script.display().to_string()),
        );
        argv.extend(["--python-exit-code".to_owned(), "1".to_owned()]);
        argv.extend(recipe_tail(&self.files));
        argv.push(self.round_dir.display().to_string());
        argv
    }
}

/// The job the loop hands to the supervisor: one round at a time.
pub struct RenderLoop {
    job: RenderJob,
    rounds: Vec<RenderRound>,
    artifacts: Vec<RenderArtifact>,
    warnings: Vec<String>,
    progress: Vec<ProgressEvent>,
    engine: Option<EnginePins>,
    /// The Blender binary this loop executed, when it drove the process
    /// itself; the replay record pins it (version + binary SHA-256).
    pinned_bin: Option<PathBuf>,
    critic: Box<dyn Critic>,
    rendered_bytes: usize,
    retained: Vec<ReplayPart>,
}

impl RenderLoop {
    /// Validate the initial spec against the scene schema and the render
    /// bounds. Nothing is written and no process starts.
    pub fn new(job: RenderJob, critic: Box<dyn Critic>) -> Result<Self, RenderError> {
        let scene = check_scene(&job.scene)?;
        for asset in &scene.spec.assets {
            let path = job
                .asset_paths
                .get(&asset.asset_id)
                .ok_or_else(|| RenderError::MissingAsset(asset.asset_id.clone()))?;
            if !path.is_file() {
                return Err(RenderError::InputMissing(path.display().to_string()));
            }
        }
        if !(1..=MAX_THREADS).contains(&job.threads) {
            return Err(RenderError::Bounds("threads".to_owned()));
        }
        Ok(Self {
            job,
            rounds: vec![RenderRound {
                index: 0,
                scene,
                renders: Vec::new(),
                sidecar: None,
            }],
            artifacts: Vec::new(),
            warnings: Vec::new(),
            progress: Vec::new(),
            engine: None,
            pinned_bin: None,
            critic,
            rendered_bytes: 0,
            retained: Vec::new(),
        })
    }

    /// Write one round's canonical spec, recipe and job description.
    pub fn prepare(&self, index: usize) -> Result<RoundFiles, RenderError> {
        let round = self
            .rounds
            .get(index)
            .ok_or_else(|| RenderError::Bounds(format!("round {index}")))?;
        let round_dir = self
            .job
            .output_dir
            .join(crate::render_verify::round_name(index));
        std::fs::create_dir_all(&round_dir).map_err(|e| RenderError::Io(e.to_string()))?;
        std::fs::write(round_dir.join(SCENE_FILE), &round.scene.canonical)
            .map_err(|e| RenderError::Io(e.to_string()))?;
        let assets = &self.job.asset_paths;
        let (scene, specs, threads) = (&round.scene, &self.job.scene, self.job.threads);
        let files = write_recipe(&round_dir, Some(("scene_render.py", RECIPE)), |_files| {
            let job = json!({
                "scene": specs,
                "scene_spec_sha256": scene.digest,
                "round": index,
                "asset_paths": assets,
                "round_dir": round_dir.display().to_string(),
                "threads": threads,
                "samples": SAMPLES,
                "engine_target": ENGINE_TARGET,
                "recipe_version": RECIPE_VERSION,
            });
            serde_json::to_vec(&job).map_err(|e| RecipeError::InvalidJob(e.to_string()))
        })
        .map_err(RenderError::Recipe)?;
        Ok(RoundFiles { files, round_dir })
    }

    /// Verify a finished round, retain its artifacts and ask the critic for
    /// the next spec. Invalid sidecars and edits fail here.
    pub fn collect(&mut self, index: usize, result: &RecipeResult) -> Result<(), RenderError> {
        let scene = self.rounds[index].scene.clone();
        let engine = EnginePins {
            target: ENGINE_TARGET.to_owned(),
            recipe_version: RECIPE_VERSION.to_owned(),
            recipe_sha256: sha256_hex(RECIPE.as_bytes()),
            blender_version: result.tool_version.clone(),
        };
        if self.engine.as_ref().is_some_and(|pinned| pinned != &engine) {
            return Err(RenderError::VersionDrift);
        }
        self.engine = Some(engine.clone());
        let output = verify_round(
            &scene,
            &self.job.output_dir,
            index,
            result,
            MAX_RENDER_BYTES.saturating_sub(self.rendered_bytes),
        )?;
        self.rendered_bytes += output.png_bytes;
        self.warnings.extend(result.warnings.iter().cloned());
        self.artifacts.extend(output.artifacts);
        let renders_manifest = std::fs::read(
            self.job
                .output_dir
                .join(crate::render_verify::round_name(index))
                .join(crate::render_verify::RENDERS_FILE),
        )
        .map_err(|e| RenderError::Io(e.to_string()))?;
        self.retained.push(ReplayPart {
            scene: scene.canonical.as_bytes().to_vec(),
            renders: renders_manifest,
            critique: None,
        });
        let renders = output.renders;
        self.rounds[index].renders.clone_from(&renders);
        let set = RenderSet {
            scene_spec_sha256: scene.digest.clone(),
            engine,
            renders,
        };
        let Some(sidecar) = self
            .critic
            .critique(index, &set)
            .map_err(RenderError::Critique)?
        else {
            return Ok(());
        };
        let critique = validate_sidecar(&sidecar, &set, &scene).map_err(RenderError::Critique)?;
        let next = apply_edits(&scene, &critique.edits).map_err(RenderError::Critique)?;
        check_bounds(&next)?;
        let path = self
            .job
            .output_dir
            .join(crate::render_verify::round_name(index))
            .join(CRITIQUE_FILE);
        std::fs::write(&path, &sidecar).map_err(|e| RenderError::Io(e.to_string()))?;
        self.artifacts.push(RenderArtifact {
            name: format!(
                "{}/{CRITIQUE_FILE}",
                crate::render_verify::round_name(index)
            ),
            path,
            kind: "critique",
            bytes: sidecar.len(),
            sha256: sha256_hex(&sidecar),
        });
        self.retained[index].critique = Some(sidecar.clone());
        self.rounds[index].sidecar = Some(sidecar);
        self.rounds.push(RenderRound {
            index: self.rounds.len(),
            scene: next,
            renders: Vec::new(),
            sidecar: None,
        });
        Ok(())
    }

    /// Drive every round through one supervised Blender process. `cancel` is
    /// checked between views (the recipe sees a marker file) and between
    /// rounds; the deadline is the only forced kill.
    pub fn run(
        &mut self,
        blender_bin: &Path,
        deadline: Duration,
        cancel: &AtomicBool,
    ) -> Result<(), RenderError> {
        self.pinned_bin = Some(blender_bin.to_path_buf());
        while self.rounds.len() - 1 < MAX_ROUNDS {
            let index = self.rounds.len() - 1;
            let files = self.prepare(index)?;
            if cancel.load(Ordering::Acquire) {
                std::fs::write(&files.files.cancel, b"cancelled")
                    .map_err(|e| RenderError::Io(e.to_string()))?;
                return Err(RenderError::Recipe(RecipeError::Cancelled));
            }
            let mut child = Self::spawn(blender_bin, &files)?;
            let outcome = Self::wait(&mut child, deadline, cancel, &files);
            let stdout = drain(child.stdout.take().expect("stdout piped"));
            let stderr = drain(child.stderr.take().expect("stderr piped"));
            self.progress.extend(parse_progress(&stdout));
            if !stderr.trim().is_empty() {
                self.warnings.push(tail(&stderr, 8));
            }
            outcome.map_err(|error| {
                if stderr.trim().is_empty() {
                    error
                } else {
                    RenderError::Recipe(RecipeError::Failed(format!(
                        "{error}: {}",
                        tail(&stderr, 4)
                    )))
                }
            })?;
            let result = RecipeResult::read(&files.files.result).map_err(RenderError::Recipe)?;
            if let Some(failure) = result.failure() {
                return Err(RenderError::Recipe(failure));
            }
            self.collect(index, &result)?;
            if self.rounds[index].sidecar.is_none() {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Spawn one recipe process with piped output; no shell is involved.
    fn spawn(blender_bin: &Path, files: &RoundFiles) -> Result<Child, RenderError> {
        Command::new(blender_bin)
            .args(files.argv(blender_bin))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| RenderError::Recipe(spawn_error(blender_bin, &e)))
    }

    /// Poll one child, releasing it at a cancel boundary and killing only on
    /// deadline. A child that ignores cancel still ends at the deadline.
    fn wait(
        child: &mut Child,
        deadline: Duration,
        cancel: &AtomicBool,
        files: &RoundFiles,
    ) -> Result<(), RenderError> {
        let started = Instant::now();
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|e| RenderError::Io(e.to_string()))?
            {
                return if status.success() {
                    Ok(())
                } else {
                    Err(RenderError::Recipe(
                        crate::recipe::structured_error(&files.files.result)
                            .unwrap_or_else(|| RecipeError::Failed(format!("exit {status}"))),
                    ))
                };
            }
            if cancel.load(Ordering::Acquire) && !files.files.cancel.exists() {
                std::fs::write(&files.files.cancel, b"cancelled")
                    .map_err(|e| RenderError::Io(e.to_string()))?;
            }
            if started.elapsed() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(RenderError::Recipe(RecipeError::Timeout(deadline)));
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// Every round the loop actually rendered.
    #[must_use]
    pub fn rounds(&self) -> &[RenderRound] {
        &self.rounds
    }

    /// Every retained artifact (specs, manifests, PNGs and sidecars).
    #[must_use]
    pub fn artifacts(&self) -> &[RenderArtifact] {
        &self.artifacts
    }

    /// The progress events the recipe printed.
    #[must_use]
    pub fn progress(&self) -> &[ProgressEvent] {
        &self.progress
    }

    /// Non-fatal tool warnings.
    #[must_use]
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// The full replay record, built only from retained bytes.
    pub fn replay(&self) -> Result<Value, RenderError> {
        let engine = self.engine.as_ref().ok_or(RenderError::VersionDrift)?;
        let trace = crate::render_verify::replay(&self.retained, engine)?;
        let mut record = json!({
            "schema": "render-loop/v1",
            "manifest_version": MANIFEST_VERSION,
            "engine": engine,
            "iterations": trace,
            "artifacts": self.artifacts.iter().map(|a| json!({
                "name": a.name, "kind": a.kind, "bytes": a.bytes, "sha256": a.sha256,
            })).collect::<Vec<_>>(),
        });
        if let Some(blender_bin) = &self.pinned_bin {
            let pin = crate::sidecar_pin::pin_or(
                "blender",
                blender_bin,
                &engine.blender_version,
                |_| RenderError::Io("blender binary vanished".to_owned()),
                |reason| RenderError::Io(format!("floating pin: {reason}")),
                RenderError::Io,
            )?;
            record["tool_pin"] = json!(pin);
        }
        Ok(record)
    }
}

/// Reject a scene outside the v1 render bounds before any process starts.
pub fn check_bounds(scene: &ValidatedScene) -> Result<(), RenderError> {
    let spec = &scene.spec;
    for (name, found, max) in [
        ("views", spec.views.len(), MAX_VIEWS),
        ("objects", spec.objects.len(), MAX_OBJECTS),
        ("materials", spec.materials.len(), MAX_MATERIALS),
        ("cameras", spec.cameras.len(), MAX_VIEWS),
        ("lights", spec.lights.len(), MAX_LIGHTS),
        ("assets", spec.assets.len(), MAX_ASSETS),
    ] {
        if found > max {
            return Err(RenderError::Bounds(name.to_owned()));
        }
    }
    if scene.canonical.len() > 1024 * 1024 {
        return Err(RenderError::Bounds("scene bytes".to_owned()));
    }
    let mut views = Vec::new();
    for view in &spec.views {
        if view.width > MAX_VIEW_EDGE || view.height > MAX_VIEW_EDGE {
            return Err(RenderError::Bounds("view edge".to_owned()));
        }
        if view.targets.len() != 1
            || !Path::new(&view.targets[0])
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        {
            return Err(RenderError::Bounds("view target".to_owned()));
        }
        views.push(view.id.as_str());
    }
    for id in REQUIRED_VIEWS {
        if !views.contains(&id) {
            return Err(RenderError::MissingOutput(id.to_owned()));
        }
    }
    Ok(())
}

/// Validate a caller-supplied scene value and apply the render bounds.
fn check_scene(value: &Value) -> Result<ValidatedScene, RenderError> {
    let scene = scene_spec::validate(value)
        .map_err(|e| RenderError::Critique(CritiqueError::SceneInvalid(e)))?;
    check_bounds(&scene)?;
    Ok(scene)
}

/// A scratch directory for one render test, unique per test tag and process.
#[cfg(test)]
pub(crate) fn test_dir(tag: &str) -> PathBuf {
    let dir = crate::scratch_dir(&format!("scene-render-{tag}")).expect("scratch dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[cfg(test)]
#[path = "scene_render/tests.rs"]
mod tests;
