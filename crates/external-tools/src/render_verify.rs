//! Output verification and replay of the scene render loop
//! (TASK-render-critique-loop).
//!
//! Verification runs BEFORE anything is promoted: the recipe's render
//! manifest must describe exactly the declared view plan, every PNG must be
//! PNG bytes with its declared dimensions and the digest the recipe
//! reported, and the total must stay under the byte cap. Replay rebuilds
//! the iteration trace from bundle artifacts alone (canonical spec, render
//! manifest, sidecar) and reaches the same records the live loop did.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::critique::{
    CritiqueError, EnginePins, RenderRef, RenderSet, apply_edits, validate_sidecar,
};
use crate::recipe::{RecipeResult, png_dimensions, sha256_hex};
use crate::scene_render::{MAX_ROUNDS, RenderError, check_bounds};
use crate::scene_spec::{self, ValidatedScene};

/// The canonical spec file of a round.
pub const SCENE_FILE: &str = "scene.json";
/// The validated sidecar file of a round.
pub const CRITIQUE_FILE: &str = "critique.json";
/// The recipe's own per-round render manifest.
pub const RENDERS_FILE: &str = "renders.json";
/// The recipe script's file name.
pub const RECIPE_FILE: &str = "scene_render.py";

/// Ceiling on one recipe render manifest (bytes).
const RECIPE_MANIFEST_MAX_BYTES: usize = 64 * 1024;

/// One row of the recipe's render manifest.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeRender {
    view_id: String,
    path: String,
    width: u32,
    height: u32,
    sha256: String,
}

/// The recipe's render manifest of one round.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecipeRenders {
    scene_spec_sha256: String,
    renders: Vec<RecipeRender>,
}

/// The directory name of round `index`.
#[must_use]
pub fn round_name(index: usize) -> String {
    format!("i{index:03}")
}

/// One file the loop produced, as the bundle manifest records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderArtifact {
    /// Bundle-relative name (`i000/front.png`).
    pub name: String,
    /// Where the file is now.
    pub path: PathBuf,
    /// `scene_spec`, `critique`, `render_manifest` or `render`.
    pub kind: &'static str,
    /// Size in bytes.
    pub bytes: usize,
    /// sha256 of the bytes.
    pub sha256: String,
}

/// What one round retained: the record replay rebuilds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IterationRecord {
    /// Round index.
    pub iteration: u32,
    /// Digest of the canonical spec that was rendered.
    pub scene_spec_sha256: String,
    /// Bundle path of the canonical spec.
    pub scene_spec_path: String,
    /// Size of the canonical spec in bytes.
    pub scene_spec_bytes: usize,
    /// The ordered renders.
    pub renders: Vec<RenderRef>,
    /// Bundle path of the recipe's render manifest.
    pub render_manifest_path: String,
    /// Edit ids of the sidecar these renders produced.
    pub edits_applied: Vec<String>,
    /// sha256 of that sidecar.
    pub critique_sha256: Option<String>,
    /// Bundle path of that sidecar.
    pub critique_path: Option<String>,
}

/// One round's retained artifacts, for replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayPart {
    /// The canonical spec bytes.
    pub scene: Vec<u8>,
    /// The recipe's render manifest bytes.
    pub renders: Vec<u8>,
    /// The sidecar the round produced, when the critic proposed one.
    pub critique: Option<Vec<u8>>,
}

/// What [`verify_round`] handed back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundOutput {
    /// The ordered renders.
    pub renders: Vec<RenderRef>,
    /// The recipe manifest and the PNGs, in that order.
    pub artifacts: Vec<RenderArtifact>,
    /// Total PNG bytes.
    pub png_bytes: usize,
}

/// An IO failure, as the loop names it.
fn io(err: &std::io::Error) -> RenderError {
    RenderError::Io(err.to_string())
}

/// Whether a string is exactly 64 lowercase hex digits.
fn is_hex64(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// The render seed of view `index` (the `render` stage of its seed plan).
pub(crate) fn render_seed(scene: &ValidatedScene, index: usize) -> u64 {
    scene.view_plan[index]
        .seeds
        .iter()
        .find(|(stage, _)| stage == "render")
        .map_or(0, |(_, seed)| *seed)
}

/// The bundle path of view `index`'s PNG in round `round`.
#[must_use]
pub fn render_path(round: usize, scene: &ValidatedScene, index: usize) -> String {
    format!(
        "{}/{}",
        round_name(round),
        scene.spec.views[index].targets[0]
    )
}

/// Check the recipe's render manifest of round `round` against the
/// declared view plan and turn it into the ordered render references.
pub fn recipe_renders(
    bytes: &[u8],
    scene: &ValidatedScene,
    round: usize,
) -> Result<Vec<RenderRef>, RenderError> {
    if bytes.len() > RECIPE_MANIFEST_MAX_BYTES {
        return Err(RenderError::OutputTooLarge(bytes.len()));
    }
    let manifest: RecipeRenders =
        serde_json::from_slice(bytes).map_err(|e| RenderError::RecipeManifest(e.to_string()))?;
    if manifest.scene_spec_sha256 != scene.digest {
        return Err(RenderError::HashMismatch(format!(
            "{}/{}",
            round_name(round),
            RENDERS_FILE
        )));
    }
    let (found, declared) = (manifest.renders.len(), scene.spec.views.len());
    if found < declared {
        return Err(RenderError::MissingOutput(format!(
            "{found} of {declared} renders"
        )));
    }
    if found > declared {
        return Err(RenderError::UnexpectedOutput(format!(
            "{found} of {declared} renders"
        )));
    }
    manifest
        .renders
        .into_iter()
        .enumerate()
        .map(|(index, row)| {
            let view = &scene.spec.views[index];
            if row.view_id != view.id || row.path != render_path(round, scene, index) {
                return Err(RenderError::UnexpectedOutput(row.path));
            }
            if row.width != view.width || row.height != view.height {
                return Err(RenderError::Dimensions(row.path.clone()));
            }
            if !is_hex64(&row.sha256) {
                return Err(RenderError::HashMismatch(row.path));
            }
            Ok(RenderRef {
                view_id: row.view_id,
                path: row.path,
                width: row.width,
                height: row.height,
                artifact_id: row.sha256.clone(),
                sha256: row.sha256,
                seed: render_seed(scene, index),
            })
        })
        .collect()
}

/// Verify one finished round against the declared view plan, the recipe's
/// report and the byte budget.
///
/// `budget` is what the whole job may still render.
pub fn verify_round(
    scene: &ValidatedScene,
    output_dir: &Path,
    round: usize,
    result: &RecipeResult,
    budget: usize,
) -> Result<RoundOutput, RenderError> {
    let prefix = round_name(round);
    let kind = |path: &Path| {
        result
            .artifacts
            .iter()
            .find(|artifact| artifact.path == path)
            .map(|artifact| artifact.kind.as_str())
    };
    let manifest_path = output_dir.join(&prefix).join(RENDERS_FILE);
    if kind(&manifest_path) != Some("render_manifest") {
        return Err(RenderError::MissingOutput(format!(
            "{prefix}/{RENDERS_FILE}"
        )));
    }
    let manifest_bytes = std::fs::read(&manifest_path).map_err(|e| io(&e))?;
    let renders = recipe_renders(&manifest_bytes, scene, round)?;
    let listed = result
        .artifacts
        .iter()
        .filter(|artifact| artifact.kind == "render")
        .count();
    if listed != renders.len() {
        return Err(RenderError::UnexpectedOutput(format!(
            "{listed} renders; the view plan declares {}",
            renders.len()
        )));
    }
    let mut artifacts = vec![RenderArtifact {
        name: format!("{prefix}/{RENDERS_FILE}"),
        path: manifest_path,
        kind: "render_manifest",
        bytes: manifest_bytes.len(),
        sha256: sha256_hex(&manifest_bytes),
    }];
    let mut png_bytes = 0usize;
    for render in &renders {
        let path = output_dir.join(&render.path);
        if kind(&path) != Some("render") {
            return Err(RenderError::MissingOutput(render.path.clone()));
        }
        let bytes = std::fs::read(&path).map_err(|e| io(&e))?;
        png_bytes += bytes.len();
        if png_bytes > budget {
            return Err(RenderError::OutputTooLarge(png_bytes));
        }
        let dimensions = png_dimensions(&bytes);
        if dimensions.is_none() {
            return Err(RenderError::NotPng(render.path.clone()));
        }
        if dimensions != Some((render.width, render.height)) {
            return Err(RenderError::Dimensions(render.path.clone()));
        }
        let digest = sha256_hex(&bytes);
        if digest != render.sha256 {
            return Err(RenderError::HashMismatch(render.path.clone()));
        }
        artifacts.push(RenderArtifact {
            name: render.path.clone(),
            path,
            kind: "render",
            bytes: bytes.len(),
            sha256: digest,
        });
    }
    Ok(RoundOutput {
        renders,
        artifacts,
        png_bytes,
    })
}

/// The renders a sidecar of this round may refer to.
fn render_set(scene: &ValidatedScene, renders: &[RenderRef], engine: &EnginePins) -> RenderSet {
    RenderSet {
        scene_spec_sha256: scene.digest.clone(),
        engine: engine.clone(),
        renders: renders.to_vec(),
    }
}

/// Rebuild the iteration trace from retained artifacts alone: each spec is
/// validated, each render manifest checked against its view plan, each
/// sidecar validated against its renders, and each later spec must be the
/// exact result of replaying the edits before it. Operational ids and
/// timestamps never enter: the trace is a function of the bytes alone.
pub fn replay(
    parts: &[ReplayPart],
    engine: &EnginePins,
) -> Result<Vec<IterationRecord>, RenderError> {
    let mut trace = Vec::with_capacity(parts.len());
    let mut expected: Option<String> = None;
    for (index, part) in parts.iter().enumerate() {
        if index >= MAX_ROUNDS {
            return Err(RenderError::Bounds("iterations".to_owned()));
        }
        let value: serde_json::Value = serde_json::from_slice(&part.scene)
            .map_err(|e| RenderError::Critique(CritiqueError::Malformed(e.to_string())))?;
        let scene = scene_spec::validate(&value)
            .map_err(|e| RenderError::Critique(CritiqueError::SceneInvalid(e)))?;
        if expected
            .as_deref()
            .is_some_and(|digest| digest != scene.digest)
        {
            return Err(RenderError::Critique(CritiqueError::SceneHashMismatch {
                expected: expected.unwrap_or_default(),
                found: scene.digest,
            }));
        }
        check_bounds(&scene)?;
        let renders = recipe_renders(&part.renders, &scene, index)?;
        let prefix = round_name(index);
        let mut record = IterationRecord {
            iteration: u32::try_from(index).unwrap_or(u32::MAX),
            scene_spec_sha256: scene.digest.clone(),
            scene_spec_path: format!("{prefix}/{SCENE_FILE}"),
            scene_spec_bytes: part.scene.len(),
            renders,
            render_manifest_path: format!("{prefix}/{RENDERS_FILE}"),
            edits_applied: Vec::new(),
            critique_sha256: None,
            critique_path: None,
        };
        expected = None;
        if let Some(bytes) = &part.critique {
            let sidecar =
                validate_sidecar(bytes, &render_set(&scene, &record.renders, engine), &scene)
                    .map_err(RenderError::Critique)?;
            let next = apply_edits(&scene, &sidecar.edits).map_err(RenderError::Critique)?;
            check_bounds(&next)?;
            record.edits_applied = sidecar.edits.iter().map(|edit| edit.id.clone()).collect();
            record.critique_sha256 = Some(sha256_hex(bytes));
            record.critique_path = Some(format!("{prefix}/{CRITIQUE_FILE}"));
            expected = Some(next.digest);
        }
        trace.push(record);
    }
    Ok(trace)
}
