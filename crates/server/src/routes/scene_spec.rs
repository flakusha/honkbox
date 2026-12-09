//! `POST /v1/scene-specs/plan` — deterministic scene-spec admission
//! (TASK-scene-spec-schema).
//!
//! The route is pure planning: it validates a `scene-spec/v1` document with
//! the closed validator in `honkbox_external_tools`, resolves every declared
//! asset against the content-addressed artifact store, optionally persists
//! the canonical bytes, and answers with the scene digest plus the ordered
//! per-view seed plan. It registers NO job, takes NO admission lease and
//! spawns NO Blender: re-submitting the same spec is answered identically
//! from validation alone, so `GET /v1/jobs` stays empty across every
//! rejection and success.
//!
//! `validate_and_resolve_scene_spec` is the single source of truth shared
//! with `routes/blender.rs` (consumed by TASK-render-critique-loop): no
//! second scene format exists.

use salvo::http::StatusCode;

use super::blender::MAX_INPUT_BYTES;
use super::openai_constraints::{json_response, openai_error_response};
use crate::routes::AppConfig;
use honkbox_api_types::{
    OpenAiError, SceneSpecPlanRequest, SceneSpecPlanResponse, SceneSpecResolvedAsset,
    SceneSpecViewSeedPlan,
};
use honkbox_external_tools::scene_spec::{
    self as scene_spec_core, AssetRole, SceneSpecError, ValidatedScene,
};

/// A named pre-admission rejection: status, message, error code.
pub(crate) type Rejection = (StatusCode, String, &'static str);

/// `POST /v1/scene-specs/plan`: validate, resolve and canonically persist a
/// `scene-spec/v1` document without admitting any job.
#[utoipa::path(
    post,
    path = "/v1/scene-specs/plan",
    request_body = SceneSpecPlanRequest,
    responses(
        (status = 200, description = "The spec validated, every asset resolved, and the deterministic view/seed plan derived", body = SceneSpecPlanResponse),
        (status = 400, description = "The spec or an asset violates the closed scene-spec/v1 contract (named scene_spec_* code)", body = OpenAiError),
        (status = 404, description = "A declared asset is not stored", body = OpenAiError),
        (status = 409, description = "An asset id does not equal its declared digest", body = OpenAiError),
        (status = 413, description = "A stored asset or the canonical bytes exceed the caps", body = OpenAiError)
    )
)]
pub(crate) async fn post_scene_spec_plan(config: AppConfig, body: Vec<u8>) -> salvo::Response {
    let req: SceneSpecPlanRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(_) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid scene spec plan request: malformed JSON or unknown fields".to_string(),
                Some("scene_spec_request_invalid"),
            );
        }
    };
    let (validated, assets) =
        match validate_and_resolve_scene_spec(&req.scene_spec, &config.artifacts) {
            Ok(pair) => pair,
            Err(rejection) => {
                return openai_error_response(rejection.0, rejection.1, Some(rejection.2));
            }
        };
    let canonical_artifact_id = if req.persist && config.data_dir.is_some() {
        match config
            .artifacts
            .put_bytes(validated.canonical.as_bytes(), "application/json")
        {
            Ok(info) => Some(info.id),
            Err(err) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("cannot persist the canonical scene: {err}"),
                    Some("scene_spec_persist_failed"),
                );
            }
        }
    } else {
        None
    };
    let views = validated
        .view_plan
        .iter()
        .map(|plan| {
            let view = validated
                .spec
                .views
                .iter()
                .find(|view| view.id == plan.view_id);
            let seed = |stage: &str| {
                plan.seeds
                    .iter()
                    .find(|(name, _)| name == stage)
                    .map_or(0, |(_, value)| *value)
            };
            SceneSpecViewSeedPlan {
                view_id: plan.view_id.clone(),
                camera_id: view.map_or_else(String::new, |view| view.camera_id.clone()),
                width: view.map_or(0, |view| view.width),
                height: view.map_or(0, |view| view.height),
                output_name: view
                    .and_then(|view| view.targets.first().cloned())
                    .unwrap_or_default(),
                setup_seed: seed("setup"),
                render_seed: seed("render"),
                post_seed: seed("post"),
            }
        })
        .collect();
    json_response(
        StatusCode::OK,
        &SceneSpecPlanResponse {
            schema_version: scene_spec_core::SCHEMA_ID.to_owned(),
            engine_target: "blender_cycles_cpu".to_owned(),
            scene_sha256: validated.digest,
            canonical_bytes: validated.canonical.len() as u64,
            canonical_artifact_id,
            assets,
            views,
        },
    )
}

/// Validate a caller-supplied `scene-spec/v1` document and resolve every
/// declared asset against the artifact registry. Shared seam:
/// TASK-render-critique-loop calls THIS instead of re-validating.
/// `Err` is the named rejection (400 / 404 / 409 / 413).
pub(crate) fn validate_and_resolve_scene_spec(
    value: &serde_json::Value,
    artifacts: &crate::artifacts::Registry,
) -> Result<(ValidatedScene, Vec<SceneSpecResolvedAsset>), Rejection> {
    // Step 1 — full validation BEFORE any artifact read.
    let validated = scene_spec_core::validate(value).map_err(|err| scene_rejection(&err))?;
    // Step 2 — the asset closure, also before any admission or lease.
    let mut assets = Vec::with_capacity(validated.spec.assets.len());
    for asset in &validated.spec.assets {
        let Some((path, size)) = artifacts.stored_blob(&asset.asset_id) else {
            return Err((
                StatusCode::NOT_FOUND,
                format!("asset {:?} is not stored", asset.asset_id),
                "scene_spec_asset_missing",
            ));
        };
        if size > MAX_INPUT_BYTES {
            return Err((
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "asset {:?} is {size} bytes; the cap is {MAX_INPUT_BYTES}",
                    asset.asset_id
                ),
                "scene_spec_asset_too_large",
            ));
        }
        // The artifact id IS the content digest: the blob lives at its own
        // sha256 path, so existence under the id proves the digest matches.
        if !format_matches(asset.role, &blob_first_bytes(&path)) {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "asset {:?} bytes do not match its declared role {:?}",
                    asset.asset_id,
                    role_name(asset.role)
                ),
                "scene_spec_asset_role_mismatch",
            ));
        }
        assets.push(SceneSpecResolvedAsset {
            asset_id: asset.asset_id.clone(),
            sha256: asset.sha256.clone(),
            role: role_name(asset.role).to_owned(),
            bytes: size,
        });
    }
    Ok((validated, assets))
}

/// Map a validator code onto the exact named HTTP rejection.
fn scene_rejection(err: &SceneSpecError) -> Rejection {
    let (status, code) = match err.code {
        "limit_exceeded" => (StatusCode::PAYLOAD_TOO_LARGE, "scene_spec_limit_exceeded"),
        "asset_id_digest_mismatch" => (StatusCode::CONFLICT, "scene_spec_asset_digest_mismatch"),
        "schema_version_unsupported" => (StatusCode::BAD_REQUEST, "scene_spec_schema_version"),
        "engine_target_unsupported" => (StatusCode::BAD_REQUEST, "scene_spec_engine_target"),
        "unknown_field" => (StatusCode::BAD_REQUEST, "scene_spec_unknown_field"),
        "parse_error" => (StatusCode::BAD_REQUEST, "scene_spec_parse_error"),
        "duplicate_id" => (StatusCode::BAD_REQUEST, "scene_spec_duplicate_id"),
        "invalid_sha256" => (StatusCode::BAD_REQUEST, "scene_spec_invalid_sha256"),
        "unknown_asset" => (StatusCode::BAD_REQUEST, "scene_spec_unknown_asset"),
        "unknown_material" => (StatusCode::BAD_REQUEST, "scene_spec_unknown_material"),
        "unknown_parent" => (StatusCode::BAD_REQUEST, "scene_spec_unknown_parent"),
        "unknown_camera" => (StatusCode::BAD_REQUEST, "scene_spec_unknown_camera"),
        "invalid_role" => (StatusCode::BAD_REQUEST, "scene_spec_invalid_role"),
        "invalid_camera" => (StatusCode::BAD_REQUEST, "scene_spec_invalid_camera"),
        "invalid_dimensions" => (StatusCode::BAD_REQUEST, "scene_spec_invalid_dimensions"),
        "unsafe_path" => (StatusCode::BAD_REQUEST, "scene_spec_unsafe_path"),
        "invalid_light" => (StatusCode::BAD_REQUEST, "scene_spec_invalid_light"),
        "non_finite_number" => (StatusCode::BAD_REQUEST, "scene_spec_non_finite"),
        "non_positive_scale" => (StatusCode::BAD_REQUEST, "scene_spec_non_positive_scale"),
        "parent_cycle" => (StatusCode::BAD_REQUEST, "scene_spec_parent_cycle"),
        // The validator's code set is closed; this arm is unreachable but
        // keeps the match exhaustive without a panic path.
        _ => (StatusCode::BAD_REQUEST, "scene_spec_invalid"),
    };
    (status, format!("{} ({code})", err), code)
}

/// The first bytes of a stored blob, for format sniffing.
fn blob_first_bytes(path: &std::path::Path) -> Vec<u8> {
    use std::io::Read;
    let mut window = [0_u8; 512];
    let mut out = Vec::new();
    if let Ok(mut file) = std::fs::File::open(path)
        && let Ok(n) = file.read(&mut window)
    {
        out.extend_from_slice(&window[..n]);
    }
    out
}

/// Whether the sniffed bytes suit the declared [`AssetRole`]. Meshes are
/// GLB/glTF, PLY, OBJ or STL; texture slots are PNG, JPEG, WebP or EXR.
/// Unrecognizable bytes match no role: reject-not-guess.
fn format_matches(role: AssetRole, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    if role == AssetRole::Mesh {
        bytes.starts_with(b"glTF") // GLB binary / glTF JSON magic
            || bytes.starts_with(b"ply") // PLY ascii or binary
            || bytes.starts_with(b"solid") // STL ascii
            || bytes.starts_with(b"#") // OBJ comment line
            || bytes.starts_with(b"o ") // OBJ object line
            || bytes.starts_with(b"v ") // OBJ vertex line
    } else {
        bytes.starts_with(&[0x89, b'P', b'N', b'G']) // PNG
            || bytes.starts_with(&[0xFF, 0xD8, 0xFF]) // JPEG
            || (bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP".as_slice()))
            || bytes.starts_with(&[0x76, 0x2f, 0x31, 0x01]) // OpenEXR
    }
}

/// The wire name of a declared role (`AssetRole`'s snake_case serde form).
fn role_name(role: AssetRole) -> &'static str {
    match role {
        AssetRole::Mesh => "mesh",
        AssetRole::Albedo => "albedo",
        AssetRole::Normal => "normal",
        AssetRole::Roughness => "roughness",
        AssetRole::Metalness => "metalness",
        AssetRole::Ao => "ao",
        AssetRole::Height => "height",
    }
}
