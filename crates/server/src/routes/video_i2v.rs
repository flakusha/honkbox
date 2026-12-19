//! `POST /v1/jobs/video-frames`: image-to-frame-sequence job
//! (`FEAT-video-i2v-frames`).
//!
//! Pipeline: resolve the init image (an existing job-bundle PNG artifact or
//! a bounded data URI), decode it with [`video_frames::decode_init_png`],
//! admit and register a `JobKind::Video` job (interruptible between frames,
//! not during a blocking FFI call), then render the deterministic CPU frame
//! sequence and write `frame_*.png`, `timeline.json` and `timeline.otio`
//! into a job bundle via [`video_frames::write_video_bundle`]. No muxer, no
//! model download, no GPU: the CPU frame path needs no weights.

use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use honkbox_api_types::{VideoFramesAccepted, VideoFramesInitImage, VideoFramesRequest};
use honkbox_sd_core::GeneratedImage;
use honkbox_sd_core::video::MAX_VIDEO_FPS;
use salvo::http::StatusCode;
use salvo::prelude::Response;
use tokio_util::sync::CancellationToken;

use super::AppConfig;
use super::chat_prep::{admit_then_register, with_job_id};
use super::image_ops_exec::ImageOpWorkError;
use super::openai_constraints::{json_response, openai_error_response};
use crate::jobs::video_frames::{
    FRAME_SIDECAR_NAME, OTIO_SIDECAR_NAME, ValidatedFramesJob, VideoFramesJob, build_sidecar,
    decode_init_png, encode_frames_png, layout_for, render_cpu_frames, validate_job,
    write_video_bundle,
};
use crate::jobs_registry::video_jobs::interruptible_between_frames;

/// Default recorded frames per second (H3's native rate); `fps` is optional.
const DEFAULT_FPS: u32 = 24;
/// Default deterministic interpolation seed.
const DEFAULT_SEED: u64 = 0;
/// Longest accepted prompt, in bytes (same cap as the panorama route).
pub(crate) const VIDEO_MAX_PROMPT_BYTES: usize = 4000;
/// Longest accepted checkpoint slug, in bytes.
pub(crate) const VIDEO_MAX_CHECKPOINT_BYTES: usize = 200;
/// Largest accepted decoded init image, in bytes.
pub(crate) const VIDEO_MAX_INIT_IMAGE_BYTES: usize = 8 * 1024 * 1024;
/// Largest accepted init-image data URI string (base64 of the decoded cap
/// plus its header, bounded before decode).
pub(crate) const VIDEO_MAX_INIT_DATA_URI_BYTES: usize = 12 * 1024 * 1024;
/// How often the cancel bridge polls the registry token while a job runs.
const CANCEL_POLL: Duration = Duration::from_millis(5);

/// Why a video-frames request was refused. Hand-rolled (no `anyhow` /
/// `thiserror`), mapped onto the named `OpenAI`-envelope errors below.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum VideoI2vError {
    /// Invalid request parameters (`invalid_video_frames_request`).
    InvalidRequest(String),
    /// Init image missing, unreadable, oversized or undecodable.
    InitImage(String),
    /// The server has no data dir to commit a bundle into.
    StorageUnavailable,
    /// Storage failure; the detail is logged, never echoed.
    Storage(String),
}

impl fmt::Display for VideoI2vError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(message) | Self::InitImage(message) => f.write_str(message),
            Self::StorageUnavailable => {
                f.write_str("no data dir: video-frames job bundles are disabled")
            }
            Self::Storage(_) => f.write_str("video-frames bundle storage failure"),
        }
    }
}

impl std::error::Error for VideoI2vError {}

impl VideoI2vError {
    /// `OpenAI`-envelope response with the stable named error code.
    fn into_response(self) -> Response {
        match self {
            Self::InvalidRequest(message) | Self::InitImage(message) => openai_error_response(
                StatusCode::BAD_REQUEST,
                message,
                Some("invalid_video_frames_request"),
            ),
            Self::StorageUnavailable => openai_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "no data dir: video-frames job bundles are disabled".to_owned(),
                Some("video_storage_unavailable"),
            ),
            Self::Storage(detail) => {
                tracing::warn!(error = %detail, "video-frames bundle storage failure");
                openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "video-frames bundle storage failure".to_owned(),
                    Some("video_storage_failed"),
                )
            }
        }
    }
}

/// Resolved init image plus the validated job it feeds.
struct ResolvedInit {
    job: ValidatedFramesJob,
    init: GeneratedImage,
    init_sha256: String,
}

/// `POST /v1/jobs/video-frames`: admit one video frame-sequence job and
/// answer `202` with its id and the deterministic frame file names. The
/// frames and both sidecars land in `<data_dir>/jobs/<ulid>/`.
#[utoipa::path(
    post,
    path = "/v1/jobs/video-frames",
    request_body = VideoFramesRequest,
    responses(
        (status = 202, description = "Job accepted; frame_*.png + timeline.json + timeline.otio land in the job bundle", body = VideoFramesAccepted),
        (status = 400, description = "Invalid bounds or bad init image (`invalid_video_frames_request`)", body = honkbox_api_types::OpenAiError),
        (status = 413, description = "Request body exceeds the byte cap", body = honkbox_api_types::OpenAiError),
        (status = 429, description = "Admission queue full or wait exceeded", body = honkbox_api_types::OpenAiError),
        (status = 503, description = "No data dir for the job bundle (`video_storage_unavailable`)", body = honkbox_api_types::OpenAiError)
    )
)]
// ponytail: single route handler; splitting would add wiring for no behavior change.
#[allow(clippy::too_many_lines)]
pub(crate) async fn post_video_frames(
    config: AppConfig,
    body: Result<VideoFramesRequest, String>,
) -> Response {
    let req = match body {
        Ok(req) => req,
        Err(detail) => {
            return VideoI2vError::InvalidRequest(format!(
                "invalid video-frames request: {detail}"
            ))
            .into_response();
        }
    };
    let Some(data_dir) = config.data_dir.clone() else {
        return VideoI2vError::StorageUnavailable.into_response();
    };
    // Reading the artifact file and decoding arbitrary PNG bytes are blocking
    // work: keep them off the async worker. A bad init image is refused
    // before any admission lease or registry entry exists.
    let resolve_dir = data_dir.clone();
    let resolved = match tokio::task::spawn_blocking(move || resolve_init(&req, &resolve_dir)).await
    {
        Ok(Ok(resolved)) => resolved,
        Ok(Err(err)) => return err.into_response(),
        Err(err) => {
            return VideoI2vError::Storage(format!("init image task failed: {err}"))
                .into_response();
        }
    };
    let ResolvedInit {
        job,
        init,
        init_sha256,
    } = resolved;
    let Some(layout) = layout_for(job.frames, false) else {
        return VideoI2vError::InvalidRequest(format!(
            "video frames {} outside the accepted range",
            job.frames
        ))
        .into_response();
    };
    // Admission first, registration second (a 429 has no registered job).
    // Video work is interruptible between frames (the token is bridged into
    // the bundle commit points), never during a blocking FFI call.
    let (lease, guard) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Sd).await,
        crate::jobs_registry::JobKind::Video,
        job.checkpoint.clone(),
        interruptible_between_frames(),
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return openai_error_response(status, message, None),
    };
    let job_id = guard.id().to_owned();
    let token = guard.token().clone();
    let width = job.width;
    let height = job.height;
    let fps = job.fps;
    let frames = layout.frames;
    tokio::task::spawn_blocking(move || {
        // Drop the lease before the guard so a client that sees the job
        // vanish from `GET /v1/jobs` can immediately re-admit a new job.
        let _guard = guard;
        let _lease = lease;
        run_job(&data_dir, &job, &init, &init_sha256, &token);
    });
    with_job_id(
        json_response(
            StatusCode::ACCEPTED,
            VideoFramesAccepted {
                job_id: job_id.clone(),
                status: "queued".to_owned(),
                width,
                height,
                fps,
                frames,
                timeline: FRAME_SIDECAR_NAME.to_owned(),
                otio: OTIO_SIDECAR_NAME.to_owned(),
            },
        ),
        &job_id,
    )
}

/// Validate the request, resolve and decode its init image, and return the
/// bounded job plus decoded RGBA pixels and raw-byte digest.
fn resolve_init(req: &VideoFramesRequest, data_dir: &Path) -> Result<ResolvedInit, VideoI2vError> {
    if req.prompt.trim().is_empty() {
        return Err(VideoI2vError::InvalidRequest(
            "prompt must not be empty".to_owned(),
        ));
    }
    if req.prompt.len() > VIDEO_MAX_PROMPT_BYTES {
        return Err(VideoI2vError::InvalidRequest(format!(
            "prompt exceeds {VIDEO_MAX_PROMPT_BYTES} bytes"
        )));
    }
    let checkpoint = req
        .checkpoint
        .as_deref()
        .map(str::trim)
        .filter(|checkpoint| !checkpoint.is_empty());
    if checkpoint.is_some_and(|checkpoint| checkpoint.len() > VIDEO_MAX_CHECKPOINT_BYTES) {
        return Err(VideoI2vError::InvalidRequest(format!(
            "checkpoint exceeds {VIDEO_MAX_CHECKPOINT_BYTES} bytes"
        )));
    }
    let fps = req.fps.unwrap_or(DEFAULT_FPS);
    if fps == 0 || fps > MAX_VIDEO_FPS {
        return Err(VideoI2vError::InvalidRequest(format!(
            "video fps {fps} outside 1..={MAX_VIDEO_FPS}"
        )));
    }
    // Validate the declared bounds before touching disk or decoding pixels,
    // so an over-cap request never does image work. Missing edges use the
    // placeholder 1 here and are resolved from the decoded init image below.
    let declared = VideoFramesJob {
        prompt: req.prompt.clone(),
        seed: req.seed.unwrap_or(DEFAULT_SEED),
        fps,
        width: req.width.unwrap_or(1),
        height: req.height.unwrap_or(1),
        frames: req.frames,
        checkpoint: checkpoint.map(str::to_owned),
    };
    validate_job(&declared).map_err(VideoI2vError::InvalidRequest)?;
    let init_bytes = load_init_bytes(data_dir, &req.init_image)?;
    let init = decode_init_png(&init_bytes).map_err(VideoI2vError::InitImage)?;
    let width = req.width.unwrap_or(init.width);
    let height = req.height.unwrap_or(init.height);
    if (width, height) != (init.width, init.height) {
        return Err(VideoI2vError::InvalidRequest(format!(
            "init image is {}x{} but request asked for {width}x{height} — frames use the init image as-is",
            init.width, init.height
        )));
    }
    let job = validate_job(&VideoFramesJob {
        width,
        height,
        ..declared
    })
    .map_err(VideoI2vError::InvalidRequest)?;
    let init_sha256 = crate::jobs::determinism::sha256_hex(&init_bytes);
    Ok(ResolvedInit {
        job,
        init,
        init_sha256,
    })
}

/// Resolve the init-image source into bounded raw image bytes.
fn load_init_bytes(
    data_dir: &Path,
    source: &VideoFramesInitImage,
) -> Result<Vec<u8>, VideoI2vError> {
    match source {
        VideoFramesInitImage::DataUri(uri) => {
            if uri.len() > VIDEO_MAX_INIT_DATA_URI_BYTES {
                return Err(VideoI2vError::InitImage(format!(
                    "init_image data URI exceeds {VIDEO_MAX_INIT_DATA_URI_BYTES} bytes"
                )));
            }
            let (_, bytes) = super::image_ops_params::decode_data_uri(uri).map_err(|err| {
                let message = match err {
                    ImageOpWorkError::Bad { message, .. } => message,
                    other => format!("init_image data URI is invalid: {}", error_label(&other)),
                };
                VideoI2vError::InitImage(message)
            })?;
            if bytes.len() > VIDEO_MAX_INIT_IMAGE_BYTES {
                return Err(VideoI2vError::InitImage(format!(
                    "init_image bytes ({} bytes) exceed {VIDEO_MAX_INIT_IMAGE_BYTES} bytes",
                    bytes.len()
                )));
            }
            Ok(bytes)
        }
        VideoFramesInitImage::Artifact(artifact) => {
            super::job_content::validate_id(&artifact.bundle).map_err(|_| {
                VideoI2vError::InitImage(
                    "init_image artifact bundle must be a 26-character Crockford ULID".to_owned(),
                )
            })?;
            if super::job_content::validate_content_name(&artifact.name).is_err()
                || !Path::new(&artifact.name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            {
                return Err(VideoI2vError::InitImage(
                    "init_image artifact name must be a bounded top-level .png file name"
                        .to_owned(),
                ));
            }
            let path = data_dir
                .join("jobs")
                .join(&artifact.bundle)
                .join(&artifact.name);
            let meta = std::fs::symlink_metadata(&path).map_err(|_| {
                VideoI2vError::InitImage(format!(
                    "init_image artifact {}/{} not found",
                    artifact.bundle, artifact.name
                ))
            })?;
            if !meta.is_file() {
                return Err(VideoI2vError::InitImage(format!(
                    "init_image artifact {}/{} is not a regular file",
                    artifact.bundle, artifact.name
                )));
            }
            if meta.len() > VIDEO_MAX_INIT_IMAGE_BYTES as u64 {
                return Err(VideoI2vError::InitImage(format!(
                    "init_image artifact {}/{} exceeds {VIDEO_MAX_INIT_IMAGE_BYTES} bytes",
                    artifact.bundle, artifact.name
                )));
            }
            std::fs::read(&path).map_err(|err| {
                VideoI2vError::Storage(format!(
                    "cannot read init_image artifact {}/{}: {err}",
                    artifact.bundle, artifact.name
                ))
            })
        }
    }
}

fn error_label(err: &ImageOpWorkError) -> &'static str {
    match err {
        ImageOpWorkError::Bad { .. } => "invalid data URI",
        ImageOpWorkError::Failed(_) => "decode failed",
        ImageOpWorkError::Cancelled { .. } => "cancelled",
    }
}

/// Render, encode and commit the frame sequence. The registry token is
/// bridged into the `AtomicBool` the frame writer polls between committed
/// files; no FFI call is involved on the CPU path.
fn run_job(
    data_dir: &Path,
    job: &ValidatedFramesJob,
    init: &GeneratedImage,
    init_sha256: &str,
    token: &CancellationToken,
) {
    if token.is_cancelled() {
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let result = {
        let cancel_watch = Arc::clone(&cancel);
        let finished_watch = Arc::clone(&finished);
        let watch_token = token.clone();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                while !finished_watch.load(Ordering::Acquire) {
                    if watch_token.is_cancelled() {
                        cancel_watch.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(CANCEL_POLL);
                }
            });
            if token.is_cancelled() {
                cancel.store(true, Ordering::Release);
            }
            let result = render_and_commit(data_dir, job, init, init_sha256, &cancel);
            finished.store(true, Ordering::Release);
            result
        })
    };
    if let Err(err) = result {
        tracing::warn!(kind = "video", error = %err, "video frame job failed");
    }
}

/// The synchronous frame pipeline: render, encode, build sidecars, commit.
fn render_and_commit(
    data_dir: &Path,
    job: &ValidatedFramesJob,
    init: &GeneratedImage,
    init_sha256: &str,
    cancel: &AtomicBool,
) -> Result<(), String> {
    let frames = render_cpu_frames(init, job.frames, job.seed, cancel)?;
    let frames_png = encode_frames_png(&frames)?;
    let sidecar = build_sidecar(job, init_sha256);
    write_video_bundle(data_dir, &frames_png, &sidecar, cancel)?;
    Ok(())
}
