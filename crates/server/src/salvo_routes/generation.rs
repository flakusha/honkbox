//! Salvo endpoints for the text/image generation family. Handler logic lives
//! in the route modules; this file only adapts request parts and renders the
//! handlers' Salvo responses byte-for-byte.

use honkbox_api_types::{JobReplayRequest, RecognizeRequest, SynthesizeRequest};
use salvo::http::StatusCode;
use salvo::prelude::*;
use serde::de::DeserializeOwned;

use crate::routes::audio_upload::AudioTranscribeQuery;
use crate::routes::job_records::RecordQuery;
use crate::routes::{
    API_BODY_LIMIT_BYTES, AUDIO_BODY_LIMIT_BYTES, apps, audio_upload, blender, command_plan,
    commands, embeddings, image_caption, image_ops_route, images_generate, job_records, job_replay,
    openscad, presets, rag, recognition, rerank, scene_spec, shader_validate, texture_postprocess,
    tokenize, video_i2v,
};
use crate::salvo_support::{config, path, query, respond};

/// Route table for this batch.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("/v1/transcribe").post(post_transcribe))
        .push(Router::with_path("/v1/synthesize").post(post_synthesize))
        .push(Router::with_path("/v1/rerank").post(post_rerank))
        .push(Router::with_path("/v1/rerank/").post(post_rerank_slash))
        .push(Router::with_path("/v1/embeddings").post(post_embeddings))
        .push(Router::with_path("/v1/tokenize").post(post_tokenize_endpoint))
        .push(Router::with_path("/v1/rag/ingest").post(post_rag_ingest))
        .push(Router::with_path("/v1/rag/query").post(post_rag_query))
        .push(Router::with_path("/v1/rag/eval").post(post_rag_eval))
        .push(Router::with_path("/v1/rag/indexes/{id}").get(get_rag_index))
        .push(Router::with_path("/v1/image-ops").post(image_ops_route::post_image_ops_endpoint))
        .push(
            Router::with_path("/v1/images/caption")
                .post(image_caption::post_image_caption_endpoint),
        )
        .push(Router::with_path("/v1/commands").post(commands::post_commands_endpoint))
        .push(Router::with_path("/v1/commands/plan").post(command_plan::post_command_plan_endpoint))
        .push(
            Router::with_path("/v1/images/generations")
                .post(images_generate::post_images_generations_endpoint),
        )
        .push(Router::with_path("/v1/jobs/blender").post(post_blender_job))
        .push(Router::with_path("/v1/jobs/comfyui").post(apps::post_comfyui_job))
        .push(Router::with_path("/v1/jobs/openscad").post(post_openscad_job))
        .push(Router::with_path("/v1/jobs/video-frames").post(post_video_frames))
        .push(Router::with_path("/v1/scene-specs/plan").post(post_scene_spec_plan))
        .push(Router::with_path("/v1/texture-postprocess").post(post_texture_postprocess))
        .push(Router::with_path("/v1/shader-validate").post(post_shader_validate))
        .push(Router::with_path("/v1/recognize").post(post_recognize))
        .push(Router::with_path("/v1/presets").get(get_presets))
        .push(Router::with_path("/v1/presets/{id}").get(get_preset))
        .push(Router::with_path("/v1/jobs/records").get(get_job_records))
        .push(Router::with_path("/v1/jobs/records/{id}").get(get_job_record))
        .push(Router::with_path("/v1/jobs/{id}/replay").post(post_job_replay))
}

/// Owned body bytes bounded to `limit`: salvo's 64 KiB default would
/// truncate uploads that the previous extractors accepted.
async fn raw_body(req: &mut Request, limit: usize) -> Result<Vec<u8>, salvo::http::ParseError> {
    req.payload_with_max_size(limit)
        .await
        .map(|payload| payload.to_vec())
}

/// The old 2 MiB JSON extractor ceiling.
const JSON_BODY_LIMIT_BYTES: usize = 2 * 1024 * 1024;

/// JSON body with the old 2 MiB extractor ceiling. `PayloadTooLarge` is
/// preserved so each route can answer the shared 413 envelope.
async fn json_body<T: DeserializeOwned>(req: &mut Request) -> Result<T, salvo::http::ParseError> {
    req.set_secure_max_size(JSON_BODY_LIMIT_BYTES);
    req.parse_json::<T>().await
}

/// Named 400 for failed salvo-side extraction, using the shared `OpenAI`
/// error envelope (same JSON shape as `/v1/downloads` and the
/// `/v1/chat/completions` family: `error.type`/`error.code`/`error.message`).
fn bad_request(res: &mut Response, error: StatusError) {
    let detail = error.detail.unwrap_or_default();
    respond(
        res,
        crate::routes::openai_error_response(StatusCode::BAD_REQUEST, detail, None),
    );
}

#[salvo::handler]
async fn post_transcribe(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let query = match query::<AudioTranscribeQuery>(req) {
        Ok(query) => query,
        Err(error) => return bad_request(res, error),
    };
    let body = match raw_body(req, AUDIO_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(AUDIO_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    let result =
        audio_upload::post_transcribe(config(depot), query, req.headers().clone(), body).await;
    respond(res, result);
}

#[salvo::handler]
async fn post_synthesize(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match json_body::<SynthesizeRequest>(req).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(JSON_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(
        res,
        audio_upload::post_synthesize(config(depot), body).await,
    );
}

#[salvo::handler]
async fn post_rerank(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(res, rerank::post_rerank(body).await);
}

#[salvo::handler]
async fn post_rerank_slash(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(res, rerank::post_rerank_slash(body).await);
}

#[salvo::handler]
async fn post_embeddings(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(res, embeddings::post_embeddings(config(depot), body).await);
}

#[salvo::handler]
async fn post_blender_job(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(
        res,
        blender::post_blender_job(config(depot), req.headers().clone(), body).await,
    );
}

#[salvo::handler]
async fn post_video_frames(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => match serde_json::from_slice::<honkbox_api_types::VideoFramesRequest>(&body) {
            Ok(request) => Ok(request),
            Err(error) => Err(error.to_string()),
        },
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(res, video_i2v::post_video_frames(config(depot), body).await);
}

#[salvo::handler]
async fn post_scene_spec_plan(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(
        res,
        scene_spec::post_scene_spec_plan(config(depot), body).await,
    );
}

#[salvo::handler]
async fn post_openscad_job(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(
        res,
        openscad::post_openscad_job(config(depot), req.headers().clone(), body).await,
    );
}

#[salvo::handler]
async fn post_texture_postprocess(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match json_body::<texture_postprocess::TexturePostprocessRequest>(req).await {
        Ok(body) => Ok(body),
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(JSON_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => Err(error.to_string()),
    };
    respond(
        res,
        texture_postprocess::post_texture_postprocess(config(depot), body).await,
    );
}

#[salvo::handler]
async fn post_shader_validate(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let body = match json_body::<shader_validate::ShaderValidateRequest>(req).await {
        Ok(body) => Ok(body),
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(JSON_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => Err(error.to_string()),
    };
    respond(res, shader_validate::post_shader_validate(body).await);
}

#[salvo::handler]
async fn post_recognize(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match json_body::<RecognizeRequest>(req).await {
        Ok(body) => Ok(body),
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(JSON_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => Err(error.to_string()),
    };
    respond(res, recognition::post_recognize(config(depot), body).await);
}

#[salvo::handler]
async fn get_presets(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    respond(res, presets::get_presets(config(depot)).await);
}

#[salvo::handler]
async fn get_preset(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return bad_request(res, error),
    };
    respond(res, presets::get_preset(config(depot), id).await);
}

#[salvo::handler]
async fn get_job_records(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let query = match query::<RecordQuery>(req) {
        Ok(query) => query,
        Err(error) => return bad_request(res, error),
    };
    respond(
        res,
        job_records::get_job_records(config(depot), query).await,
    );
}

#[salvo::handler]
async fn get_job_record(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return bad_request(res, error),
    };
    respond(res, job_records::get_job_record(config(depot), id).await);
}

#[salvo::handler]
async fn post_job_replay(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return bad_request(res, error),
    };
    let body = match json_body::<JobReplayRequest>(req).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(JSON_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(
        res,
        job_replay::post_job_replay(config(depot), id, body).await,
    );
}
#[salvo::handler]
async fn post_tokenize_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    respond(res, tokenize::post_tokenize(config(depot), body).await);
}

#[salvo::handler]
async fn post_rag_ingest(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    let config = config(depot).clone();
    let response = tokio::task::spawn_blocking(move || rag::post_ingest(&config, &body))
        .await
        .unwrap_or_else(|err| {
            crate::routes::openai_error_response(
                salvo::http::StatusCode::INTERNAL_SERVER_ERROR,
                format!("rag ingest worker failed: {err}"),
                Some("internal_error"),
            )
        });
    respond(res, response);
}

#[salvo::handler]
async fn post_rag_query(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    let config = config(depot).clone();
    let response = tokio::task::spawn_blocking(move || rag::post_query(&config, &body))
        .await
        .unwrap_or_else(|err| {
            crate::routes::openai_error_response(
                salvo::http::StatusCode::INTERNAL_SERVER_ERROR,
                format!("rag query worker failed: {err}"),
                Some("internal_error"),
            )
        });
    respond(res, response);
}

#[salvo::handler]
async fn post_rag_eval(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match raw_body(req, API_BODY_LIMIT_BYTES).await {
        Ok(body) => body,
        Err(salvo::http::ParseError::PayloadTooLarge) => {
            return respond(
                res,
                crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES),
            );
        }
        Err(error) => {
            return bad_request(res, StatusError::bad_request().detail(error.to_string()));
        }
    };
    let config = config(depot).clone();
    let response = tokio::task::spawn_blocking(move || rag::post_eval(&config, &body))
        .await
        .unwrap_or_else(|err| {
            crate::routes::openai_error_response(
                salvo::http::StatusCode::INTERNAL_SERVER_ERROR,
                format!("rag eval worker failed: {err}"),
                Some("internal_error"),
            )
        });
    respond(res, response);
}

#[salvo::handler]
async fn get_rag_index(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return bad_request(res, error),
    };
    respond(res, rag::get_index(&config(depot), id).await);
}
