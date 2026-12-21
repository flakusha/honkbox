//! Salvo endpoints for external tools, Fizgig jobs, asset packs, audio and OCR.
//!
//! Every handler in this batch is native Salvo: it fills the incoming
//! `Response` directly, so no framework bridge is involved.

use honkbox_api_types::SpeechRequest;
use salvo::http::ParseError;
use salvo::prelude::*;

use crate::catalog::asset_packs::FetchRequest;
use crate::routes::{
    OCR_INGEST_BODY_LIMIT_BYTES, TRAIN_BODY_LIMIT_BYTES, asset_packs, audio_speech, audio_voices,
    external_tools, fizgig, ocr_ingest, panorama,
};
use crate::salvo_support::{body_too_large, config, json, path, query};

/// Named 400 for failed salvo-side extraction, using the shared `OpenAI`
/// error envelope (same JSON shape as `/v1/downloads`: `error.type` /
/// `error.code` / `error.message`).
fn bad_request(res: &mut Response, error: StatusError) {
    let detail = error.detail.unwrap_or_default();
    *res = crate::routes::openai_error_response(StatusCode::BAD_REQUEST, detail, None);
}

/// Route table for this batch. Static paths precede `/{id}` so a POST to
/// `/v1/external-tools/reload` never falls through to the dynamic GET route.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("/v1/external-tools").get(get_external_tools))
        .push(Router::with_path("/v1/external-tools/reload").post(post_external_tools_reload))
        .push(Router::with_path("/v1/external-tools/{id}").get(get_external_tool))
        .push(Router::with_path("/v1/fizgig/train").post(post_fizgig_train))
        .push(Router::with_path("/v1/fizgig/jobs/{id}").get(get_fizgig_job))
        .push(Router::with_path("/v1/fizgig/jobs/{id}/cancel").post(cancel_fizgig_job))
        .push(Router::with_path("/v1/asset-packs/fetch").post(post_asset_pack_fetch))
        .push(Router::with_path("/v1/audio/speech").post(post_audio_speech))
        .push(Router::with_path("/v1/audio/voices").get(get_audio_voices))
        .push(Router::with_path("/v1/jobs/location-panorama").post(post_location_panorama))
        .push(Router::with_path("/v1/ocr/ingest").post(post_ocr_ingest))
}

#[salvo::handler]
async fn get_external_tools(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = external_tools::get_external_tools().await;
}

#[salvo::handler]
async fn post_external_tools_reload(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = external_tools::post_external_tools_reload().await;
}

#[salvo::handler]
async fn get_external_tool(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => {
            bad_request(res, err);
            return;
        }
    };
    let query = match query::<external_tools::ExternalToolQuery>(req) {
        Ok(query) => query,
        Err(err) => {
            bad_request(res, err);
            return;
        }
    };
    *res = external_tools::get_external_tool(id, query).await;
}

#[salvo::handler]
async fn post_fizgig_train(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    // The handler parses and validates JSON itself; hand it the raw bounded
    // bytes so its named 400 envelope stays in one place.
    let bytes = match req.payload_with_max_size(TRAIN_BODY_LIMIT_BYTES).await {
        Ok(bytes) => bytes.to_vec(),
        Err(ParseError::PayloadTooLarge) => {
            *res = body_too_large(TRAIN_BODY_LIMIT_BYTES);
            return;
        }
        Err(err) => {
            bad_request(res, StatusError::bad_request().detail(err.to_string()));
            return;
        }
    };
    *res = fizgig::post_fizgig_train(config(depot), bytes).await;
}

#[salvo::handler]
async fn get_fizgig_job(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => {
            bad_request(res, err);
            return;
        }
    };
    *res = fizgig::get_fizgig_job(id).await;
}

#[salvo::handler]
async fn cancel_fizgig_job(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => {
            bad_request(res, err);
            return;
        }
    };
    *res = fizgig::cancel_fizgig_job(id).await;
}

#[salvo::handler]
async fn post_asset_pack_fetch(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match json::<FetchRequest>(req).await {
        Ok(body) => body,
        Err(err) => {
            bad_request(res, err);
            return;
        }
    };
    *res = asset_packs::post_asset_pack_fetch(config(depot), body).await;
}

#[salvo::handler]
async fn post_audio_speech(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match json::<SpeechRequest>(req).await {
        Ok(body) => body,
        Err(err) => {
            bad_request(res, err);
            return;
        }
    };
    *res = audio_speech::post_audio_speech(config(depot), body).await;
}

#[salvo::handler]
async fn get_audio_voices(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = audio_voices::get_audio_voices(config(depot)).await;
}

#[salvo::handler]
async fn post_location_panorama(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = req
        .parse_json_with_max_size(64 * 1024)
        .await
        .map_err(|err| err.to_string());
    *res = panorama::post_location_panorama(config(depot), body).await;
}

#[salvo::handler]
async fn post_ocr_ingest(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    // OCR carries a data URI up to the shared 64 MiB ingest ceiling; the
    // handler owns the 16 MiB decoded-byte cap and its named 413.
    let body = req
        .parse_json_with_max_size(OCR_INGEST_BODY_LIMIT_BYTES)
        .await
        .map_err(|err| err.to_string());
    *res = ocr_ingest::post_ocr_ingest(config(depot), body).await;
}
