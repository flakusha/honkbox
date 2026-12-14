//! Salvo endpoints for health, version, `OpenAPI`, metrics, downloads, queue
//! and content URLs. Each wrapper extracts request parts with `salvo_support`
//! and calls a native handler that renders straight into a Salvo response.

use salvo::http::ParseError;
use salvo::prelude::*;

use crate::routes::DOWNLOAD_CONTROL_BODY_LIMIT_BYTES;
use crate::routes::content_urls::ContentUrlRequest;
use crate::salvo_support;

/// Bounded body: a download control request is a few hundred bytes; the
/// shared 1 MiB control limit leaves headroom for long URLs without
/// buffering a 64 MiB payload.
async fn raw_body(req: &mut Request) -> Result<Vec<u8>, ParseError> {
    req.payload_with_max_size(DOWNLOAD_CONTROL_BODY_LIMIT_BYTES)
        .await
        .map(|bytes| bytes.to_vec())
}

/// GET /health: content negotiation stays in the handler.
#[salvo::handler]
async fn health(req: &mut Request, res: &mut Response) {
    *res = crate::routes::health::health(req.headers().clone()).await;
}

/// GET /v1/openapi.json: same schema document as the API contract.
#[salvo::handler]
async fn openapi_json(res: &mut Response) {
    *res = crate::routes::health::openapi_json().await;
}

/// GET /metrics: Prometheus exposition from the shared metric sources.
#[salvo::handler]
async fn metrics(res: &mut Response) {
    *res = crate::routes::health::metrics_endpoint().await;
}

/// POST /v1/downloads.
#[salvo::handler]
async fn post_download(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let config = salvo_support::config(depot);
    let body = match raw_body(req).await {
        Ok(body) => body,
        Err(ParseError::PayloadTooLarge) => {
            *res = salvo_support::body_too_large(DOWNLOAD_CONTROL_BODY_LIMIT_BYTES);
            return Ok(());
        }
        Err(error) => return Err(StatusError::bad_request().detail(error.to_string())),
    };
    *res = crate::routes::downloads::post_download(config, body).await;
    Ok(())
}

/// GET /v1/downloads.
#[salvo::handler]
async fn list_downloads(depot: &mut Depot, res: &mut Response) {
    let config = salvo_support::config(depot);
    *res = crate::routes::downloads::list_downloads(config).await;
}

/// GET /v1/downloads/{id}.
#[salvo::handler]
async fn get_download(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let id = salvo_support::path::<String>(req, "id")?;
    let config = salvo_support::config(depot);
    *res = crate::routes::downloads::get_download(config, id).await;
    Ok(())
}

/// DELETE /v1/downloads/{id}.
#[salvo::handler]
async fn delete_download(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let id = salvo_support::path::<String>(req, "id")?;
    let config = salvo_support::config(depot);
    *res = crate::routes::downloads::delete_download(config, id).await;
    Ok(())
}

/// POST /v1/downloads/verify: re-hash one managed file (FEAT-downloads-
/// verify-verb). Registered BEFORE the `{id}` catch-all so the static
/// segment always wins.
#[salvo::handler]
async fn post_download_verify(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) -> Result<(), StatusError> {
    let config = salvo_support::config(depot);
    let body = match raw_body(req).await {
        Ok(body) => body,
        Err(ParseError::PayloadTooLarge) => {
            *res = salvo_support::body_too_large(DOWNLOAD_CONTROL_BODY_LIMIT_BYTES);
            return Ok(());
        }
        Err(error) => return Err(StatusError::bad_request().detail(error.to_string())),
    };
    *res = crate::routes::downloads::post_download_verify(config, body).await;
    Ok(())
}

/// GET /v1/status/warnings: same bounded document as the API contract.
#[salvo::handler]
async fn status_warnings(res: &mut Response) {
    *res = crate::routes::status::get_status_warnings().await;
}

/// GET /v1/queue.
#[salvo::handler]
async fn get_queue(res: &mut Response) {
    *res = crate::routes::queue::get_queue().await;
}

/// POST /v1/content-urls.
#[salvo::handler]
async fn post_content_urls(req: &mut Request, res: &mut Response) -> Result<(), StatusError> {
    let request = salvo_support::json::<ContentUrlRequest>(req).await?;
    *res = crate::routes::content_urls::post_content_urls(request).await;
    Ok(())
}

/// All routes owned by this batch.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("health").get(health))
        .push(Router::with_path("api/version").get(crate::salvo_version::get_version))
        .push(Router::with_path("v1/openapi.json").get(openapi_json))
        .push(Router::with_path("metrics").get(metrics))
        .push(
            Router::with_path("v1/downloads")
                .get(list_downloads)
                .post(post_download),
        )
        .push(Router::with_path("v1/downloads/verify").post(post_download_verify))
        .push(
            Router::with_path("v1/downloads/{id}")
                .get(get_download)
                .delete(delete_download),
        )
        .push(Router::with_path("v1/queue").get(get_queue))
        .push(Router::with_path("v1/status/warnings").get(status_warnings))
        .push(Router::with_path("v1/content-urls").post(post_content_urls))
}
