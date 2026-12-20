//! Salvo endpoints for the model catalog, residency controls and mesh reroute.
//!
//! Wrappers extract request parts with `salvo_support` and call native
//! handlers that render straight into a Salvo response. The mesh state is
//! affixed once to its route so cooldowns persist across requests.

use std::sync::Arc;

use salvo::affix_state;
use salvo::http::ParseError;
use salvo::prelude::*;

use crate::routes::API_BODY_LIMIT_BYTES;
use crate::salvo_support::{config, path};

/// GET /v1/models
#[salvo::handler]
async fn get_models_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::models::get_models(config(depot)).await;
}

/// GET /v1/models/fit: whole-catalog hardware-fit report.
#[salvo::handler]
async fn get_models_fit_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::model_fit::get_models_fit(config(depot)).await;
}

/// GET /v1/models/{slug}/fit: one model's hardware-fit report.
#[salvo::handler]
async fn get_model_fit_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let model = match path::<String>(req, "slug") {
        Ok(model) => model,
        Err(error) => return res.render(error),
    };
    *res = crate::routes::model_fit::get_model_fit(config(depot), model).await;
}

/// GET /v1/catalog
#[salvo::handler]
async fn get_catalog_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::models::get_catalog(config(depot)).await;
}

/// POST /v1/models/refresh
#[salvo::handler]
async fn refresh_models_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::models::refresh_models(config(depot)).await;
}

/// POST /v1/models/import: admin-gated local-path import into the managed
/// root (FEAT-models-local-path-import).
#[salvo::handler]
async fn post_model_import_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let body = match req
        .payload_with_max_size(crate::routes::model_import::IMPORT_BODY_CAP)
        .await
    {
        Ok(payload) => payload.to_vec(),
        Err(ParseError::PayloadTooLarge) => {
            *res =
                crate::salvo_support::body_too_large(crate::routes::model_import::IMPORT_BODY_CAP);
            return;
        }
        Err(_) => {
            res.status_code(salvo::http::StatusCode::BAD_REQUEST);
            res.render("request body missing or too large");
            return;
        }
    };
    *res = crate::routes::model_import::post_model_import(config(depot), body).await;
}

/// POST /v1/shared-library/export: admin-gated shared-library export.
#[salvo::handler]
async fn post_shared_library_export_endpoint(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) {
    let body = match req
        .payload_with_max_size(crate::routes::shared_library::EXPORT_BODY_CAP)
        .await
    {
        Ok(payload) => payload.to_vec(),
        Err(ParseError::PayloadTooLarge) => {
            *res = crate::salvo_support::body_too_large(
                crate::routes::shared_library::EXPORT_BODY_CAP,
            );
            return;
        }
        Err(_) => {
            res.status_code(salvo::http::StatusCode::BAD_REQUEST);
            res.render("request body missing or too large");
            return;
        }
    };
    *res = crate::routes::shared_library::post_shared_library_export(config(depot), body).await;
}

/// POST /v1/catalog/provenance/refresh: admin-gated bounded metadata refresh.
#[salvo::handler]
async fn refresh_provenance_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::provenance_refresh::refresh_provenance_route(config(depot), req).await;
}

/// POST /v1/models/{slug}/unload
/// GET /v1/model-catalog/search: read-only remote catalog search (HF).
#[salvo::handler]
async fn model_catalog_search_endpoint(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::model_catalog_search::get_model_catalog_search(req.uri().query()).await;
}

/// GET /v1/model-catalog/{source}/{id}: one remote model, normalized.
#[salvo::handler]
async fn model_catalog_detail_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let (source, id) = match (path::<String>(req, "source"), path::<String>(req, "id")) {
        (Ok(source), Ok(id)) => (source, id),
        (Err(error), _) | (_, Err(error)) => return res.render(error),
    };
    let _ = config(depot);
    *res = crate::routes::model_catalog_search::get_remote_catalog_model(&source, &id).await;
}
#[salvo::handler]
async fn model_unload_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let model = match path::<String>(req, "slug") {
        Ok(model) => model,
        Err(error) => return res.render(error),
    };
    *res = crate::routes::models::post_model_unload(config(depot), model).await;
}

/// DELETE /v1/models/{slug}
#[salvo::handler]
async fn delete_model_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let model = match path::<String>(req, "slug") {
        Ok(model) => model,
        Err(error) => return res.render(error),
    };
    *res = crate::routes::models::delete_model(config(depot), model).await;
}

/// GET /v1/memory
#[salvo::handler]
async fn get_memory_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::runtime::get_memory(config(depot)).await;
}

/// GET /running
#[salvo::handler]
async fn get_running_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::runtime::get_running(config(depot)).await;
}

/// POST /api/models/unload
#[salvo::handler]
async fn unload_all_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::runtime::post_unload_all(config(depot)).await;
}

/// POST /api/models/unload/{model}
#[salvo::handler]
async fn unload_one_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let model = match path::<String>(req, "model") {
        Ok(model) => model,
        Err(error) => return res.render(error),
    };
    *res = crate::routes::runtime::post_unload_one(config(depot), model).await;
}

/// POST /v1/mesh/reroute: pass the Salvo request parts straight to the native
/// handler; its streamed response is written back byte for byte.
#[salvo::handler]
#[allow(clippy::single_match_else)] // named mesh error path is intentionally verbose
async fn mesh_reroute_endpoint(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let state = depot
        .get_typed::<Arc<crate::routes::mesh::RerouteState>>()
        .expect("RerouteState must be affixed to the mesh route")
        .clone();
    // Mirror the handler's own body ceiling instead of salvo's 64 KiB default;
    // a read failure becomes the same named error the handler uses.
    let body = match req.payload_with_max_size(API_BODY_LIMIT_BYTES).await {
        Ok(payload) => payload.clone(),
        Err(ParseError::PayloadTooLarge) => {
            crate::config::mesh::record_mesh_metric(crate::config::mesh::MeshMetricKind::Rejected);
            *res = crate::salvo_support::body_too_large(API_BODY_LIMIT_BYTES);
            return;
        }
        Err(_) => {
            let err = crate::config::mesh::MeshError::InvalidBody;
            crate::config::mesh::record_mesh_metric(crate::config::mesh::MeshMetricKind::Rejected);
            *res = crate::routes::openai_error_response(
                err.response_status(),
                err.to_string(),
                Some(err.code()),
            );
            return;
        }
    };
    *res = crate::routes::mesh::post_mesh_reroute(
        state,
        req.method().clone(),
        req.uri().clone(),
        req.headers().clone(),
        body,
    )
    .await;
}

/// GET /mesh/v1/models: read-only inbound provider manifest derived from the
/// live catalog and the capability document (advisory snapshot, never a
/// reservation or scheduling hint).
#[salvo::handler]
#[allow(clippy::unused_async_trait_impl)] // the manifest handler does no async work
async fn mesh_models_endpoint(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let config = config(depot);
    let capabilities = crate::routes::capabilities::capabilities_document(&config);
    res.render(Json(crate::routes::mesh::provider_manifest(
        &config.catalog_snapshot(),
        &capabilities.queue.kinds,
        crate::routes::capabilities::ADMITTING_ROUTES,
    )));
}

/// Route table; Salvo keeps `{param}` paths verbatim.
pub fn router() -> Router {
    let mesh_state = Arc::new(
        crate::routes::mesh::RerouteState::new(crate::routes::mesh::runtime_mesh_config())
            .expect("mesh proxy client builds"),
    );

    Router::new()
        .push(Router::with_path("/v1/models").get(get_models_endpoint))
        .push(Router::with_path("/v1/models/fit").get(get_models_fit_endpoint))
        .push(Router::with_path("/v1/models/{slug}/fit").get(get_model_fit_endpoint))
        .push(Router::with_path("/v1/catalog").get(get_catalog_endpoint))
        .push(Router::with_path("/v1/models/refresh").post(refresh_models_endpoint))
        .push(Router::with_path("/v1/models/import").post(post_model_import_endpoint))
        .push(
            Router::with_path("/v1/shared-library/export")
                .post(post_shared_library_export_endpoint),
        )
        .push(Router::with_path("/v1/catalog/provenance/refresh").post(refresh_provenance_endpoint))
        .push(Router::with_path("/v1/models/{slug}/unload").post(model_unload_endpoint))
        .push(Router::with_path("/v1/models/{slug}").delete(delete_model_endpoint))
        .push(Router::with_path("/v1/memory").get(get_memory_endpoint))
        .push(Router::with_path("/running").get(get_running_endpoint))
        .push(Router::with_path("/api/models/unload").post(unload_all_endpoint))
        .push(Router::with_path("/api/models/unload/{model}").post(unload_one_endpoint))
        .push(Router::with_path("/v1/model-catalog/search").get(model_catalog_search_endpoint))
        .push(
            Router::with_path("/v1/model-catalog/{source}/{**id}")
                .get(model_catalog_detail_endpoint),
        )
        .push(
            Router::with_path("/v1/mesh/reroute")
                .hoop(affix_state::inject(mesh_state))
                .post(mesh_reroute_endpoint),
        )
        .push(Router::with_path("/mesh/v1/models").get(mesh_models_endpoint))
}
