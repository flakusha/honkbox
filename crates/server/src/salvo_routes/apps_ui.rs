//! Salvo wrappers for the managed apps / `ComfyUI` read surface, the UI
//! fallback and `/v1/capabilities`. Each wrapper extracts request parts with
//! `salvo_support` and calls a native handler that renders into the response.

use salvo::prelude::*;

use crate::routes::apps;

/// Routes owned by this batch; Salvo keeps `{id}` paths verbatim.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("/v1/apps").get(get_apps))
        .push(Router::with_path("/v1/apps/{id}").get(get_app))
        .push(Router::with_path("/v1/apps/{id}/start").post(post_app_start))
        .push(Router::with_path("/v1/apps/{id}/stop").post(post_app_stop))
        .push(Router::with_path("/comfyui/start").post(post_comfyui_start))
        .push(Router::with_path("/comfyui/status").get(get_comfyui_status))
        .push(Router::with_path("/comfyui/queue").get(get_comfyui_queue))
        .push(Router::with_path("/comfyui/history/{id}").get(get_comfyui_history))
        .push(Router::with_path("/comfyui/view").get(get_comfyui_view))
        .push(Router::with_path("/v1/capabilities").get(get_capabilities))
}

/// Static/UI fallback. Kept outside the API hoops.
pub fn fallback() -> impl Handler + Clone + 'static {
    #[salvo::handler]
    async fn ui_fallback(req: &mut Request, depot: &mut Depot, res: &mut Response) {
        *res =
            crate::routes::fallback(crate::salvo_support::config(depot), req.uri().clone()).await;
    }

    ui_fallback.arc()
}

#[salvo::handler]
async fn get_apps(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = apps::get_apps().await;
}

#[salvo::handler]
async fn get_app(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return res.render(error),
    };
    *res = apps::get_app(id).await;
}

#[salvo::handler]
async fn post_app_start(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return res.render(error),
    };
    *res = apps::post_app_start(req.headers().clone(), id).await;
}

#[salvo::handler]
async fn post_app_stop(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return res.render(error),
    };
    *res = apps::post_app_stop(req.headers().clone(), id).await;
}

#[salvo::handler]
async fn post_comfyui_start(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = apps::post_comfyui_start(req.headers().clone()).await;
}

#[salvo::handler]
async fn get_comfyui_status(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = apps::get_comfyui_status().await;
}

#[salvo::handler]
async fn get_comfyui_queue(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = apps::get_comfyui_queue().await;
}

#[salvo::handler]
async fn get_comfyui_history(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(error) => return res.render(error),
    };
    *res = apps::get_comfyui_history(id).await;
}

#[salvo::handler]
async fn get_comfyui_view(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let query = match crate::salvo_support::query::<apps::ViewQuery>(req) {
        Ok(query) => query,
        Err(error) => return res.render(error),
    };
    *res = apps::get_comfyui_view(query).await;
}

#[salvo::handler]
async fn get_capabilities(_req: &mut Request, depot: &mut Depot, res: &mut Response) {
    *res = crate::routes::capabilities::get_capabilities(crate::salvo_support::config(depot)).await;
}
