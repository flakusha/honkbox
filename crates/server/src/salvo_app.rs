//! The salvo router under construction. The API branch carries all hoops
//! (metrics → compression → auth) and the affixed config; the UI fallback
//! stays outside them: the bearer hoops apply only to the API branch.

use salvo::affix_state;
use salvo::prelude::*;
use std::sync::Arc;

use crate::routes::AppConfig;
use crate::{salvo_middleware, salvo_routes};

/// API namespaces keep their router-level 404; only other paths are UI.
fn is_ui_path(path: &str) -> bool {
    const API_ROOTS: [&str; 6] = ["/v1", "/api", "/comfyui", "/health", "/metrics", "/running"];
    !API_ROOTS.iter().any(|root| {
        path.strip_prefix(root)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    })
}

/// Build the full salvo router with the given shared config.
pub fn router(config: &Arc<AppConfig>) -> Router {
    let mut api = Router::new()
        .push(salvo_routes::apps_ui::router())
        .push(salvo_routes::blocks::router())
        .push(salvo_routes::generation::router())
        .push(salvo_routes::health_downloads::router())
        .push(salvo_routes::models_runtime::router())
        .push(salvo_routes::specials::router())
        .push(salvo_routes::tools_audio::router())
        .push(crate::routes::docs::router());
    for hoop in salvo_middleware::api_hoops(config.clone()) {
        api = api.hoop(hoop);
    }

    // Affix at the root: the catch-all UI branch is a sibling of `api` and
    // its handlers need the same config from the Depot.
    Router::new()
        .hoop(affix_state::inject(config.as_ref().clone()))
        .push(api)
        .push(
            Router::with_path("/{**rest}")
                .filter_fn(|req, _| is_ui_path(req.uri().path()))
                .goal(salvo_routes::apps_ui::fallback()),
        )
}
