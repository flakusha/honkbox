//! Native Salvo routes for the read-only command-block registry. The
//! handlers fill the incoming `Response` directly, like every other route.

use salvo::prelude::*;

use crate::routes::blocks;

/// Route table: static catalog paths precede dynamic id paths.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("/v1/blocks").get(get_blocks))
        .push(Router::with_path("/v1/scenarios").get(get_scenarios))
        .push(Router::with_path("/v1/blocks/{id}").get(get_block))
        .push(Router::with_path("/v1/blocks/{id}/{version}").get(get_block_version))
        .push(Router::with_path("/v1/scenarios/{id}/{version}").get(get_scenario_version))
}

#[salvo::handler]
async fn get_blocks(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = blocks::get_blocks().await;
}

#[salvo::handler]
async fn get_block(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => {
            res.render(err);
            return;
        }
    };
    *res = blocks::get_block(id).await;
}

#[salvo::handler]
async fn get_block_version(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => {
            res.render(err);
            return;
        }
    };
    let version = match crate::salvo_support::path::<String>(req, "version") {
        Ok(version) => version,
        Err(err) => {
            res.render(err);
            return;
        }
    };
    *res = blocks::get_block_version(id, version).await;
}

#[salvo::handler]
async fn get_scenarios(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    *res = blocks::get_scenarios().await;
}

#[salvo::handler]
async fn get_scenario_version(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match crate::salvo_support::path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => {
            res.render(err);
            return;
        }
    };
    let version = match crate::salvo_support::path::<String>(req, "version") {
        Ok(version) => version,
        Err(err) => {
            res.render(err);
            return;
        }
    };
    *res = blocks::get_scenario_version(id, version).await;
}
