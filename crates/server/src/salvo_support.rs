//! Small bridge for native Salvo endpoints.
//!
//! Helpers return framework-neutral values or a ready Salvo `Response`; this
//! module extracts request data and copies responses byte for byte.
//! `AppConfig` is injected once per request via `Router::affix_state()`.

use salvo::prelude::*;
use serde::de::DeserializeOwned;

use crate::routes::AppConfig;

/// The config affixed to the API router. Panics only on a wiring bug.
/// Returns an owned `AppConfig` clone for handler use.
pub fn config(depot: &Depot) -> AppConfig {
    depot
        .get_typed::<AppConfig>()
        .expect("AppConfig must be affixed to the salvo router")
        .clone()
}

/// Copy a helper-produced response into the endpoint response, byte for byte.
pub fn respond(res: &mut Response, value: Response) {
    *res = value;
}

/// The shared response for an over-limit request body: 413 in the `OpenAI`
/// error envelope (`payload_too_large`), matching the command-plan
/// endpoint's precedent so every bounded surface answers the same shape.
pub fn body_too_large(limit: usize) -> Response {
    crate::routes::openai_error_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        format!("request body exceeds {limit} bytes"),
        Some("payload_too_large"),
    )
}

/// JSON request body; malformed JSON is a 400.
pub async fn json<T: DeserializeOwned>(req: &mut Request) -> Result<T, StatusError> {
    req.parse_json::<T>()
        .await
        .map_err(|error| StatusError::bad_request().detail(error.to_string()))
}

/// Query struct; malformed parameters are a 400.
pub fn query<T: DeserializeOwned>(req: &mut Request) -> Result<T, StatusError> {
    req.parse_queries::<T>()
        .map_err(|error| StatusError::bad_request().detail(error.to_string()))
}

/// Path parameter with a named 400 when absent or of the wrong type.
pub fn path<T>(req: &Request, name: &str) -> Result<T, StatusError>
where
    for<'de> T: salvo::serde::Deserialize<'de>,
{
    req.param::<T>(name).ok_or_else(|| {
        StatusError::bad_request().detail(format!("missing path parameter `{name}`"))
    })
}
