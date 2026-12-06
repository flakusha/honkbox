//! Typed `ComfyUI` workflow execution seam and job-upstream mapping.
use super::super::AppConfig;
use super::super::openai_constraints::json_response;
#[allow(clippy::wildcard_imports)] // split facade shares the parent route imports
use super::*;
use crate::jobs::determinism::sha256_hex;
use honkbox_api_types::BlenderJobAccepted;
use std::collections::BTreeSet;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyWorkflowRequest {
    template_id: String,
    template_version: String,
    #[serde(default)]
    template_sha256: Option<String>,
    slots: BTreeMap<String, ComfySlotValue>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfySlotValue {
    kind: String,
    value: serde_json::Value,
}

fn is_lower_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Everything the execution seam needs, injected so protocol tests can
/// use a local registry, a local artifact store and a fake upstream.
pub(crate) struct ComfyWorkflowDeps<'a> {
    pub config: &'a AppConfig,
    pub registry: &'a crate::jobs_registry::Registry,
    pub artifacts: &'a crate::artifacts::Registry,
    pub client: &'a reqwest::Client,
    pub upstream: String,
}

fn comfy_bad_request(message: String) -> Response {
    text_response(StatusCode::BAD_REQUEST, message)
}

fn class_unavailable(class: &str) -> Response {
    named_501("comfyui", &format!("class_type {class} unavailable"))
}

fn comfy_accepted(job_id: &str, status: &str, bundle: Option<String>) -> Response {
    let body = BlenderJobAccepted {
        job_id: job_id.to_owned(),
        status: status.to_owned(),
        bundle,
    };
    super::super::chat_prep::with_job_id(json_response(StatusCode::ACCEPTED, body), job_id)
}

/// Deterministic UUID-shaped id from a fresh ULID seed (no `uuid` v4 dep).
fn comfy_uuid(seed: &str) -> String {
    let digest = sha256_hex(seed.as_bytes());
    format!(
        "{}-{}-4{}-8{}-{}",
        &digest[0..8],
        &digest[8..12],
        &digest[13..16],
        &digest[17..20],
        &digest[20..32]
    )
}

/// A request applied to its template: the graph to submit, the artifacts to
/// upload as `(node, input, sha256, extension)` and the typed parameters.
struct AppliedSlots {
    graph: serde_json::Value,
    uploads: Vec<(String, String, String, String)>,
    parameters: BTreeMap<String, serde_json::Value>,
}

#[allow(clippy::result_large_err)] // Salvo response forwarded verbatim
#[allow(clippy::too_many_lines)] // one typed slot applier
fn apply_comfy_slots(
    request: &ComfyWorkflowRequest,
    template: &WorkflowTemplate,
    artifacts: &crate::artifacts::Registry,
    active: &[(String, String)],
) -> Result<AppliedSlots, Response> {
    if request.slots.len() > template.slots.len() || request.slots.len() > COMFY_MAX_SLOTS {
        return Err(text_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "too many slots".to_owned(),
        ));
    }
    let mut graph = template.graph.clone();
    let mut uploads = Vec::new();
    let mut parameters = BTreeMap::new();
    for (name, supplied) in &request.slots {
        let slot = template
            .slots
            .get(name)
            .ok_or_else(|| comfy_bad_request(format!("unknown slot {name}")))?;
        if supplied.kind != slot.kind {
            return Err(comfy_bad_request(format!(
                "slot {name} expects {}",
                slot.kind
            )));
        }
        let expects = |what: &str| comfy_bad_request(format!("slot {name} expects {what}"));
        let uploaded = matches!(slot.kind, "artifact" | "artifact_name");
        let value = match slot.kind {
            "text" => serde_json::json!(supplied.value.as_str().ok_or_else(|| expects("text"))?),
            "u64" => serde_json::json!(supplied.value.as_u64().ok_or_else(|| expects("u64"))?),
            "i64" => {
                let number = supplied.value.as_i64().ok_or_else(|| expects("i64"))?;
                if slot.min.is_some_and(|min| number < min)
                    || slot.max.is_some_and(|max| number > max)
                {
                    return Err(comfy_bad_request(format!("slot {name} outside its bounds")));
                }
                serde_json::json!(number)
            }
            "bool" => serde_json::json!(supplied.value.as_bool().ok_or_else(|| expects("bool"))?),
            "enum" => serde_json::json!(
                supplied
                    .value
                    .as_str()
                    .filter(|value| slot.choices.iter().any(|choice| choice == *value))
                    .ok_or_else(|| {
                        comfy_bad_request(format!("slot {name} rejects value {}", supplied.value))
                    })?
            ),
            "artifact" | "artifact_name" => {
                let sha = supplied
                    .value
                    .get("sha256")
                    .and_then(serde_json::Value::as_str)
                    .filter(|value| is_lower_hex64(value))
                    .ok_or_else(|| comfy_bad_request(format!("slot {name} expects a sha256")))?;
                if artifacts.stored_blob(sha).is_none() {
                    return Err(text_response(
                        StatusCode::NOT_FOUND,
                        format!("unknown artifact {sha}"),
                    ));
                }
                // An image slot feeds `LoadImage` (a list); a named slot
                // takes the uploaded file's name and is written after upload.
                let (node, input) = slot
                    .target
                    .as_ref()
                    .ok_or_else(|| comfy_bad_request(format!("slot {name} has no graph input")))?;
                let list = slot.kind == "artifact";
                uploads.push((
                    node.clone(),
                    input.clone(),
                    sha.to_owned(),
                    if list {
                        "png".to_owned()
                    } else {
                        slot.ext.clone().unwrap_or_default()
                    },
                ));
                if list {
                    serde_json::json!([])
                } else {
                    serde_json::Value::Null
                }
            }
            _ => {
                return Err(comfy_bad_request(format!(
                    "unsupported slot kind {}",
                    slot.kind
                )));
            }
        };
        if !uploaded {
            parameters.insert(name.clone(), value.clone());
        }
        if let Some((node, input)) = &slot.target {
            let inputs = graph
                .get_mut(node.as_str())
                .and_then(|node| node.get_mut("inputs"))
                .ok_or_else(|| comfy_bad_request(format!("slot {name} target absent")))?;
            inputs[input.as_str()] = value;
        }
    }
    for (name, slot) in &template.slots {
        if slot.required && !request.slots.contains_key(name) {
            return Err(comfy_bad_request(format!("missing required slot {name}")));
        }
    }
    // The active modes rewire their inputs, and only what the declared
    // outputs reach is submitted: a disabled branch leaves the graph.
    super::workflow_video::bind(&mut graph, &template.bindings, active);
    let roots = template.outputs.iter().map(|output| output.node.clone());
    let kept = super::workflow_video::reachable(&graph, roots);
    super::workflow_video::prune(&mut graph, &kept);
    Ok(AppliedSlots {
        graph,
        uploads,
        parameters,
    })
}

async fn cancel_comfy_upstream(client: &reqwest::Client, base: &str, prompt_id: &str) {
    let _ = client
        .post(format!("{base}/queue"))
        .json(&serde_json::json!({ "delete": [prompt_id] }))
        .send()
        .await;
    let _ = client
        .post(format!("{base}/interrupt"))
        .json(&serde_json::json!({ "prompt_id": prompt_id }))
        .send()
        .await;
}

#[allow(clippy::result_large_err)] // Salvo response forwarded verbatim
async fn upload_comfy_artifact(
    client: &reqwest::Client,
    base: &str,
    sha: &str,
    path: &Path,
    ext: &str,
) -> Result<String, Response> {
    let bytes = tokio::fs::read(path).await.map_err(|_| {
        text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui artifact read failed".to_owned(),
        )
    })?;
    if bytes.len() as u64 > COMFY_VIEW_MAX_BYTES as u64 {
        return Err(text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui upload too large".to_owned(),
        ));
    }
    let tag = sha256_hex(sha.as_bytes());
    let boundary = format!("honkbox{}", &tag[..16]);
    let filename = format!("comfy_{}.{ext}", &sha[..16]);
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
    ).into_bytes();
    body.extend_from_slice(&bytes);
    body.extend_from_slice(format!(
        "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"type\"\r\n\r\ninput\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\n\r\n--{boundary}--\r\n"
    ).as_bytes());
    let response = client
        .post(format!("{base}/upload/image"))
        .header(
            "content-type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(body)
        .send()
        .await
        .map_err(|_| upstream_unreachable())?;
    if response.status() != reqwest::StatusCode::OK {
        return Err(upstream_error());
    }
    let value: serde_json::Value = response.json().await.map_err(|_| upstream_error())?;
    let name = value
        .get("name")
        .and_then(serde_json::Value::as_str)
        .filter(|name| *name == filename)
        .ok_or_else(upstream_error)?
        .to_owned();
    Ok(name)
}

#[allow(clippy::result_large_err)]
async fn get_comfy_json(
    client: &reqwest::Client,
    url: reqwest::Url,
) -> Result<serde_json::Value, Response> {
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|_| upstream_unreachable())?;
    if response.status() != reqwest::StatusCode::OK {
        return Err(upstream_error());
    }
    let bytes = response.bytes().await.map_err(|_| upstream_unreachable())?;
    if bytes.len() > COMFY_REPLY_MAX_BYTES {
        return Err(text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui reply too large".to_owned(),
        ));
    }
    serde_json::from_slice(&bytes).map_err(|_| upstream_error())
}

#[allow(clippy::result_large_err)]
async fn get_comfy_view(client: &reqwest::Client, url: reqwest::Url) -> Result<Vec<u8>, Response> {
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|_| upstream_unreachable())?;
    if response.status() != reqwest::StatusCode::OK {
        return Err(upstream_error());
    }
    let bytes = response.bytes().await.map_err(|_| upstream_unreachable())?;
    if bytes.len() > COMFY_VIEW_MAX_BYTES {
        return Err(text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui output too large".to_owned(),
        ));
    }
    Ok(bytes.to_vec())
}

/// Bounded targeted catalog read. `{}` is honest absence (501); a wrong
/// shape/type or non-200 is a faulty catalog (502). Only visibility crosses
/// this boundary — no pack version, ref, digest, approval or provenance.
#[allow(clippy::result_large_err)]
async fn object_info_visible(
    client: &reqwest::Client,
    base: &str,
    class: &str,
) -> Result<(), Response> {
    let mut url = reqwest::Url::parse(&format!("{base}/")).map_err(|_| comfy_unavailable())?;
    {
        let mut segments = url.path_segments_mut().map_err(|()| comfy_unavailable())?;
        segments.pop_if_empty().push("object_info").push(class);
    }
    let response = client
        .get(url)
        .timeout(Duration::from_secs(COMFY_PREFLIGHT_TIMEOUT_SECS))
        .send()
        .await
        .map_err(|_| upstream_unreachable())?;
    if response.status() != reqwest::StatusCode::OK {
        return Err(upstream_error());
    }
    let bytes = response.bytes().await.map_err(|_| upstream_error())?;
    if bytes.len() > COMFY_REPLY_MAX_BYTES {
        return Err(text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui catalog reply too large".to_owned(),
        ));
    }
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| upstream_error())?;
    let Some(catalog) = value.as_object() else {
        return Err(upstream_error());
    };
    if catalog.is_empty() {
        return Err(class_unavailable(class));
    }
    // A targeted lookup must return exactly the requested key with an object
    // spec; anything else is a faulty catalog, not an absent class.
    if catalog.len() != 1 || !catalog.get(class).is_some_and(serde_json::Value::is_object) {
        return Err(upstream_error());
    }
    Ok(())
}

#[allow(clippy::result_large_err)]
async fn preflight_classes(
    client: &reqwest::Client,
    base: &str,
    required: &BTreeSet<String>,
) -> Result<(), Response> {
    for class in required {
        object_info_visible(client, base, class).await?;
    }
    Ok(())
}

/// Template load on the blocking pool: the first pin of a template streams
/// its whole weight files through SHA-256.
async fn load_templates(config: &AppConfig) -> Result<Arc<WorkflowTemplates>, TemplateError> {
    let data_dir = config.data_dir.clone();
    let roots = config.roots.clone();
    tokio::task::spawn_blocking(move || WorkflowTemplates::load(data_dir.as_deref(), &roots))
        .await
        .unwrap_or(Err(TemplateError::Invalid("template load failed")))
}

/// The typed execution seam. Every rejection before registration leaves no
/// job, no bundle and no `/prompt` call; every failure after registration is
/// an honest terminal job state (the guard drops on every return path).
#[allow(clippy::result_large_err)]
#[allow(clippy::too_many_lines)] // one linear typed execution seam
pub(crate) async fn run_comfy_workflow(deps: &ComfyWorkflowDeps<'_>, body: &[u8]) -> Response {
    if body.len() > COMFY_REQUEST_MAX_BYTES {
        return text_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "comfyui request too large".to_owned(),
        );
    }
    let templates = match load_templates(deps.config).await {
        Ok(templates) => templates,
        Err(error) => return text_response(StatusCode::INTERNAL_SERVER_ERROR, error.message()),
    };
    let request: ComfyWorkflowRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(_) => return comfy_bad_request("invalid comfyui request".to_owned()),
    };
    let Some(template) = templates.get(&request.template_id, &request.template_version) else {
        return text_response(
            StatusCode::NOT_FOUND,
            format!(
                "unknown template {}:{}",
                request.template_id, request.template_version
            ),
        );
    };
    if let Some(sha) = &request.template_sha256
        && (!is_lower_hex64(sha) || sha != &template.graph_sha256)
    {
        return text_response(StatusCode::CONFLICT, "template digest mismatch".to_owned());
    }
    if let Some(weight) = &template.placeholder {
        return text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            TemplateError::PlaceholderWeight {
                node: weight.node.clone(),
                input: weight.input.clone(),
                name: weight.name.clone(),
            }
            .message(),
        );
    }
    if deps.upstream.is_empty() {
        return comfy_unavailable();
    }
    let base = deps.upstream.trim_end_matches('/').to_owned();
    let supplied = request
        .slots
        .iter()
        .map(|(name, value)| (name.clone(), (value.kind.clone(), value.value.clone())))
        .collect();
    let active = match super::workflow_video::active(&supplied, template) {
        Ok(active) => active,
        Err(message) => return comfy_bad_request(message),
    };
    let applied = match apply_comfy_slots(&request, template, deps.artifacts, &active) {
        Ok(applied) => applied,
        Err(response) => return response,
    };
    let required = super::workflow_video::required_for(template, &active);
    if let Err(response) = preflight_classes(deps.client, &base, &required).await {
        return response;
    }
    let parameters = applied.parameters;
    let mut graph = applied.graph;
    let artifacts_to_upload = applied.uploads;
    let (_lease, guard) = match crate::routes::chat_prep::admit_then_register(
        deps.registry,
        admission::acquire(honkbox_residency::ResourceKind::Cpu).await,
        crate::jobs_registry::JobKind::ComfyUiWorkflow,
        Some(format!(
            "{}:{}",
            request.template_id, request.template_version
        )),
        true,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return text_response(status, message),
    };
    let job_id = guard.id().to_owned();
    let seed = format!("{}:{}", job_id, ulid::Ulid::new());
    let prompt_id = comfy_uuid(&format!("prompt:{seed}"));
    let client_id = comfy_uuid(&format!("client:{seed}"));
    if guard.token().is_cancelled() {
        return comfy_accepted(&job_id, "cancelled", None);
    }
    deps.registry.emit_progress(&job_id, 1, 3);
    for (node, input, sha, ext) in &artifacts_to_upload {
        if guard.token().is_cancelled() {
            cancel_comfy_upstream(deps.client, &base, &prompt_id).await;
            return comfy_accepted(&job_id, "cancelled", None);
        }
        let Some((path, _)) = deps.artifacts.stored_blob(sha) else {
            return text_response(StatusCode::NOT_FOUND, "artifact lost".to_owned());
        };
        let name = match upload_comfy_artifact(deps.client, &base, sha, &path, ext).await {
            Ok(name) => name,
            Err(response) => return response,
        };
        if let Some(inputs) = graph
            .get_mut(node.as_str())
            .and_then(|node| node.get_mut("inputs"))
        {
            inputs[input.as_str()] = if ext == "png" {
                serde_json::json!([name])
            } else {
                serde_json::json!(name)
            };
        }
    }
    if guard.token().is_cancelled() {
        cancel_comfy_upstream(deps.client, &base, &prompt_id).await;
        return comfy_accepted(&job_id, "cancelled", None);
    }
    let submitted = serde_json::json!({
        "prompt": graph,
        "prompt_id": prompt_id,
        "client_id": client_id,
    });
    let Ok(submit_bytes) = serde_json::to_vec(&submitted) else {
        return text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "graph serialization failed".to_owned(),
        );
    };
    if submit_bytes.len() > COMFY_GRAPH_MAX_BYTES {
        return text_response(StatusCode::PAYLOAD_TOO_LARGE, "graph too large".to_owned());
    }
    let Ok(response) = deps
        .client
        .post(format!("{base}/prompt"))
        .json(&submitted)
        .send()
        .await
    else {
        return upstream_unreachable();
    };
    if response.status() != reqwest::StatusCode::OK {
        return upstream_error();
    }
    deps.registry.emit_progress(&job_id, 2, 3);
    if guard.token().is_cancelled() {
        cancel_comfy_upstream(deps.client, &base, &prompt_id).await;
        return comfy_accepted(&job_id, "cancelled", None);
    }
    let Ok(url) = reqwest::Url::parse(&format!("{base}/history/{prompt_id}")) else {
        return comfy_unavailable();
    };
    let history = match get_comfy_json(deps.client, url.clone()).await {
        Ok(history) => history,
        Err(response) => return response,
    };
    let Some(entry) = history.get(&prompt_id) else {
        return text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui execution not known".to_owned(),
        );
    };
    let status = entry.get("status");
    let terminal = status
        .and_then(|s| s.get("status_str"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|value| matches!(value, "success" | "completed"))
        || status
            .and_then(|s| s.get("completed"))
            .and_then(serde_json::Value::as_bool)
            == Some(true);
    if !terminal {
        return text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui execution failed".to_owned(),
        );
    }
    let Some(outputs) = entry.get("outputs").and_then(serde_json::Value::as_object) else {
        return text_response(StatusCode::BAD_GATEWAY, "comfyui outputs absent".to_owned());
    };
    let bundle_id = ulid::Ulid::new().to_string();
    let bundle_dir = deps
        .config
        .data_dir
        .as_ref()
        .map(|root| root.join("jobs").join(&bundle_id));
    let mut manifest_rows = Vec::new();
    let mut downloaded = Vec::new();
    let mut total: u64 = 0;
    for output in &template.outputs {
        let Some(items) = outputs
            .get(&output.node)
            .and_then(|node| node.get(&output.media_key))
            .and_then(serde_json::Value::as_array)
        else {
            return text_response(StatusCode::BAD_GATEWAY, "declared output absent".to_owned());
        };
        if items.len() > COMFY_MAX_ITEMS {
            return text_response(StatusCode::BAD_GATEWAY, "too many outputs".to_owned());
        }
        #[allow(clippy::cast_possible_truncation)] // index bounded by COMFY_MAX_ITEMS
        for (index, item) in items.iter().enumerate() {
            if guard.token().is_cancelled() {
                cancel_comfy_upstream(deps.client, &base, &prompt_id).await;
                return comfy_accepted(&job_id, "cancelled", None);
            }
            let Some(filename) = item
                .get("filename")
                .and_then(serde_json::Value::as_str)
                .filter(|name| safe_component(name))
            else {
                return text_response(
                    StatusCode::BAD_GATEWAY,
                    "invalid output filename".to_owned(),
                );
            };
            let subfolder = item
                .get("subfolder")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            if !subfolder.is_empty() && !safe_component(subfolder) {
                return text_response(
                    StatusCode::BAD_GATEWAY,
                    "invalid output subfolder".to_owned(),
                );
            }
            if item.get("type").and_then(serde_json::Value::as_str) != Some("output") {
                return text_response(StatusCode::BAD_GATEWAY, "non-output reference".to_owned());
            }
            let Ok(mut view_url) = reqwest::Url::parse(&format!("{base}/view")) else {
                return comfy_unavailable();
            };
            view_url
                .query_pairs_mut()
                .append_pair("filename", filename)
                .append_pair("subfolder", subfolder)
                .append_pair("type", "output");
            let bytes = match get_comfy_view(deps.client, view_url).await {
                Ok(bytes) => bytes,
                Err(response) => return response,
            };
            total = total.saturating_add(bytes.len() as u64);
            if total > super::super::job_content::MAX_CONTENT_BYTES {
                return text_response(StatusCode::PAYLOAD_TOO_LARGE, "bundle too large".to_owned());
            }
            let name = format!("comfy_{}_{}.{}", output.node, index, output.ext);
            if super::super::job_content::validate_content_name(&name).is_err() {
                return text_response(StatusCode::BAD_GATEWAY, "invalid bundle name".to_owned());
            }
            if !super::workflow_video::container_ok(&output.ext, &bytes) {
                return text_response(
                    StatusCode::BAD_GATEWAY,
                    "output does not match its declared container".to_owned(),
                );
            }
            let sha = sha256_hex(&bytes);
            let Ok(info) = deps.artifacts.put_bytes(
                &bytes,
                super::super::job_content::content_type_for_name(&name),
            ) else {
                return text_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "artifact storage unavailable".to_owned(),
                );
            };
            if let Some(dir) = &bundle_dir {
                if std::fs::create_dir_all(dir).is_err() {
                    return text_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "bundle directory unavailable".to_owned(),
                    );
                }
                if let Err(error) = crate::jobs::write_atomic(dir, &name, &bytes) {
                    return text_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("bundle write failed: {error}"),
                    );
                }
            }
            manifest_rows.push(serde_json::json!({
                "node": output.node,
                "kind": output.kind,
                "media_key": output.media_key,
                "filename": filename,
                "subfolder": subfolder,
                "bundle_name": name,
                "sha256": sha,
                "artifact_id": info.id,
                "size_bytes": bytes.len(),
                "lossless": super::workflow_video::lossless(&output.ext),
            }));
            downloaded.push(super::workflow_map_set::png_header(&bytes));
            deps.registry.emit_result(
                &job_id,
                &info.id,
                &sha,
                bytes.len() as u64,
                crate::jobs_registry::ArtifactFrameMeta {
                    name: &name,
                    kind: "comfy_workflow",
                    index: index as u32,
                    primary: index == 0,
                },
            );
        }
    }

    // A video or audio template records its sidecar: the typed parameters,
    // the recorded graph inputs and every hashed input and output.
    let mut sidecar = None;
    if let Some(name) = &template.sidecar {
        let value = super::workflow_video::sidecar(
            template,
            &parameters,
            &graph,
            &artifacts_to_upload,
            &manifest_rows,
            deps.artifacts,
        )
        .await;
        sidecar = Some((name.clone(), value));
    }

    // A map-set template publishes only a series that passes the landed PBR
    // rules; the manifest stays the last write either way.
    let mut map_set = None;
    if let Some(roles) = &template.map_set {
        let report = match super::workflow_map_set::validate(roles, &downloaded) {
            Ok(report) => report,
            Err(reason) => {
                return super::super::audio_multipart::openai_error(
                    StatusCode::BAD_GATEWAY,
                    reason,
                    Some("pbr_map_set_mismatch"),
                );
            }
        };
        super::workflow_map_set::tag(&mut manifest_rows, roles, &downloaded);
        map_set = Some(report);
    }

    // Manifest last: a failed output never publishes a completed bundle.
    if let Some(dir) = &bundle_dir {
        let mut manifest = serde_json::json!({
            "job_id": job_id,
            "bundle_id": bundle_id,
            "template_id": request.template_id,
            "template_version": request.template_version,
            "graph_sha256": template.graph_sha256,
            "weights": template.pins,
            "prompt_id": prompt_id,
            "client_id": client_id,
            "class_visibility": required
                .iter()
                .map(|class| serde_json::json!({"class_type": class, "visible": true}))
                .collect::<Vec<_>>(),
            "outputs": manifest_rows,
        });
        if let Some((name, value)) = &sidecar {
            manifest[name] = value.clone();
        }
        if let Some(report) = &map_set {
            manifest["pbr_map_set"] = super::workflow_map_set::record(report);
        }

        let Ok(bytes) = serde_json::to_vec(&manifest) else {
            return text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "manifest serialization failed".to_owned(),
            );
        };
        if let Err(error) = crate::jobs::write_atomic(dir, "manifest.json", &bytes) {
            return text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("manifest write failed: {error}"),
            );
        }
    }
    deps.registry.emit_progress(&job_id, 3, 3);
    comfy_accepted(&job_id, "ready", bundle_dir.map(|_| bundle_id))
}

/// Production upstream: the ready managed runtime, otherwise the probed
/// detached loopback default. Never taken from the request.
pub(crate) fn comfy_job_upstream() -> Option<String> {
    if let Some(manager) = comfy_ready_upstream() {
        return Some(manager.comfyui_url().trim_end_matches('/').to_owned());
    }
    super::super::external_tools::external_tools_capability()
        .tools
        .into_iter()
        .find(|tool| tool.id == "comfyui" && tool.available)?;
    Some(
        honkbox_external_tools::DEFAULT_COMFYUI_URL
            .trim_end_matches('/')
            .to_owned(),
    )
}
