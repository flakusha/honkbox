//! Per-module placement header for the SD image jobs
//! (`TASK-ash-placement-grammar`).
//!
//! `X-Honkbox-Placement: te=<device>,vae=<device>,diffusion=<device>` (or the
//! `all=<device>` shorthand) is parsed by `honkbox_sd_core::placement` and
//! admitted by its single-device policy BEFORE the GPU lease: a refused
//! placement is a 409 naming the offending key, with no lease and no job -
//! the ordering every other pre-admission gate keeps. An accepted placement
//! changes nothing about admission (one lease, one device); it is recorded
//! per job as the `placement` bundle annotation carrying the
//! requested/admitted/residency triple. Without the header, or with a blank
//! one, the routes run their exact pre-existing path.
//!
//! Every refusal is a 409: the request conflicts with what this process can
//! admit. Codes: `placement_unknown_module`, `placement_duplicate_module`,
//! `placement_unknown_device`, `placement_malformed`,
//! `placement_device_unavailable`, `placement_unsupported`.

use honkbox_residency::ResourceKind;
use honkbox_sd_core::placement::{
    PlacementAdmission, PlacementDevice, PlacementError, PlacementPlan, PlacementResidency,
};
use salvo::http::{HeaderMap, StatusCode};

use crate::jobs::BundleAnnotation;

/// Header carrying the per-module placement grammar.
pub(super) const PLACEMENT_HEADER: &str = "x-honkbox-placement";

/// Annotation name of the placement triple in a job bundle's sidecar.
pub(super) const PLACEMENT_ANNOTATION: &str = "placement";

/// One named placement refusal: HTTP status, message, error code.
pub(super) type Refusal = (StatusCode, String, &'static str);

/// The one device the startup-configured SD pipeline `backend_id` runs on;
/// `None` for a backend without a placement surface.
pub(super) fn home_device(backend_id: &str) -> Option<PlacementDevice> {
    match backend_id {
        "stub" | "sd-cpp-cpu" => Some(PlacementDevice::Cpu),
        "sd-cpp-vulkan" | "ash-sd" => Some(PlacementDevice::Vulkan0),
        _ => None,
    }
}

/// Every placement refusal is a conflict with what this process can admit.
fn refusal(error: &PlacementError) -> Refusal {
    (StatusCode::CONFLICT, error.to_string(), error.code())
}

/// Parse and admit the placement header of an SD image job running on
/// `backend_id`. `Ok(None)` - no header, or a blank one - leaves the caller
/// on its pre-existing admission path.
pub(super) fn parse_request(
    headers: &HeaderMap,
    backend_id: &str,
) -> Result<Option<PlacementAdmission>, Refusal> {
    let Some(value) = headers.get(PLACEMENT_HEADER) else {
        return Ok(None);
    };
    let raw = value
        .to_str()
        .map_err(|_| refusal(&PlacementError::Malformed("<non-UTF-8 header>".to_owned())))?;
    if raw.trim().is_empty() {
        return Ok(None);
    }
    let Some(home) = home_device(backend_id) else {
        return Err((
            StatusCode::CONFLICT,
            format!("the {backend_id} backend has no per-module placement surface"),
            "placement_unsupported",
        ));
    };
    let requested = PlacementPlan::parse(raw).map_err(|error| refusal(&error))?;
    PlacementAdmission::admit(requested, home)
        .map(Some)
        .map_err(|error| refusal(&error))
}

/// The lease an admitted placement runs under, in the ledger's kind
/// vocabulary; the job registry id names it.
fn residency(lease_id: &str) -> PlacementResidency {
    PlacementResidency {
        kind: ResourceKind::Sd.label().to_owned(),
        lease_id: lease_id.to_owned(),
    }
}

/// The `placement` annotation recorded in the job bundle sidecar.
pub(super) fn annotation(admission: &PlacementAdmission, lease_id: &str) -> BundleAnnotation {
    BundleAnnotation {
        name: PLACEMENT_ANNOTATION.to_owned(),
        value: admission.under(residency(lease_id)).to_json(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AuthConfig, DEFAULT_ARTIFACT_MAX_BYTES};
    use honkbox_api_types::{ImagesGenerationRequest, ModelCatalog};
    use honkbox_llm_worker::StubLlm;
    use honkbox_sd_core::placement::{PlacementModule, PlacementRecord};
    use honkbox_sd_core::{OutputFormat, StubPipeline};
    use salvo::http::HeaderValue;
    use std::path::PathBuf;
    use std::sync::{Arc, RwLock};

    use super::super::AppConfig;
    use super::super::chat_prep::JOB_ID_HEADER;
    use super::super::images_generate::post_images_generations;

    fn headers(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            PLACEMENT_HEADER,
            HeaderValue::from_str(value).expect("placement header value"),
        );
        headers
    }

    fn stub_config() -> AppConfig {
        AppConfig {
            recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
            auth: AuthConfig::default(),
            dev: false,
            web_dist_dir: PathBuf::from("web-dist"),
            catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
                object: "list".to_owned(),
                data: Vec::new(),
            }))),
            roots: honkbox_registry::ModelRoots {
                llm_dirs: Vec::new(),
                comfyui_dirs: Vec::new(),
                stt_dirs: Vec::new(),
                tts_dirs: Vec::new(),
                ocr_dirs: Vec::new(),
            },
            llm_model: Some("stub".to_owned()),
            stt_model: None,
            tts_model: None,
            sd_model: None,
            llm: Arc::new(StubLlm::default()),
            stt: Arc::new(honkbox_audio_worker::StubStt),
            tts: Arc::new(honkbox_audio_worker::StubTts),
            sd: Arc::new(StubPipeline),
            swap: None,
            embed: Arc::new(crate::swap::stub_embed_cache()),
            swap_max_ttl: std::time::Duration::from_hours(24),
            data_dir: None,
            artifacts: Arc::new(crate::artifacts::Registry::new(
                None,
                DEFAULT_ARTIFACT_MAX_BYTES,
            )),
            vram_budget: None,
            model_entries: Vec::new(),
            downloads: Arc::new(
                crate::downloads::DownloadManager::new(None).expect("download manager"),
            ),
        }
    }

    fn bundle_inputs(annotations: Vec<BundleAnnotation>) -> crate::jobs::BundleInputs {
        crate::jobs::BundleInputs {
            model_slug: "sd:test/model".to_owned(),
            prompt: "a red cube".to_owned(),
            seed: 42,
            steps: 20,
            width: 64,
            height: 64,
            format: OutputFormat::Png,
            backend_id: "sd-cpp-vulkan",
            model_sha256: None,
            engine_version: None,
            sampler: "euler".to_owned(),
            executed_kernel: None,
            scheduler: "normal".to_owned(),
            cfg_scale: 7.0,
            negative_prompt: None,
            loras: Vec::new(),
            strength: None,
            mask_mode: None,
            mask_sha256: None,
            checkpoint_base_model: None,
            recipe: None,
            hires: None,
            annotations,
            provenance: None,
        }
    }

    #[test]
    fn placement_grammar_unknown_module_is_409_naming_the_module() {
        let (status, message, code) =
            parse_request(&headers("diffusion=vulkan0,unet=cpu"), "ash-sd")
                .expect_err("unknown module must be refused");
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(code, "placement_unknown_module");
        assert!(message.contains("\"unet\""), "{message}");
    }

    #[test]
    fn placement_grammar_refusals_are_409_with_stable_codes() {
        for (value, backend, code, named) in [
            (
                "te=cpu,te=vulkan0",
                "sd-cpp-vulkan",
                "placement_duplicate_module",
                "te",
            ),
            (
                "vae=metal0",
                "sd-cpp-vulkan",
                "placement_unknown_device",
                "metal0",
            ),
            ("te", "sd-cpp-vulkan", "placement_malformed", "te"),
            (
                "diffusion=cpu",
                "sd-cpp-vulkan",
                "placement_device_unavailable",
                "cpu",
            ),
            ("all=cuda0", "stub", "placement_device_unavailable", "cuda0"),
            (
                "te=cpu",
                "custom-test-backend",
                "placement_unsupported",
                "custom-test-backend",
            ),
        ] {
            let (status, message, refused) =
                parse_request(&headers(value), backend).expect_err("placement must be refused");
            assert_eq!(status, StatusCode::CONFLICT, "{value}");
            assert_eq!(refused, code, "{value}");
            assert!(message.contains(named), "{value}: {message}");
        }
    }

    #[test]
    fn placement_grammar_multi_device_request_is_recorded_and_admitted_to_one_device() {
        let admission = parse_request(
            &headers("te=cpu,vae=vulkan0,diffusion=vulkan0"),
            "sd-cpp-vulkan",
        )
        .expect("a spread parses")
        .expect("the header is present");
        assert_eq!(
            admission.requested.device(PlacementModule::Te),
            Some(PlacementDevice::Cpu)
        );
        assert!(admission.requested.is_spread());
        assert_eq!(
            admission.admitted,
            PlacementPlan::parse("all=vulkan0").expect("all shorthand")
        );

        // The same grammar on the CPU stub is a foreign diffusion device.
        let (status, _, code) =
            parse_request(&headers("te=cpu,vae=vulkan0,diffusion=vulkan0"), "stub")
                .expect_err("the stub cannot admit a Vulkan diffusion device");
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(code, "placement_device_unavailable");
    }

    #[test]
    fn placement_grammar_triple_round_trips_in_the_bundle_record() {
        let admission = parse_request(&headers("te=cpu"), "sd-cpp-vulkan")
            .expect("the grammar parses")
            .expect("the header is present");
        let inputs = bundle_inputs(vec![annotation(&admission, "job_1")]);
        let record = crate::jobs::image_metadata::generation_record(&inputs);
        let annotations = record["annotations"].as_array().expect("annotations array");
        assert_eq!(annotations.len(), 1);
        assert_eq!(annotations[0]["name"], PLACEMENT_ANNOTATION);
        let triple = PlacementRecord::from_json(&annotations[0]["value"])
            .expect("the recorded triple decodes");
        assert_eq!(triple.requested, admission.requested);
        assert_eq!(triple.admitted, admission.admitted);
        assert_eq!(triple.residency.kind, "sd");
        assert_eq!(triple.residency.lease_id, "job_1");
        // No grammar, no annotation: the bundle stays byte-identical.
        let bare = crate::jobs::image_metadata::generation_record(&bundle_inputs(Vec::new()));
        assert!(
            bare["annotations"]
                .as_array()
                .expect("annotations array")
                .is_empty()
        );
    }

    #[test]
    fn placement_grammar_absent_header_keeps_the_pre_existing_path() {
        assert_eq!(parse_request(&HeaderMap::new(), "stub"), Ok(None));
        assert_eq!(parse_request(&headers("  "), "stub"), Ok(None));
        // A request on the home device is admitted exactly as asked.
        let exact = parse_request(&headers("all=cpu"), "stub")
            .expect("the grammar parses")
            .expect("the header is present");
        assert_eq!(exact.requested, exact.admitted);
        // Non-UTF-8 header bytes are refused, never dropped.
        let mut opaque = HeaderMap::new();
        opaque.insert(
            PLACEMENT_HEADER,
            HeaderValue::from_bytes(&[0xff, 0xfe]).expect("opaque header value"),
        );
        let (status, _, code) =
            parse_request(&opaque, "stub").expect_err("a non-UTF-8 header is refused");
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(code, "placement_malformed");
    }

    #[tokio::test]
    async fn placement_grammar_unknown_module_is_a_409_at_the_route() {
        let config = stub_config();
        let request: ImagesGenerationRequest =
            serde_json::from_value(serde_json::json!({ "prompt": "x" })).expect("request");
        let response = post_images_generations(&config, &headers("te=cpu,unet=cpu"), request).await;
        assert_eq!(response.status_code, Some(StatusCode::CONFLICT));
        // Refused before admission and registration: no job id on the response.
        assert!(response.headers().get(JOB_ID_HEADER).is_none());
    }
}
