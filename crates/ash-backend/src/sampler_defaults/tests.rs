use super::*;
use honkbox_sd_core::{Sampler, Scheduler};

fn request() -> Txt2ImgRequest {
    Txt2ImgRequest {
        prompt: "test".to_owned(),
        seed: 1,
        steps: 20,
        width: 64,
        height: 64,
        model_slug: "comfy:sd15.safetensors".to_owned(),
        clip: None,
        vae: None,
        sampler: None,
        scheduler: None,
        cfg_scale: None,
        negative_prompt: None,
        loras: None,
        init_image: None,
        mask_image: None,
        strength: None,
        hires: None,
        control_net: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
    }
}

#[test]
fn sampler_default_table_sd15_row() {
    let row = default_for(CheckpointFamily::Sd15).expect("sd15 row");
    assert_eq!(row.sampler, SD15_RECIPE.sampler);
    assert_eq!(row.scheduler, SD15_RECIPE.scheduler);
    assert_eq!(row.steps, SD15_RECIPE.steps);
    assert!((row.cfg_scale - SD15_RECIPE.cfg_scale).abs() < f32::EPSILON);
    assert!(validate(&request()).is_ok(), "absent overrides use the row");
    let mut req = request();
    req.sampler = Some(Sampler::Euler);
    req.scheduler = Some(Scheduler::Discrete);
    assert!(validate(&req).is_ok(), "default-row overrides are admitted");
    let plan = plan_for(&req).expect("plan");
    assert_eq!(plan.executed_kernel(), "ash-sd:ddim-discrete");
}

#[test]
fn sampler_default_table_dispatches_landed_names() {
    let mut req = request();
    req.sampler = Some(Sampler::EulerA);
    let plan = plan_for(&req).expect("euler-a is landed");
    assert_eq!(plan.executed_kernel(), "ash-sd:euler-a-discrete");
    req.sampler = Some(Sampler::Dpmpp2m);
    req.scheduler = Some(Scheduler::Karras);
    let plan = plan_for(&req).expect("dpm++2m/karras is landed");
    assert_eq!(plan.executed_kernel(), "ash-sd:dpmpp-2m-karras");
}

#[test]
fn sampler_default_table_refuses_unlanded_names() {
    let mut req = request();
    req.sampler = Some(Sampler::Lcm);
    let err = validate(&req).expect_err("no silent substitution");
    assert!(err.to_string().contains("lcm"), "refusal: {err}");
    req.sampler = None;
    req.scheduler = Some(Scheduler::Ays);
    let err = validate(&req).expect_err("no unlanded grid");
    assert!(err.to_string().contains("ays"), "refusal: {err}");
}

#[test]
fn sampler_default_table_other_families_have_no_row() {
    for family in [
        CheckpointFamily::Sd2,
        CheckpointFamily::Sdxl,
        CheckpointFamily::Unknown,
    ] {
        assert!(default_for(family).is_none(), "{family:?}");
    }
}
