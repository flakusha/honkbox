use super::record::{PlacementAdmission, PlacementRecord, PlacementResidency};
use super::*;

fn parse(grammar: &str) -> PlacementPlan {
    PlacementPlan::parse(grammar).unwrap_or_else(|error| panic!("{grammar:?} must parse: {error}"))
}

#[test]
fn grammar_parses_each_module_and_the_all_shorthand() {
    let spread = parse("te=cpu,vae=vulkan0,diffusion=vulkan0");
    assert_eq!(
        spread.device(PlacementModule::Te),
        Some(PlacementDevice::Cpu)
    );
    assert_eq!(
        spread.device(PlacementModule::Vae),
        Some(PlacementDevice::Vulkan0)
    );
    assert_eq!(
        spread.device(PlacementModule::Diffusion),
        Some(PlacementDevice::Vulkan0)
    );
    assert!(spread.is_spread());

    // Surrounding whitespace is tolerated; `all` names every module.
    let all = parse(" all = cuda0 ");
    for module in PlacementModule::ALL {
        assert_eq!(all.device(module), Some(PlacementDevice::Cuda0));
    }
    assert!(!all.is_spread());

    // A partial grammar leaves the other modules unassigned.
    let partial = parse("vae=cpu");
    assert_eq!(
        partial.device(PlacementModule::Vae),
        Some(PlacementDevice::Cpu)
    );
    assert_eq!(partial.device(PlacementModule::Te), None);
    assert_eq!(partial.device(PlacementModule::Diffusion), None);
    assert!(!partial.is_spread());
}

#[test]
fn every_module_and_device_name_round_trips() {
    for module in PlacementModule::ALL {
        let plan = parse(&format!("{}=cpu", module.name()));
        assert_eq!(plan.device(module), Some(PlacementDevice::Cpu));
    }
    for device in PlacementDevice::ALL {
        assert_eq!(PlacementDevice::parse(device.name()), Some(device));
        assert_eq!(
            parse(&format!("all={}", device.name())).device(PlacementModule::Diffusion),
            Some(device)
        );
    }
    assert_eq!(PlacementDevice::parse("gpu0"), None);
    // Keys are case-sensitive: an unknown spelling is named, never guessed.
    assert_eq!(
        PlacementPlan::parse("TE=cpu"),
        Err(PlacementError::UnknownModule("TE".to_owned()))
    );
}

#[test]
fn unknown_module_is_named_in_the_error_and_its_code() {
    let error =
        PlacementPlan::parse("te=cpu,unet=vulkan0").expect_err("unknown module must be refused");
    assert_eq!(error, PlacementError::UnknownModule("unet".to_owned()));
    assert!(error.to_string().contains("\"unet\""), "{error}");
    assert_eq!(error.code(), "placement_unknown_module");
}

#[test]
fn duplicate_unknown_device_and_malformed_assignments_are_refused() {
    // `all` counts as an assignment of every module.
    assert_eq!(
        PlacementPlan::parse("te=cpu,all=vulkan0"),
        Err(PlacementError::DuplicateModule(PlacementModule::Te))
    );
    assert_eq!(
        PlacementPlan::parse("vae=cpu,vae=vulkan0"),
        Err(PlacementError::DuplicateModule(PlacementModule::Vae))
    );
    assert_eq!(
        PlacementPlan::parse("all=cpu,all=cpu"),
        Err(PlacementError::DuplicateModule(PlacementModule::Te))
    );
    let unknown = PlacementPlan::parse("vae=metal0").expect_err("unknown device must be refused");
    assert_eq!(
        unknown,
        PlacementError::UnknownDevice {
            key: "vae".to_owned(),
            device: "metal0".to_owned(),
        }
    );
    assert!(unknown.to_string().contains("metal0"), "{unknown}");
    assert_eq!(unknown.code(), "placement_unknown_device");
    for grammar in ["", "te", "te=", "=cpu", "te=cpu,", "te=cpu,,vae=cpu"] {
        let error = PlacementPlan::parse(grammar).expect_err("malformed grammar must be refused");
        assert_eq!(error.code(), "placement_malformed", "{grammar:?}");
    }
}

#[test]
fn single_device_policy_pins_spreads_and_refuses_a_foreign_diffusion_device() {
    let home = PlacementDevice::Vulkan0;
    let pinned = parse("all=vulkan0");
    let spread = parse("te=cpu,vae=cuda0");
    assert_eq!(spread.admit_single_device(home), Ok(pinned));
    assert_eq!(
        parse("diffusion=vulkan0,te=cpu").admit_single_device(home),
        Ok(pinned)
    );
    // `all` on the home device is admitted exactly as requested.
    assert_eq!(pinned.admit_single_device(home), Ok(pinned));

    // The diffusion device is the one the whole job is admitted on: another
    // one cannot be granted, so the request is refused instead of rewritten.
    let foreign = parse("diffusion=cpu")
        .admit_single_device(home)
        .expect_err("a foreign diffusion device must be refused");
    assert_eq!(
        foreign,
        PlacementError::DeviceUnavailable {
            device: PlacementDevice::Cpu,
        }
    );
    assert_eq!(foreign.code(), "placement_device_unavailable");
    assert!(foreign.to_string().contains("cpu"), "{foreign}");
    assert_eq!(
        parse("all=cuda0").admit_single_device(home),
        Err(PlacementError::DeviceUnavailable {
            device: PlacementDevice::Cuda0,
        })
    );
}

#[test]
fn record_round_trips_through_its_json() {
    let requested = parse("te=cpu,vae=vulkan0,diffusion=vulkan0");
    let admission =
        PlacementAdmission::admit(requested, PlacementDevice::Vulkan0).expect("admitted");
    let record = admission.under(PlacementResidency {
        kind: "sd".to_owned(),
        lease_id: "job_1".to_owned(),
    });
    let json = record.to_json();
    assert_eq!(
        json,
        serde_json::json!({
            "requested": { "te": "cpu", "vae": "vulkan0", "diffusion": "vulkan0" },
            "admitted": { "te": "vulkan0", "vae": "vulkan0", "diffusion": "vulkan0" },
            "residency": { "kind": "sd", "lease_id": "job_1" },
        })
    );
    assert_eq!(PlacementRecord::from_json(&json), Ok(record));

    // Decoding is strict: a missing member or an unknown device is named.
    let incomplete = serde_json::json!({
        "requested": { "te": "cpu" },
        "admitted": {},
        "residency": {},
    });
    assert_eq!(
        PlacementRecord::from_json(&incomplete),
        Err("placement residency is missing kind".to_owned())
    );
    let unknown = serde_json::json!({
        "requested": { "vae": "metal0" },
        "admitted": {},
        "residency": { "kind": "sd", "lease_id": "job_1" },
    });
    let error = PlacementRecord::from_json(&unknown).expect_err("unknown device must not decode");
    assert!(error.contains("metal0"), "{error}");
}

#[test]
fn refusal_admits_nothing() {
    let foreign = parse("all=cpu");
    let error = PlacementAdmission::admit(foreign, PlacementDevice::Vulkan0)
        .expect_err("a placement the process cannot grant is refused before any lease");
    assert_eq!(error.code(), "placement_device_unavailable");
}
