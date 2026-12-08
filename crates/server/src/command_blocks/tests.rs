use super::*;

#[test]
fn catalog_is_sorted_closed_and_self_hashed() {
    let ids: Vec<&str> = BLOCKS.iter().map(|block| block.id.as_str()).collect();
    assert_eq!(ids, ["image.edit", "image.generate", "image.resize"]);
    for block in BLOCKS.iter() {
        assert_eq!(block.sha256, hash_block(block), "{}", block.id);
        assert_eq!(block.sha256.len(), 64);
        assert_eq!(block.verification.state, BlockVerificationState::Registered);
        assert_eq!(block.verification.evidence.len(), 0);
        for port in block.inputs.iter().chain(block.outputs.iter()) {
            if let Some(default) = &port.default {
                assert_eq!(
                    default.port_type(),
                    port.port_type,
                    "{}:{}",
                    block.id,
                    port.name
                );
            }
        }
    }
}

#[test]
fn registry_rejects_conflicting_digests_and_bad_evidence() {
    let first = resize_block();
    let mut conflicting = resize_block();
    conflicting.title = "Mutated resize".to_owned();
    assert_eq!(
        BlockRegistry::from_descriptors(vec![first.clone(), conflicting], Vec::new()).unwrap_err(),
        RegistryError::ConflictingDigest {
            id: "image.resize".to_owned(),
            version: "1".to_owned(),
        }
    );

    let mut wrong_pin = resize_block();
    wrong_pin.sha256 = "0".repeat(64);
    assert_eq!(
        BlockRegistry::from_descriptors(vec![wrong_pin], Vec::new()).unwrap_err(),
        RegistryError::ConflictingDigest {
            id: "image.resize".to_owned(),
            version: "1".to_owned(),
        }
    );

    let mut unverified = resize_block();
    unverified.verification = BlockVerification {
        state: BlockVerificationState::RuntimeVerified,
        evidence: Vec::new(),
    };
    assert_eq!(
        BlockRegistry::from_descriptors(vec![unverified], Vec::new()).unwrap_err(),
        RegistryError::InvalidVerification {
            id: "image.resize".to_owned(),
            version: "1".to_owned(),
        }
    );

    let mut mismatch = resize_block();
    mismatch.inputs[0].default = Some(BlockValue::U64 { value: 1 });
    assert_eq!(
        BlockRegistry::from_descriptors(vec![mismatch], Vec::new()).unwrap_err(),
        RegistryError::PortDefaultTypeMismatch {
            id: "image.resize".to_owned(),
            port: "image".to_owned(),
        }
    );
}

#[test]
fn registry_hashes_are_order_invariant_and_separate_availability() {
    let mut a = generate_block();
    a.effects.reverse();
    a.requirements.reverse();
    let mut b = resize_block();
    b.effects.reverse();
    b.requirements.reverse();
    let forward =
        BlockRegistry::from_descriptors(vec![generate_block(), resize_block()], Vec::new())
            .expect("forward registry");
    let reversed =
        BlockRegistry::from_descriptors(vec![b, a], Vec::new()).expect("reversed registry");
    assert_eq!(forward.blocks(), reversed.blocks());

    let block = forward
        .by_version("image.resize", "1")
        .expect("resize block");
    let offline = evaluate_block_availability(block, false);
    assert!(!offline.available);
    assert_eq!(offline.state, BlockVerificationState::Registered);
    assert_eq!(
        offline.missing_requirements,
        [BlockRequirement::ArtifactStore]
    );

    let online = evaluate_block_availability(block, true);
    assert!(online.available);
    assert_eq!(online.state, BlockVerificationState::RuntimeAvailable);
    assert_eq!(online.missing_requirements.len(), 0);
    assert_eq!(block.verification.state, BlockVerificationState::Registered);

    let mut with_avail = block.clone();
    with_avail.availability = Some(online);
    assert_eq!(hash_block(&with_avail), block.sha256);
}

#[test]
fn registry_validates_scenario_block_references_and_hash() {
    let bad = ScenarioDescriptor {
        id: "image.refine".to_owned(),
        version: "1".to_owned(),
        sha256: String::new(),
        title: "Refine".to_owned(),
        description: "test scenario".to_owned(),
        blocks: vec![honkbox_api_types::BlockRef {
            id: "missing.block".to_owned(),
            version: "1".to_owned(),
        }],
        slots: vec![port("prompt", BlockPortType::Text, true)],
        outputs: vec![port("artifacts", BlockPortType::ArtifactList, true)],
        resource_envelope: "sd.gpu.v1".to_owned(),
        verification: registered(),
        availability: None,
    };
    assert_eq!(
        BlockRegistry::from_descriptors(vec![generate_block()], vec![bad]).unwrap_err(),
        RegistryError::UnknownScenarioBlock {
            scenario: "image.refine".to_owned(),
            block_id: "missing.block".to_owned(),
            block_version: "1".to_owned(),
        }
    );

    let good = ScenarioDescriptor {
        id: "image.refine".to_owned(),
        version: "1".to_owned(),
        sha256: String::new(),
        title: "Refine".to_owned(),
        description: "test scenario".to_owned(),
        blocks: vec![honkbox_api_types::BlockRef {
            id: "image.generate".to_owned(),
            version: "1".to_owned(),
        }],
        slots: vec![port("prompt", BlockPortType::Text, true)],
        outputs: vec![port("artifacts", BlockPortType::ArtifactList, true)],
        resource_envelope: "sd.gpu.v1".to_owned(),
        verification: registered(),
        availability: None,
    };
    let reg = BlockRegistry::from_descriptors(vec![generate_block()], vec![good])
        .expect("valid scenario registry");
    let scenario = reg
        .by_scenario_version("image.refine", "1")
        .expect("registered scenario");
    assert_eq!(scenario.sha256, hash_scenario(scenario));
    assert_eq!(reg.capability().scenarios, ["image.refine@1"]);
}

#[test]
fn capability_is_derived_from_registered_catalogs() {
    validate_registry();
    let capability = capability();
    assert_eq!(capability.schema_version, SCHEMA_VERSION);
    assert_eq!(
        capability.blocks,
        ["image.edit@1", "image.generate@1", "image.resize@1"]
    );
    assert_eq!(capability.scenarios, ["image.refine@1"]);
    assert_eq!(scenarios().scenarios.len(), 1);
    assert_eq!(scenarios().scenarios[0].id, "image.refine");
    assert!(by_version("image.generate", "2").is_none());
}
