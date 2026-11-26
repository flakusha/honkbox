use super::*;

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            None
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    }
}

#[test]
fn embedding_gather_matches_cpu_reference() {
    let Some(device) = device() else { return };
    let embedding = Embedding::new(device).expect("pipeline");
    let table = [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6];
    let ids = [2u32, 0, 1];
    let actual = embedding.run(&table, &ids, 3, 2).expect("gather");
    let expected = [0.5_f32, 0.6, 0.1, 0.2, 0.3, 0.4];
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
}

#[test]
fn embedding_rejects_bad_ids_and_shapes() {
    let Some(device) = device() else { return };
    let embedding = Embedding::new(device).expect("pipeline");
    let table = [0.1_f32, 0.2, 0.3, 0.4];
    assert!(embedding.run(&table, &[3], 3, 2).is_err());
    assert!(embedding.run(&table, &[0], 3, 3).is_err());
    assert!(embedding.run(&table, &[], 2, 2).is_err());
    assert!(embedding.run(&table, &[0], 0, 2).is_err());
}

#[test]
fn text_encoder_adds_token_and_positional_tables() {
    let Some(device) = device() else { return };
    let encoder = TextEncoder::new(device).expect("pipeline");
    let tokens = [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6];
    let positions = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ids = [2u32, 0];
    let actual = encoder
        .encode(&ids, &tokens, &positions, 3, 2)
        .expect("encode");
    let expected = [1.5_f32, 2.6, 3.1, 4.2];
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    }
    assert!(
        encoder
            .encode(&[0, 1, 2, 3], &tokens, &positions, 3, 2)
            .is_err()
    );
}
