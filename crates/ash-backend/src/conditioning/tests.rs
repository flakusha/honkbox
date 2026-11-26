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

fn cpu_guidance(cond: &[f32], uncond: &[f32], scale: f32) -> Vec<f32> {
    cond.iter()
        .zip(uncond)
        .map(|(c, u)| u + scale * (c - u))
        .collect()
}

#[test]
fn conditioning_rejects_bad_embeddings() {
    assert!(TextConditioning::new(vec![], vec![], 0, 4).is_err());
    assert!(TextConditioning::new(vec![0.1; 8], vec![0.2; 4], 2, 4).is_err());
    assert!(TextConditioning::new(vec![f32::NAN; 4], vec![0.1; 4], 1, 4).is_err());
    let ok = TextConditioning::new(vec![0.1; 8], vec![0.2; 8], 2, 4).expect("conditioning");
    assert_eq!((ok.tokens(), ok.dim()), (2, 4));
}

#[test]
fn cfg_dispatches_on_vulkan_device() {
    let Some(device) = device() else { return };
    let guidance = Cfg::new(device).expect("pipeline");
    let cond = [0.8_f32, -0.4, 0.2, 1.1, -0.9, 0.3, 0.6, -0.1];
    let uncond = [0.1_f32, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8];
    let scale = 7.5;
    let expected = cpu_guidance(&cond, &uncond, scale);
    let actual = guidance.run(&cond, &uncond, scale).expect("cfg");
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn cfg_scale_one_keeps_conditional_values() {
    let Some(device) = device() else { return };
    let guidance = Cfg::new(device).expect("pipeline");
    let cond = [0.5_f32, -1.0, 0.25, 0.75];
    let uncond = [-0.2_f32, 0.3, 0.9, -0.4];
    let actual = guidance.run(&cond, &uncond, 1.0).expect("cfg");
    for (got, want) in actual.iter().zip(&cond) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
}

#[test]
fn cfg_fractional_scale_matches_cpu_reference() {
    let Some(device) = device() else { return };
    let guidance = Cfg::new(device).expect("pipeline");
    let cond = [1.0_f32, -2.0, 0.5, 0.25];
    let uncond = [0.25_f32, 1.0, -0.5, -0.75];
    let scale = 0.25_f32;
    let expected = cpu_guidance(&cond, &uncond, scale);
    let actual = guidance.run(&cond, &uncond, scale).expect("cfg");
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
}

#[test]
fn cfg_rejects_bad_scales_and_shapes() {
    let Some(device) = device() else { return };
    let guidance = Cfg::new(device).expect("pipeline");
    assert!(guidance.run(&[0.1], &[0.2], 0.0).is_err());
    assert!(guidance.run(&[0.1], &[0.2], -1.0).is_err());
    assert!(guidance.run(&[0.1], &[0.2], f32::NAN).is_err());
    assert!(guidance.run(&[], &[], 7.0).is_err());
    assert!(guidance.run(&[0.1], &[], 7.0).is_err());
}
