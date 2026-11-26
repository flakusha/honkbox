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

fn cpu_step(latent: &[f32], prediction: &[f32], alphas: DdimAlphas) -> Vec<f32> {
    latent
        .iter()
        .zip(prediction)
        .map(|(x, eps)| {
            let x0 = (x - alphas.sqrt_one_minus_alpha * eps) / alphas.sqrt_alpha;
            alphas.sqrt_alpha_prev * x0 + alphas.sqrt_one_minus_alpha_prev * eps
        })
        .collect()
}

#[test]
fn alphas_reject_out_of_range_cumprod() {
    assert!(DdimAlphas::from_cumprod(0.0, 0.9).is_err());
    assert!(DdimAlphas::from_cumprod(1.1, 0.9).is_err());
    assert!(DdimAlphas::from_cumprod(f32::NAN, 0.9).is_err());
    assert!(DdimAlphas::from_cumprod(0.8, -0.1).is_err());
    let alphas = DdimAlphas::from_cumprod(0.8, 0.9).expect("valid alphas");
    assert!((alphas.sqrt_alpha - 0.8_f32.sqrt()).abs() < 1e-6);
    assert!((alphas.sqrt_alpha_prev - 0.9_f32.sqrt()).abs() < 1e-6);
}

#[cfg(feature = "ash-sd")]
#[test]
fn seeded_uniform_noise_is_standard_normal() {
    const N: usize = 4096;
    const SEED: u64 = 42;
    let n = f64::from(u32::try_from(N).expect("sample count fits u32"));
    let noise = seeded_uniform_noise(N, SEED).expect("noise");
    assert_eq!(noise, seeded_uniform_noise(N, SEED).expect("noise"));
    assert_ne!(noise, seeded_uniform_noise(N, SEED + 1).expect("noise"));
    assert!(noise.iter().all(|v| v.is_finite()));

    let mean = noise.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
    let variance = noise
        .iter()
        .map(|v| {
            let d = f64::from(*v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    // P(|N(0, 1)| > 0.99) ~ 0.32; uniform noise has almost no tail here.
    let tail_count = noise.iter().filter(|v| f64::from(**v).abs() > 0.99).count();
    let tail = f64::from(u32::try_from(tail_count).expect("tail count fits u32")) / n;
    assert!(mean.abs() < 0.05, "mean {mean}");
    assert!((0.8..1.2).contains(&variance), "variance {variance}");
    assert!((0.28..0.37).contains(&tail), "tail {tail}");
}

#[test]
fn ddim_step_dispatches_on_vulkan_device() {
    let Some(device) = device() else { return };
    let sampler = DdimStep::new(device).expect("pipeline");
    let latent = [0.4_f32, -0.2, 0.9, -0.7, 0.1, 0.6, -0.3, 0.8];
    let prediction = [-0.1_f32, 0.5, 0.2, -0.6, 0.3, -0.4, 0.7, 0.15];
    let alphas = DdimAlphas::from_cumprod(0.8, 0.9).expect("alphas");
    let expected = cpu_step(&latent, &prediction, alphas);
    let actual = sampler
        .run(&latent, &prediction, alphas)
        .expect("ddim step");
    assert_eq!(actual.len(), latent.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn ddim_step_rejects_bad_shapes() {
    let Some(device) = device() else { return };
    let sampler = DdimStep::new(device).expect("pipeline");
    let alphas = DdimAlphas::from_cumprod(0.8, 0.9).expect("alphas");
    assert!(sampler.run(&[], &[], alphas).is_err());
    assert!(sampler.run(&[0.1], &[], alphas).is_err());
    assert!(sampler.run(&[0.1], &[0.2, 0.3], alphas).is_err());
}

const LATENT: [f32; 3] = [0.5, -0.25, 0.75];
const DENOISED: [f32; 3] = [0.25, 0.5, -0.375];
const NOISE: [f32; 3] = [0.1, -0.2, 0.3];
const OLD_DENOISED: [f32; 3] = [0.5, 0.0, -0.25];

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    }
}

#[test]
fn euler_a_step_matches_upstream_equations() {
    // Golden vectors computed from stable-diffusion.cpp sample_euler_ancestral.
    let eta0 = euler_a_step(&LATENT, &DENOISED, 0.75, 0.5, 0.0, None).expect("eta=0");
    assert_close(&eta0, &[0.416_666_667, 0.0, 0.375]);
    let eta1 = euler_a_step(&LATENT, &DENOISED, 0.75, 0.5, 1.0, Some(&NOISE)).expect("eta=1");
    assert_close(&eta1, &[0.398_378_911, 0.092_131_067, 0.236_803_399]);
    let terminal = euler_a_step(&LATENT, &DENOISED, 0.75, 0.0, 1.0, None).expect("terminal");
    assert_close(&terminal, &DENOISED);
}

#[test]
fn euler_a_step_rejects_bad_inputs() {
    assert!(euler_a_step(&[], &[], 0.75, 0.5, 0.0, None).is_err());
    assert!(euler_a_step(&LATENT, &[0.1], 0.75, 0.5, 0.0, None).is_err());
    assert!(euler_a_step(&LATENT, &DENOISED, f32::NAN, 0.5, 0.0, None).is_err());
    assert!(euler_a_step(&LATENT, &DENOISED, 0.75, 0.9, 0.0, None).is_err());
    assert!(euler_a_step(&LATENT, &DENOISED, 0.75, 0.5, -1.0, None).is_err());
    assert!(euler_a_step(&LATENT, &DENOISED, 0.75, 0.5, 1.0, None).is_err());
    assert!(euler_a_step(&LATENT, &DENOISED, 0.75, 0.5, 1.0, Some(&[0.1])).is_err());
}

#[test]
fn dpmpp_2m_step_matches_upstream_equations() {
    // Golden vectors computed from stable-diffusion.cpp sample_dpmpp_2m.
    let first = dpmpp_2m_step(&LATENT, &DENOISED, None, None, 0.75, 0.5).expect("first");
    assert_close(&first, &[0.416_666_667, 0.0, 0.375]);
    let second = dpmpp_2m_step(
        &LATENT,
        &DENOISED,
        Some(&OLD_DENOISED),
        Some(1.0),
        0.75,
        0.5,
    )
    .expect("second");
    assert_close(&second, &[0.357_940_798, 0.117_451_737, 0.345_637_066]);
    let terminal = dpmpp_2m_step(&LATENT, &DENOISED, None, None, 0.75, 0.0).expect("terminal");
    assert_close(&terminal, &DENOISED);
}

#[test]
fn dpmpp_2m_step_rejects_bad_inputs() {
    assert!(dpmpp_2m_step(&[], &[], None, None, 0.75, 0.5).is_err());
    assert!(dpmpp_2m_step(&LATENT, &[0.1], None, None, 0.75, 0.5).is_err());
    assert!(dpmpp_2m_step(&LATENT, &DENOISED, Some(&[0.1]), None, 0.75, 0.5).is_err());
    assert!(dpmpp_2m_step(&LATENT, &DENOISED, Some(&[0.1]), Some(1.0), 0.75, 0.5).is_err());
    assert!(dpmpp_2m_step(&LATENT, &DENOISED, None, None, 0.0, 0.5).is_err());
    assert!(dpmpp_2m_step(&LATENT, &DENOISED, None, None, 0.75, 0.9).is_err());
    assert!(dpmpp_2m_step(&LATENT, &DENOISED, None, Some(0.5), 0.75, 0.5).is_err());
}
