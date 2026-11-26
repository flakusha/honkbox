use super::*;

fn alphas() -> Vec<f32> {
    (0..=TIMESTEP_MAX)
        .map(|i| 0.999 - 0.99 * (i as f32 / TIMESTEP_MAX as f32))
        .collect()
}

#[test]
fn canonical_and_ddim_names_stay_on_the_named_ddim_path() {
    for name in ["euler", "ddim", "ddim_trailing"] {
        let plan = plan(name, "discrete", 20).expect(name);
        assert_eq!(plan.kernel(), SamplerKernel::Ddim);
        assert_eq!(plan.schedule(), SigmaScheduleKind::Discrete);
        assert_eq!(plan.executed_kernel(), ASH_SD_DDIM_KERNEL);
    }
}

#[test]
fn euler_a_and_dpmpp_2m_dispatch_through_the_sigma_grid() {
    let euler = plan("euler_a", "discrete", 4).expect("euler-a");
    assert_eq!(euler.kernel(), SamplerKernel::EulerA);
    assert_eq!(euler.executed_kernel(), "ash-sd:euler-a-discrete");
    let sigmas = euler.sigma_grid(&alphas()).expect("grid");
    assert_eq!(sigmas.len(), 5);
    assert_eq!(sigmas[4], 0.0);
    for pair in sigmas.windows(2) {
        assert!(pair[1] < pair[0], "grid must descend: {pair:?}");
    }

    let dpmpp = plan("dpm++2m", "karras", 4).expect("dpmpp-2m");
    assert_eq!(dpmpp.kernel(), SamplerKernel::Dpmpp2m);
    assert_eq!(dpmpp.schedule(), SigmaScheduleKind::Karras);
    assert_eq!(dpmpp.executed_kernel(), "ash-sd:dpmpp-2m-karras");
    assert_eq!(dpmpp.sigma_grid(&alphas()).expect("karras grid").len(), 5);

    let exponential = plan("euler_a", "exponential", 3).expect("exponential");
    assert_eq!(exponential.executed_kernel(), "ash-sd:euler-a-exponential");
    assert_eq!(exponential.sigma_grid(&alphas()).expect("grid").len(), 4);
}

#[test]
fn degenerate_steps_and_unknown_names_fail_closed() {
    for name in ["euler_a", "dpm++2m"] {
        let plan = plan(name, "karras", 1).expect("n<2 stays named DDIM");
        assert_eq!(plan.kernel(), SamplerKernel::Ddim);
        assert_eq!(plan.executed_kernel(), ASH_SD_DDIM_KERNEL);
    }
    let err = plan("lcm", "discrete", 20).expect_err("no lcm kernel");
    assert!(err.to_string().contains("lcm"), "{err}");
    let err = plan("euler_a", "ays", 20).expect_err("no ays grid");
    assert!(err.to_string().contains("ays"), "{err}");
    let err = plan("euler", "karras", 20).expect_err("no euler/karras kernel");
    assert!(err.to_string().contains("karras"), "{err}");
    let err = plan("euler_a", "discrete", 4)
        .expect("plan")
        .sigma_grid(&[])
        .expect_err("no alpha table");
    assert!(err.to_string().contains("alpha table"), "{err}");
}
