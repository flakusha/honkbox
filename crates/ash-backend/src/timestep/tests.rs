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
fn sinusoidal_layout_and_rejections() {
    let values = sinusoidal(0, 6, 10_000).expect("table");
    assert_eq!(values.len(), 6);
    assert_eq!(&values[..3], &[1.0, 1.0, 1.0]);
    assert_eq!(&values[3..], &[0.0, 0.0, 0.0]);
    assert!(sinusoidal(5, 0, 10_000).is_err());
    assert!(sinusoidal(5, 4, 0).is_err());
}

#[test]
fn sinusoidal_matches_canonical_half_split() {
    let as_f32 = |value: usize| f32::from(u16::try_from(value).expect("value fits u16"));
    let reference = |dim: usize, timestep: usize, max_period: usize| -> Vec<f32> {
        let half = dim / 2;
        let mut expected = vec![0.0_f32; dim];
        for index in 0..half {
            let exponent = -2.0 * as_f32(index) / as_f32(half);
            let angle = as_f32(timestep) * as_f32(max_period).powf(exponent);
            expected[index] = angle.cos();
            expected[half + index] = angle.sin();
        }
        expected
    };
    for dim in [6, 5] {
        let actual = sinusoidal(7, dim, 100).expect("table");
        let expected = reference(dim, 7, 100);
        for (slot, (got, want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "dim {dim} slot {slot}: got {got}, want {want}"
            );
        }
        if dim % 2 == 1 {
            assert_eq!(actual[dim - 1], 0.0);
        }
    }
}

#[test]
fn timestep_mlp_matches_cpu_reference() {
    let Some(device) = device() else { return };
    let embed = TimestepEmbed::new(device).expect("pipeline");
    let (embedding_dim, hidden, channels, timestep) = (4usize, 3usize, 2usize, 5usize);
    let w1 = [
        0.1_f32, 0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8, 0.9, -1.0, 0.1, 0.2,
    ];
    let w2 = [0.3_f32, -0.2, 0.1, 0.4, -0.5, 0.6];
    let weights = TimestepWeights { w1: &w1, w2: &w2 };
    let input = sinusoidal(timestep, embedding_dim, 10_000).expect("table");

    let activated: Vec<f32> = (0..hidden)
        .map(|h| {
            (0..embedding_dim)
                .map(|d| input[d] * w1[d * hidden + h])
                .sum::<f32>()
        })
        .map(|x| x / (1.0 + (-x).exp()))
        .collect();
    let expected: Vec<f32> = (0..channels)
        .map(|c| {
            (0..hidden)
                .map(|h| activated[h] * w2[h * channels + c])
                .sum::<f32>()
        })
        .collect();

    let actual = embed
        .run(timestep, &weights, embedding_dim, hidden, channels)
        .expect("gpu embed");
    assert_eq!(actual.len(), channels);
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }

    let short = TimestepWeights {
        w1: &w1[..3],
        w2: &w2,
    };
    assert!(
        embed
            .run(timestep, &short, embedding_dim, hidden, channels)
            .is_err()
    );
}
