use super::*;

fn cpu_group_norm(
    values: &[f32],
    gamma: &[f32],
    beta: &[f32],
    shape: GroupNormShape,
    eps: f32,
) -> Vec<f32> {
    let spatial = shape.height * shape.width;
    let cpg = shape.channels / shape.groups;
    let count = f32::from(u16::try_from(cpg * spatial).expect("test group size"));
    let mut out = vec![0.0; values.len()];
    for n in 0..shape.batch {
        for group in 0..shape.groups {
            let mut mean = 0.0;
            for c in group * cpg..(group + 1) * cpg {
                for s in 0..spatial {
                    mean += values[(n * shape.channels + c) * spatial + s];
                }
            }
            mean /= count;
            let mut variance = 0.0;
            for c in group * cpg..(group + 1) * cpg {
                for s in 0..spatial {
                    let delta = values[(n * shape.channels + c) * spatial + s] - mean;
                    variance += delta * delta;
                }
            }
            variance /= count;
            let inv_std = 1.0 / (variance + eps).sqrt();
            for c in group * cpg..(group + 1) * cpg {
                for s in 0..spatial {
                    let index = (n * shape.channels + c) * spatial + s;
                    out[index] = (values[index] - mean) * inv_std * gamma[c] + beta[c];
                }
            }
        }
    }
    out
}

#[test]
fn group_norm_rejects_bad_shapes() {
    let shape = GroupNormShape {
        batch: 1,
        channels: 4,
        height: 2,
        width: 2,
        groups: 2,
    };
    let values = vec![0.0; 16];
    let gamma = vec![1.0; 4];
    let beta = vec![0.0; 4];
    assert!(validate(&values, &gamma, &beta, shape).is_ok());
    assert!(
        validate(
            &values,
            &gamma,
            &beta,
            GroupNormShape { groups: 3, ..shape }
        )
        .is_err()
    );
    assert!(validate(&values, &gamma, &beta[..3], shape).is_err());
}

#[test]
fn group_norm_dispatches_on_vulkan_device() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let shape = GroupNormShape {
        batch: 1,
        channels: 4,
        height: 2,
        width: 2,
        groups: 2,
    };
    let value = |i: usize| f32::from(u8::try_from(i % 13).expect("0..13")) * 0.375 - 2.0;
    let values: Vec<f32> = (0..16).map(value).collect();
    let gamma = vec![0.5_f32, 1.0, 1.5, 2.0];
    let beta = vec![0.1_f32, -0.1, 0.2, -0.2];

    let kernel = GroupNorm::new(device).expect("pipeline creation");
    let actual = kernel
        .run(&values, &gamma, &beta, shape, 1e-5)
        .expect("gpu dispatch");
    let expected = cpu_group_norm(&values, &gamma, &beta, shape, 1e-5);
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}
