use super::*;
use crate::VkError;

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
fn fused_qkv_splits_into_three_projections() {
    let Some(device) = device() else { return };
    let (rows, in_dim, out_dim) = (2usize, 3usize, 2usize);
    let input = [0.1_f32, -0.2, 0.3, 0.4, 0.5, -0.6];
    // [parts*out_dim, in_dim] rows are q0,q1,k0,k1,v0,v1.
    let weight = [
        0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, -0.1, -0.2, -0.3, 0.2, -0.4, 0.6, 0.5,
        0.3, 0.1,
    ];
    let parts = FusedQkv::new(Arc::clone(&device))
        .expect("fused")
        .run(&input, &weight, rows, in_dim, out_dim, 3)
        .expect("run");
    assert_eq!(parts.len(), 3);
    let plain = MatMul::new(device).expect("matmul");
    for (index, expected) in weight.chunks(out_dim * in_dim).enumerate() {
        // Convert [out, in] to [in, out] for the plain matmul.
        let mut rhs = vec![0.0_f32; in_dim * out_dim];
        for out in 0..out_dim {
            for into in 0..in_dim {
                rhs[into * out_dim + out] = expected[out * in_dim + into];
            }
        }
        let want = plain
            .run(&input, &rhs, rows, in_dim, out_dim)
            .expect("plain");
        assert_eq!(parts[index].len(), want.len());
        for (got, value) in parts[index].iter().zip(&want) {
            assert!(
                (got - value).abs() < 1e-6,
                "part {index}: got {got}, want {value}"
            );
        }
    }
}

#[test]
fn fused_qkv_rejects_wrong_weight_length() {
    let Some(device) = device() else { return };
    assert!(
        FusedQkv::new(device)
            .expect("fused")
            .run(&[1.0, 2.0], &[0.5], 2, 2, 2, 3)
            .is_err()
    );
}

#[test]
fn fused_qkv_bias_keeps_key_before_value() {
    let Some(device) = device() else { return };
    let fused = FusedQkv::new(device).expect("fused");
    // Rows: k0,k1,v0,v1. K is identity; V swaps the two inputs.
    let weight = [1.0_f32, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let bias = [0.1_f32, 0.2, 0.3, 0.4];
    let parts = fused
        .run_with_bias(&[1.0_f32, 2.0], &weight, Some(&bias), 1, 2, 2, 2)
        .expect("biased run");
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0], vec![1.1_f32, 2.2]);
    assert_eq!(parts[1], vec![2.3_f32, 1.4]);
}

#[test]
fn cross_attention_matches_manual_decomposition() {
    let Some(device) = device() else { return };
    let (query_rows, context_rows, dim) = (2usize, 3usize, 2usize);
    let hidden = [0.1_f32, -0.2, 0.3, 0.4];
    let context = [0.5_f32, 0.1, -0.3, 0.2, 0.4, -0.1];
    let wq = [0.1_f32, 0.2, -0.3, 0.4];
    // [2*dim, dim] rows: k0,k1,v0,v1.
    let wkv = [0.5_f32, -0.1, 0.2, 0.3, -0.2, 0.4, 0.1, -0.3];
    let wo = [0.2_f32, 0.1, -0.1, 0.3];
    let weights = CrossAttentionWeights {
        wq: &wq,
        wkv: &wkv,
        wo: &wo,
    };
    let shape = CrossAttentionShape {
        query_rows,
        context_rows,
        dim,
        context_dim: dim,
        heads: 1,
    };
    let actual = CrossAttention::new(Arc::clone(&device))
        .expect("cross")
        .run(&hidden, &context, &weights, shape)
        .expect("run");

    let fused = FusedQkv::new(Arc::clone(&device))
        .expect("fused")
        .run(&context, &wkv, context_rows, dim, dim, 2)
        .expect("fused run");
    let key = &fused[0];
    let value = &fused[1];
    let plain = MatMul::new(Arc::clone(&device)).expect("matmul");
    let k_t = Transpose::new(Arc::clone(&device))
        .expect("transpose")
        .run(key, context_rows, dim)
        .expect("transpose run");
    let q = plain.run(&hidden, &wq, query_rows, dim, dim).expect("q");
    let attended = Attention::new(Arc::clone(&device))
        .expect("attention")
        .run(
            &q,
            &k_t,
            value,
            AttentionShape {
                seq_q: query_rows,
                seq_k: context_rows,
                head_dim: dim,
                value_dim: dim,
                heads: 1,
            },
        )
        .expect("attention run");
    let projected = plain
        .run(&attended, &wo, query_rows, dim, dim)
        .expect("project");
    let expected = ElementwiseAdd::new(device)
        .expect("add")
        .run(&hidden, &projected)
        .expect("add run");
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
}
