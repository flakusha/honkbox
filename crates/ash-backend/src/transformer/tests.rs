use super::*;

fn cpu_layer_norm(values: &[f32], cols: usize, gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    let count = f32::from(u16::try_from(cols).expect("test cols"));
    values
        .chunks(cols)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / count;
            let variance = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / count;
            row.iter()
                .enumerate()
                .map(|(i, x)| (x - mean) / (variance + eps).sqrt() * gamma[i] + beta[i])
                .collect::<Vec<_>>()
        })
        .collect()
}

fn cpu_quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

#[test]
fn block_rejects_mismatched_weights() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => return,
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let block = TransformerBlock::new(device, 1).expect("pipeline");
    let dim = 2usize;
    let matrix = vec![0.0; dim * dim];
    let bad_matrix = vec![0.0; dim * dim + 1];
    let norm = vec![1.0; dim];
    let weights = TransformerWeights {
        wq: &bad_matrix,
        wk: &matrix,
        wv: &matrix,
        wo: &matrix,
        w1: &matrix,
        w2: &matrix,
        norm1_gamma: &norm,
        norm1_beta: &norm,
        norm2_gamma: &norm,
        norm2_beta: &norm,
        eps: 1e-5,
    };
    assert!(block.run(&[0.0; 4], &weights, 2, dim, dim).is_err());
}

#[test]
fn block_matches_pre_ln_cpu_reference() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    };
    let (seq, dim, hidden, eps) = (2usize, 2usize, 3usize, 1e-5_f32);
    let input = [0.4_f32, -0.2, 0.7, 0.1];
    let identity = [1.0_f32, 0.0, 0.0, 1.0];
    let w1 = [0.1_f32, 0.2, -0.3, 0.4, 0.5, -0.6];
    let w2 = [0.7_f32, -0.2, 0.3, 0.1, -0.1, 0.4];
    let norm1_gamma = [1.5_f32, 0.5];
    let norm1_beta = [0.1_f32, -0.1];
    let norm2_gamma = [0.7_f32, 1.3];
    let norm2_beta = [-0.2_f32, 0.3];
    let weights = TransformerWeights {
        wq: &identity,
        wk: &identity,
        wv: &identity,
        wo: &identity,
        w1: &w1,
        w2: &w2,
        norm1_gamma: &norm1_gamma,
        norm1_beta: &norm1_beta,
        norm2_gamma: &norm2_gamma,
        norm2_beta: &norm2_beta,
        eps,
    };

    // Pre-LN: both attention and MLP read normalized states, and the
    // second norm is applied before the MLP, never after the residual.
    let h1 = cpu_layer_norm(&input, dim, &norm1_gamma, &norm1_beta, eps);
    let scale = 1.0 / f32::from(u16::try_from(dim).expect("test dim")).sqrt();
    let mut attended: Vec<f32> = Vec::with_capacity(seq * dim);
    for row in 0..seq {
        let scores: Vec<f32> = (0..seq)
            .map(|col| {
                (0..dim)
                    .map(|d| h1[row * dim + d] * h1[col * dim + d])
                    .sum::<f32>()
                    * scale
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let probabilities: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let total: f32 = probabilities.iter().sum();
        for d in 0..dim {
            attended.push(
                (0..seq)
                    .map(|col| probabilities[col] / total * h1[col * dim + d])
                    .sum(),
            );
        }
    }
    let residual: Vec<f32> = input.iter().zip(&attended).map(|(a, b)| a + b).collect();
    let h2 = cpu_layer_norm(&residual, dim, &norm2_gamma, &norm2_beta, eps);
    let expanded: Vec<f32> = h2
        .chunks(dim)
        .flat_map(|row| {
            (0..hidden)
                .map(|h| row[0] * w1[h] + row[1] * w1[hidden + h])
                .collect::<Vec<_>>()
        })
        .collect();
    let fed: Vec<f32> = expanded
        .chunks(hidden)
        .flat_map(|row| {
            let activated: Vec<f32> = row.iter().map(|x| cpu_quick_gelu(*x)).collect();
            (0..dim)
                .map(|d| (0..hidden).map(|h| activated[h] * w2[h * dim + d]).sum())
                .collect::<Vec<_>>()
        })
        .collect();
    let expected: Vec<f32> = residual.iter().zip(&fed).map(|(a, b)| a + b).collect();

    let block = TransformerBlock::new(device, 1).expect("pipeline");
    let actual = block
        .run(&input, &weights, seq, dim, hidden)
        .expect("gpu block");
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-3, "got {got}, want {want}");
    }
}
