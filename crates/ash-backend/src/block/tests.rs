use super::*;

struct AffineWeights<'w> {
    scale: &'w [f32],
    bias: &'w [f32],
}

struct AffineBlock;

impl Block for AffineBlock {
    type Weights<'w> = AffineWeights<'w>;
    type Params = ();
    type Error = String;

    fn name(&self) -> &'static str {
        "synthetic_affine"
    }

    fn dispatch(
        &self,
        weights: &Self::Weights<'_>,
        _params: &Self::Params,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, Self::Error> {
        let [input] = inputs else {
            return Err(format!("expected 1 input, got {}", inputs.len()));
        };
        if input.len() != weights.scale.len() || input.len() != weights.bias.len() {
            return Err("affine weight length mismatch".into());
        }
        let data: Vec<f32> = input
            .as_slice()
            .iter()
            .zip(weights.scale)
            .zip(weights.bias)
            .map(|((x, s), b)| x * s + b)
            .collect();
        let outputs = vec![TensorOutput::new(data, input.dims().to_vec())];
        cmd.record(self.name(), inputs, &outputs);
        Ok(outputs)
    }
}

struct ResidualBiasBlock;

impl Block for ResidualBiasBlock {
    type Weights<'w> = &'w [f32];
    type Params = f32;
    type Error = String;

    fn name(&self) -> &'static str {
        "synthetic_residual"
    }

    fn dispatch(
        &self,
        weights: &Self::Weights<'_>,
        params: &Self::Params,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, Self::Error> {
        let [input] = inputs else {
            return Err(format!("expected 1 input, got {}", inputs.len()));
        };
        if input.len() != weights.len() {
            return Err("residual weight length mismatch".into());
        }
        let data: Vec<f32> = input
            .as_slice()
            .iter()
            .zip(*weights)
            .map(|(x, w)| x + w * *params)
            .collect();
        let outputs = vec![TensorOutput::new(data, input.dims().to_vec())];
        cmd.record(self.name(), inputs, &outputs);
        Ok(outputs)
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn tensor_view_validates_shape_and_overflow() {
    let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let dims = [1_usize, 2, 1, 3];
    let view = TensorView::new(&data, &dims).expect("matching shape");
    assert_eq!(view.len(), 6);
    assert!(!view.is_empty());
    assert_eq!(view.dims(), &dims);
    assert_eq!(bits(view.as_slice()), bits(&data));

    assert!(TensorView::new(&data, &[1, 2, 2, 2]).is_none());
    assert!(TensorView::new(&data, &[usize::MAX, 2]).is_none());

    let empty = TensorView::new(&[], &[]).expect("empty shape matches empty slice");
    assert!(empty.is_empty());
}

#[test]
fn heterogeneous_chain_matches_direct_composition_and_records_order() {
    let affine = AffineBlock;
    let residual = ResidualBiasBlock;
    let scale = [2.0_f32, -0.5, 1.5, 0.25];
    let bias = [0.5_f32, 1.0, -0.25, 0.75];
    let affine_w = AffineWeights {
        scale: &scale,
        bias: &bias,
    };
    let res_w: &[f32] = &[0.1_f32, -0.2, 0.3, -0.4];
    let gain = 2.0_f32;

    let step0 = BoundBlock::new(&affine, &affine_w, &());
    let step1 = BoundBlock::new(&residual, &res_w, &gain);

    let input = vec![1.0_f32, 4.0, -2.0, 8.0];
    let dims = vec![1_usize, 2, 1, 2];
    let expected: Vec<f32> = input
        .iter()
        .enumerate()
        .map(|(i, x)| (x * scale[i] + bias[i]) + res_w[i] * gain)
        .collect();

    let mut cmd = CommandBuffer::new();
    let outputs = run_chain(
        &[&step0, &step1],
        &mut cmd,
        vec![TensorOutput::new(input, dims.clone())],
    )
    .expect("chain succeeds");

    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].dims(), dims.as_slice());
    assert_eq!(bits(outputs[0].as_slice()), bits(&expected));

    assert_eq!(cmd.len(), 2);
    assert_eq!(cmd.dispatches()[0].block, "synthetic_affine");
    assert_eq!(cmd.dispatches()[0].input_dims, vec![dims.clone()]);
    assert_eq!(cmd.dispatches()[0].output_dims, vec![dims.clone()]);
    assert_eq!(cmd.dispatches()[1].block, "synthetic_residual");
    assert_eq!(cmd.dispatches()[1].input_dims, vec![dims.clone()]);
    assert_eq!(cmd.dispatches()[1].output_dims, vec![dims]);
}

#[test]
fn chain_stops_on_first_error_without_running_later_blocks() {
    let affine = AffineBlock;
    let residual = ResidualBiasBlock;
    let bad_w = AffineWeights {
        scale: &[1.0_f32],
        bias: &[0.0_f32],
    };
    let res_w: &[f32] = &[0.0_f32; 4];
    let gain = 1.0_f32;

    let step0 = BoundBlock::new(&affine, &bad_w, &());
    let step1 = BoundBlock::new(&residual, &res_w, &gain);
    let mut cmd = CommandBuffer::new();
    let err = run_chain(
        &[&step0, &step1],
        &mut cmd,
        vec![TensorOutput::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4])],
    )
    .expect_err("shape mismatch must fail");

    assert_eq!(err, "affine weight length mismatch");
    assert!(cmd.is_empty());
}
