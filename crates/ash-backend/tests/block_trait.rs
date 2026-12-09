//! Contract tests for the formal [`honkbox_ash_backend::block::Block`] trait
//! and heterogeneous chain-of-blocks dispatch (CPU-only; no GPU or checkpoints).

use honkbox_ash_backend::block::{
    Block, BoundBlock, CommandBuffer, TensorOutput, TensorView, run_chain,
};

struct DualStreamBlock;

struct DualStreamWeights<'w> {
    img_gain: &'w [f32],
    txt_gain: &'w [f32],
}

impl Block for DualStreamBlock {
    type Weights<'w> = DualStreamWeights<'w>;
    type Params = f32;
    type Error = &'static str;

    fn name(&self) -> &'static str {
        "dual_stream_swap_add"
    }

    fn dispatch(
        &self,
        weights: &Self::Weights<'_>,
        params: &Self::Params,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, Self::Error> {
        let [img, txt] = inputs else {
            return Err("dual stream expects exactly 2 input views");
        };
        if img.len() != weights.img_gain.len() || txt.len() != weights.txt_gain.len() {
            return Err("dual stream weights length mismatch");
        }
        let img_out: Vec<f32> = img
            .as_slice()
            .iter()
            .zip(weights.img_gain)
            .map(|(v, g)| v * g + *params)
            .collect();
        let txt_out: Vec<f32> = txt
            .as_slice()
            .iter()
            .zip(weights.txt_gain)
            .map(|(v, g)| v * g - *params)
            .collect();
        let outputs = vec![
            TensorOutput::new(img_out, img.dims().to_vec()),
            TensorOutput::new(txt_out, txt.dims().to_vec()),
        ];
        cmd.record(self.name(), inputs, &outputs);
        Ok(outputs)
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn multi_view_chain_threads_multiple_tensors_and_records_exact_shapes() {
    let block = DualStreamBlock;
    let w0 = DualStreamWeights {
        img_gain: &[2.0, 3.0],
        txt_gain: &[0.5, 1.5, 2.0],
    };
    let w1 = DualStreamWeights {
        img_gain: &[-1.0, 0.5],
        txt_gain: &[2.0, -1.0, 0.25],
    };
    let p0 = 0.25_f32;
    let p1 = -0.5_f32;

    let s0 = BoundBlock::new(&block, &w0, &p0);
    let s1 = BoundBlock::new(&block, &w1, &p1);
    let mut cmd = CommandBuffer::new();

    let outputs = run_chain(
        &[&s0, &s1],
        &mut cmd,
        vec![
            TensorOutput::new(vec![1.0, -2.0], vec![1, 2]),
            TensorOutput::new(vec![4.0, 2.0, -4.0], vec![1, 3]),
        ],
    )
    .expect("two-step dual-stream chain succeeds");

    // Step 0: img = [2.25, -5.75], txt = [1.75, 2.75, -8.25]
    // Step 1: img = [-2.75, -3.375], txt = [4.0, -2.25, -1.5625]
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].dims(), &[1, 2]);
    assert_eq!(outputs[1].dims(), &[1, 3]);
    assert_eq!(bits(outputs[0].as_slice()), bits(&[-2.75, -3.375]));
    assert_eq!(bits(outputs[1].as_slice()), bits(&[4.0, -2.25, -1.5625]));

    assert_eq!(cmd.len(), 2);
    assert_eq!(cmd.dispatches()[0].input_dims, vec![vec![1, 2], vec![1, 3]]);
    assert_eq!(
        cmd.dispatches()[1].output_dims,
        vec![vec![1, 2], vec![1, 3]]
    );

    cmd.clear();
    assert!(cmd.is_empty());
}

#[cfg(feature = "ash-compute")]
#[test]
fn unet_blocks_satisfy_block_and_step_contracts() {
    use honkbox_ash_backend::{
        VkError,
        block::BlockStep,
        unet_attention::{UnetAttentionBlock, UnetAttentionParams, UnetAttentionWeights},
        unet_input::{UnetInputBlock, UnetInputParams, UnetInputWeights},
    };

    fn assert_unet_input<'w, B>()
    where
        B: Block<Weights<'w> = UnetInputWeights<'w>, Params = UnetInputParams, Error = VkError>,
    {
    }

    fn assert_unet_attention<'w, B>()
    where
        B: Block<
                Weights<'w> = UnetAttentionWeights<'w>,
                Params = UnetAttentionParams,
                Error = VkError,
            >,
    {
    }

    fn assert_step<S: BlockStep<VkError>>() {}

    assert_unet_input::<'static, UnetInputBlock>();
    assert_unet_attention::<'static, UnetAttentionBlock>();
    assert_step::<BoundBlock<'static, 'static, UnetInputBlock>>();
    assert_step::<BoundBlock<'static, 'static, UnetAttentionBlock>>();
}
