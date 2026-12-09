//! Formal `Block` trait for chain-of-blocks dispatch.
//!
//! Attribution: chain-of-blocks dispatch pattern from `JustVugg/colibri`
//! (Apache-2.0 — `qwenimage_chain.h` DiT dispatch). Method: white-room;
//! honkbox-original trait over existing traversal without copied upstream code.

/// Compute the element count for a tensor shape, returning `None` on overflow.
pub fn element_count(dims: &[usize]) -> Option<usize> {
    if dims.is_empty() {
        return Some(0);
    }
    dims.iter()
        .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
}

/// Read-only view over a flat row-major `f32` tensor and its dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorView<'a> {
    data: &'a [f32],
    dims: &'a [usize],
}

impl<'a> TensorView<'a> {
    /// Construct a validated tensor view whose `dims` product equals `data.len()`.
    pub fn new(data: &'a [f32], dims: &'a [usize]) -> Option<Self> {
        let expected = element_count(dims)?;
        if data.len() != expected {
            return None;
        }
        Some(Self { data, dims })
    }

    /// Construct an unchecked view so downstream blocks can emit their own
    /// shape-mismatch diagnostics on invalid inputs.
    pub fn from_raw(data: &'a [f32], dims: &'a [usize]) -> Self {
        Self { data, dims }
    }

    /// Underlying flat row-major `f32` slice.
    pub fn as_slice(&self) -> &'a [f32] {
        self.data
    }

    /// Tensor dimensions in layout order (e.g. `[batch, channels, height, width]`).
    pub fn dims(&self) -> &'a [usize] {
        self.dims
    }

    /// Number of scalar `f32` elements in this view.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the underlying slice has zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Owned `f32` tensor produced by a [`Block`] dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorOutput {
    data: Vec<f32>,
    dims: Vec<usize>,
}

impl TensorOutput {
    /// Wrap an owned flat buffer and its layout dimensions.
    pub fn new(data: Vec<f32>, dims: Vec<usize>) -> Self {
        Self { data, dims }
    }

    /// Borrow the flat row-major `f32` output slice.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Layout dimensions of this output tensor.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Number of scalar `f32` elements in this output.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether this output buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Consume the wrapper and return the flat `Vec<f32>`.
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }

    /// Borrow this output as a [`TensorView`] for the next block in a chain.
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            data: &self.data,
            dims: &self.dims,
        }
    }
}

/// One block dispatch recorded on a [`CommandBuffer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchRecord {
    /// Stable block identifier from [`Block::name`].
    pub block: &'static str,
    /// Input tensor dimensions supplied to the block.
    pub input_dims: Vec<Vec<usize>>,
    /// Output tensor dimensions produced by the block.
    pub output_dims: Vec<Vec<usize>>,
}

/// Chain-of-blocks execution context threaded through [`Block::dispatch`].
///
/// Current Vulkan kernels submit synchronously per op; this buffer records
/// dispatch order and tensor geometry through a chain without altering kernel
/// submission or numerics, and anchors future batched command recording.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CommandBuffer {
    dispatches: Vec<DispatchRecord>,
}

impl CommandBuffer {
    /// Create an empty command buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one completed block dispatch.
    pub fn record(
        &mut self,
        block: &'static str,
        inputs: &[TensorView<'_>],
        outputs: &[TensorOutput],
    ) {
        self.dispatches.push(DispatchRecord {
            block,
            input_dims: inputs.iter().map(|view| view.dims().to_vec()).collect(),
            output_dims: outputs.iter().map(|out| out.dims().to_vec()).collect(),
        });
    }

    /// Ordered dispatch records captured so far.
    pub fn dispatches(&self) -> &[DispatchRecord] {
        &self.dispatches
    }

    /// Number of dispatches recorded.
    pub fn len(&self) -> usize {
        self.dispatches.len()
    }

    /// Whether no dispatches have been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.dispatches.is_empty()
    }

    /// Clear all recorded dispatches for reuse.
    pub fn clear(&mut self) {
        self.dispatches.clear();
    }
}

/// Formal block contract for chain-of-blocks dispatch:
/// weights view in, command buffer plus tensor views through, outputs out.
pub trait Block {
    /// Borrowed view over caller-supplied block weights.
    type Weights<'w>;
    /// Non-weight hyperparameters and geometry (shape, epsilon, etc.).
    type Params;
    /// Error returned when validation or execution fails.
    type Error;

    /// Stable name recorded on the [`CommandBuffer`].
    fn name(&self) -> &'static str;

    /// Execute one block over borrowed input tensor views, recording the
    /// dispatch on `cmd` and returning owned output tensors.
    fn dispatch(
        &self,
        weights: &Self::Weights<'_>,
        params: &Self::Params,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, Self::Error>;
}

/// A [`Block`] paired with its borrowed weights view and parameters for
/// heterogeneous chain dispatch.
pub struct BoundBlock<'a, 'w, B: Block>
where
    B: 'a,
    B::Weights<'w>: 'a,
    B::Params: 'a,
{
    /// Underlying block instance.
    pub block: &'a B,
    /// Borrowed weights view for this invocation.
    pub weights: &'a B::Weights<'w>,
    /// Hyperparameters and geometry for this invocation.
    pub params: &'a B::Params,
}

impl<'a, 'w, B: Block> BoundBlock<'a, 'w, B>
where
    B: 'a,
    B::Weights<'w>: 'a,
    B::Params: 'a,
{
    /// Bind a block to its weights view and parameters.
    pub fn new(block: &'a B, weights: &'a B::Weights<'w>, params: &'a B::Params) -> Self {
        Self {
            block,
            weights,
            params,
        }
    }
}

/// Object-safe step interface enabling heterogeneous chain-of-blocks execution
/// across different [`Block`] implementations (UNet, DiT, decoder).
pub trait BlockStep<E> {
    /// Stable block identifier for this step.
    fn name(&self) -> &'static str;

    /// Execute this step against borrowed input views, recording into `cmd`.
    fn step(
        &self,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, E>;
}

impl<'a, 'w, B: Block> BlockStep<B::Error> for BoundBlock<'a, 'w, B>
where
    B: 'a,
    B::Weights<'w>: 'a,
    B::Params: 'a,
{
    fn name(&self) -> &'static str {
        self.block.name()
    }

    fn step(
        &self,
        cmd: &mut CommandBuffer,
        inputs: &[TensorView<'_>],
    ) -> Result<Vec<TensorOutput>, B::Error> {
        self.block.dispatch(self.weights, self.params, cmd, inputs)
    }
}

/// Execute a heterogeneous chain of bound blocks in order, passing each step's
/// outputs as borrowed [`TensorView`]s into the next step.
pub fn run_chain<E>(
    steps: &[&dyn BlockStep<E>],
    cmd: &mut CommandBuffer,
    initial: Vec<TensorOutput>,
) -> Result<Vec<TensorOutput>, E> {
    let mut current = initial;
    for step in steps {
        let next = {
            let views: Vec<TensorView<'_>> = current.iter().map(TensorOutput::as_view).collect();
            step.step(cmd, &views)?
        };
        current = next;
    }
    Ok(current)
}

#[cfg(test)]
#[path = "block/tests.rs"]
mod tests;
