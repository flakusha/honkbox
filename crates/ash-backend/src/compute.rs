//! Shared Vulkan compute scaffold plus the first elementwise kernel.
//!
//! `Kernel` owns the shader, pipeline, descriptor set and command buffer;
//! each op only validates, uploads, dispatches and decodes. All Vulkan calls
//! go through [`crate::raw`], so unsafe stays confined to that module.
//!
//! ponytail: host-visible buffers for every binding — no staging or
//! device-local memory yet; add those when transfer throughput matters.

use crate::{VkError, device::CapacityRequirements, device::VulkanDevice, raw};
use ash::vk;
use std::borrow::Borrow;
use std::sync::{Arc, Mutex};

const SPIRV_MAGIC: u32 = 0x0723_0203;
/// `local_size_x` of `shaders/elementwise_add.comp`.
const ELEMENTWISE_LOCAL_SIZE: u32 = 64;

pub(crate) static ELEMENTWISE_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/elementwise_add.spv"));
pub(crate) static MATMUL_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/matmul.spv"));
pub(crate) static MATMUL_NT_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_nt.spv"));
pub(crate) static MATMUL_IQ4_XS_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_iq4_xs.spv"));
pub(crate) static MATMUL_Q8_0_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_q8_0.spv"));
#[cfg(feature = "shader-q4k")]
pub(crate) static MATMUL_Q4K_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_q4k.spv"));
#[cfg(feature = "shader-q6k")]
pub(crate) static MATMUL_Q6K_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_q6k.spv"));
#[cfg(feature = "shader-q5k")]
pub(crate) static MATMUL_Q5K_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_q5k.spv"));
#[cfg(feature = "shader-f16-storage")]
pub(crate) static MATMUL_F16_STORAGE_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/matmul_f16_storage.spv"));
#[cfg(feature = "coopmat")]
pub(crate) static COOPMAT_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/coopmat_matmul.spv"));
#[cfg(feature = "coopmat")]
pub(crate) static COOPMAT_ID_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/coopmat_matmul_id.spv"));
#[cfg(feature = "coopmat")]
pub(crate) static COOPMAT_GROUPED_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/coopmat_grouped_matmul.spv"));
#[cfg(feature = "coopmat")]
pub(crate) static COOPMAT_GROUPED_ID_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/coopmat_grouped_matmul_id.spv"));
pub(crate) static SOFTMAX_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/softmax.spv"));
pub(crate) static MASKED_ATTENTION_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/masked_attention.spv"));
pub(crate) static MASKED_ATTENTION_F16_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/masked_attention_f16.spv"));
pub(crate) static MASKED_ATTENTION_Q8_0_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/masked_attention_q8_0.spv"));
pub(crate) static LAYER_NORM_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/layer_norm.spv"));
pub(crate) static CONV2D_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/conv2d.spv"));
pub(crate) static SILU_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/silu.spv"));
pub(crate) static LEAKY_RELU_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/leaky_relu.spv"));
pub(crate) static GROUP_NORM_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/group_norm.spv"));
pub(crate) static CONV_TRANSPOSE_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/conv_transpose.spv"));
pub(crate) static DDIM_STEP_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ddim_step.spv"));
pub(crate) static CFG_GUIDANCE_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/cfg_guidance.spv"));
pub(crate) static EMBEDDING_GATHER_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/embedding_gather.spv"));
pub(crate) static GELU_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gelu.spv"));
pub(crate) static QUICK_GELU_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gelu_quick.spv"));
pub(crate) static TRANSPOSE_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/transpose.spv"));
pub(crate) static RMS_NORM_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm.spv"));
pub(crate) static ROPE_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rope.spv"));
pub(crate) static SWIGLU_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/swiglu.spv"));
pub(crate) static SHORT_CONV_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/short_conv.spv"));
pub(crate) static GDN_SCAN_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gdn_scan.spv"));
pub(crate) static DEQUANT_Q8_0_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/dequant_q8_0.spv"));

/// Reinterpret a little-endian SPIR-V byte stream as Vulkan words.
pub(crate) fn spirv_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "SPIR-V must be word-aligned");
    let (words, trailing) = bytes.as_chunks::<4>();
    assert!(trailing.is_empty(), "SPIR-V must be word-aligned");
    let words: Vec<u32> = words.iter().map(|c| u32::from_le_bytes(*c)).collect();
    assert_eq!(
        words.first(),
        Some(&SPIRV_MAGIC),
        "build.rs must embed SPIR-V"
    );
    words
}

pub(crate) fn f32_bytes(values: &[f32]) -> &[u8] {
    crate::raw::f32_as_bytes(values)
}

/// Decode a GPU output buffer into f32 values.
pub(crate) fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(
        bytes.len() % size_of::<f32>(),
        0,
        "f32 output is word-aligned"
    );
    bytes
        .as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Borrowed or owned device handle for a [`GpuBuffer`].
///
/// The borrowing variant keeps every existing call site unchanged; the
/// owning variant lets a buffer outlive the constructor's borrow (weight
/// residency in the LLM path).
enum DeviceHandle<'a> {
    Borrowed(&'a VulkanDevice),
    Owned(Arc<VulkanDevice>),
}

impl DeviceHandle<'_> {
    fn get(&self) -> &VulkanDevice {
        match self {
            Self::Borrowed(device) => device,
            Self::Owned(device) => device,
        }
    }
}

/// A host-visible storage buffer, bound and uploaded on construction.
pub(crate) struct GpuBuffer<'a> {
    device: DeviceHandle<'a>,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    /// Whole allocation size in bytes.
    len: u64,
}

impl<'a> GpuBuffer<'a> {
    pub(crate) fn new(device: &'a VulkanDevice, bytes: &[u8]) -> Result<Self, VkError> {
        Self::with_device(DeviceHandle::Borrowed(device), bytes)
    }

    /// Owning constructor: the buffer keeps `device` alive, so it can be
    /// stored (`GpuBuffer<'static>`) and reused across dispatches.
    pub(crate) fn resident(device: Arc<VulkanDevice>, bytes: &[u8]) -> Result<Self, VkError> {
        Self::with_device(DeviceHandle::Owned(device), bytes)
    }

    fn with_device(device: DeviceHandle<'a>, bytes: &[u8]) -> Result<Self, VkError> {
        let vulkan = device.get();
        let size =
            u64::try_from(bytes.len()).map_err(|_| VkError::Device("buffer too large".into()))?;
        let buffer =
            raw::create_buffer(vulkan.logical(), size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let requirements = raw::buffer_memory_requirements(vulkan.logical(), buffer);
        let properties =
            raw::physical_device_memory_properties(vulkan.instance(), vulkan.physical());
        let type_index = (0..properties.memory_type_count).find(|&i| {
            let index = usize::try_from(i).expect("memory type index fits usize");
            let kind = properties.memory_types[index];
            requirements.memory_type_bits & (1u32 << i) != 0
                && kind.property_flags.contains(
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
        });
        let Some(type_index) = type_index else {
            raw::destroy_buffer(vulkan.logical(), buffer);
            return Err(VkError::InsufficientCapacity {
                capability: "hostVisibleCoherentMemory",
                required: 1,
                available: 0,
            });
        };
        let memory = raw::allocate_memory(vulkan.logical(), requirements.size, type_index)?;
        if let Err(error) = raw::bind_buffer_memory(vulkan.logical(), buffer, memory, 0) {
            raw::free_memory(vulkan.logical(), memory);
            raw::destroy_buffer(vulkan.logical(), buffer);
            return Err(error);
        }
        if let Err(error) = raw::write_host_memory(vulkan.logical(), memory, bytes) {
            raw::free_memory(vulkan.logical(), memory);
            raw::destroy_buffer(vulkan.logical(), buffer);
            return Err(error);
        }
        Ok(Self {
            device,
            buffer,
            memory,
            len: size,
        })
    }

    /// Allocate a resident buffer of `len` zero bytes.
    pub(crate) fn resident_zeroed(device: Arc<VulkanDevice>, len: usize) -> Result<Self, VkError> {
        Self::resident(device, &vec![0u8; len])
    }

    /// Overwrite the buffer contents. `bytes.len()` must not exceed the
    /// allocation size (caller tracks capacity).
    pub(crate) fn write(&self, bytes: &[u8]) -> Result<(), VkError> {
        raw::write_host_memory(self.device.get().logical(), self.memory, bytes)
    }

    /// Overwrite `bytes` starting `offset` bytes into the allocation.
    pub(crate) fn write_at(&self, offset: usize, bytes: &[u8]) -> Result<(), VkError> {
        raw::write_host_memory_at(
            self.device.get().logical(),
            self.memory,
            self.len,
            offset,
            bytes,
        )
    }
}

impl Drop for GpuBuffer<'_> {
    fn drop(&mut self) {
        // Child-first: the buffer must not outlive its allocation.
        let device = self.device.get().logical();
        raw::destroy_buffer(device, self.buffer);
        raw::free_memory(device, self.memory);
    }
}

/// Reusable pipeline for a four-binding storage-buffer shader.
///
/// Binding 2 is the output in both current shaders; binding 3 carries shape
/// metadata (element count or matrix dimensions). At most one dispatch may
/// run at a time because the descriptor set and command buffer are reused.
pub(crate) struct Kernel {
    dispatch_lock: Mutex<()>,
    pub(crate) device: Arc<VulkanDevice>,
    module: vk::ShaderModule,
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    command_pool: vk::CommandPool,
    command: vk::CommandBuffer,
}

impl Kernel {
    pub(crate) fn new(device: Arc<VulkanDevice>, words: &[u32]) -> Result<Self, VkError> {
        let module = raw::create_shader_module(device.logical(), words)?;
        let layout = match raw::create_descriptor_set_layout(device.logical()) {
            Ok(layout) => layout,
            Err(e) => {
                raw::destroy_shader_module(device.logical(), module);
                return Err(e);
            }
        };
        let pipeline_layout = match raw::create_pipeline_layout(device.logical(), layout) {
            Ok(layout) => layout,
            Err(e) => {
                raw::destroy_descriptor_set_layout(device.logical(), layout);
                raw::destroy_shader_module(device.logical(), module);
                return Err(e);
            }
        };
        let cache = device.pipeline_cache();
        let seeded = device.pipeline_cache_seeded();
        let created = crate::pipeline_cache::timed(
            crate::pipeline_cache::kernel_name(words),
            words.len(),
            seeded,
            || raw::create_compute_pipeline_from(device.logical(), module, pipeline_layout, cache),
        );
        let pipeline = match created {
            Ok(pipeline) => pipeline,
            Err(e) => {
                raw::destroy_pipeline_layout(device.logical(), pipeline_layout);
                raw::destroy_descriptor_set_layout(device.logical(), layout);
                raw::destroy_shader_module(device.logical(), module);
                return Err(e);
            }
        };
        let pool = match raw::create_descriptor_pool(device.logical()) {
            Ok(pool) => pool,
            Err(e) => {
                Self::destroy_pipeline(&device, pipeline, pipeline_layout, layout, module);
                return Err(e);
            }
        };
        let set = match raw::allocate_descriptor_set(device.logical(), pool, layout) {
            Ok(set) => set,
            Err(e) => {
                raw::destroy_descriptor_pool(device.logical(), pool);
                Self::destroy_pipeline(&device, pipeline, pipeline_layout, layout, module);
                return Err(e);
            }
        };
        let command_pool =
            match raw::create_command_pool(device.logical(), device.compute_queue_family()) {
                Ok(pool) => pool,
                Err(e) => {
                    raw::destroy_descriptor_pool(device.logical(), pool);
                    Self::destroy_pipeline(&device, pipeline, pipeline_layout, layout, module);
                    return Err(e);
                }
            };
        let command = match raw::allocate_command_buffer(device.logical(), command_pool) {
            Ok(command) => command,
            Err(e) => {
                raw::destroy_command_pool(device.logical(), command_pool);
                raw::destroy_descriptor_pool(device.logical(), pool);
                Self::destroy_pipeline(&device, pipeline, pipeline_layout, layout, module);
                return Err(e);
            }
        };
        device.persist_pipeline_cache();
        Ok(Self {
            dispatch_lock: Mutex::new(()),
            device,
            module,
            layout,
            pipeline_layout,
            pipeline,
            pool,
            set,
            command_pool,
            command,
        })
    }

    fn destroy_pipeline(
        device: &VulkanDevice,
        pipeline: vk::Pipeline,
        pipeline_layout: vk::PipelineLayout,
        layout: vk::DescriptorSetLayout,
        module: vk::ShaderModule,
    ) {
        raw::destroy_pipeline(device.logical(), pipeline);
        raw::destroy_pipeline_layout(device.logical(), pipeline_layout);
        raw::destroy_descriptor_set_layout(device.logical(), layout);
        raw::destroy_shader_module(device.logical(), module);
    }

    /// Bind four buffers, dispatch, fence-wait, read output.
    ///
    /// Buffers are taken by value or by reference (`Borrow`), so a caller
    /// holding a resident buffer can dispatch it without moving it.
    pub(crate) fn dispatch<'b, B: Borrow<GpuBuffer<'b>>>(
        &self,
        buffers: &[B],
        sizes: [u64; 4],
        output: usize,
        output_len: usize,
        workgroups: [u32; 3],
    ) -> Result<Vec<u8>, VkError> {
        self.dispatch_slices(buffers, &sizes, output, output_len, workgroups)
    }

    /// Five-binding variant for grouped coopmat (extra scale table).
    #[cfg(feature = "coopmat")]
    pub(crate) fn dispatch5<'b, B: Borrow<GpuBuffer<'b>>>(
        &self,
        buffers: &[B],
        sizes: [u64; 5],
        output: usize,
        output_len: usize,
        workgroups: [u32; 3],
    ) -> Result<Vec<u8>, VkError> {
        self.dispatch_slices(buffers, &sizes, output, output_len, workgroups)
    }

    fn dispatch_slices<'b, B: Borrow<GpuBuffer<'b>>>(
        &self,
        buffers: &[B],
        sizes: &[u64],
        output: usize,
        output_len: usize,
        workgroups: [u32; 3],
    ) -> Result<Vec<u8>, VkError> {
        let _guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(buffers.len(), sizes.len(), "one size per binding");
        assert!(output < buffers.len(), "output binding must exist");
        let handles: Vec<_> = buffers
            .iter()
            .map(|buffer| buffer.borrow().buffer)
            .collect();
        raw::write_storage_descriptors(self.device.logical(), self.set, &handles, sizes);
        raw::reset_command_buffer(self.device.logical(), self.command)?;
        raw::record_dispatch(
            self.device.logical(),
            self.command,
            self.pipeline,
            self.pipeline_layout,
            self.set,
            workgroups,
        )?;
        let fence = raw::create_fence(self.device.logical())?;
        let submitted = raw::submit_and_wait(
            self.device.logical(),
            self.device.compute_queue(),
            self.command,
            fence,
        );
        raw::destroy_fence(self.device.logical(), fence);
        submitted?;
        raw::read_host_memory(
            self.device.logical(),
            buffers[output].borrow().memory,
            output_len,
        )
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let device = self.device.logical();
        raw::destroy_command_pool(device, self.command_pool);
        raw::destroy_descriptor_pool(device, self.pool);
        raw::destroy_pipeline(device, self.pipeline);
        raw::destroy_pipeline_layout(device, self.pipeline_layout);
        raw::destroy_descriptor_set_layout(device, self.layout);
        raw::destroy_shader_module(device, self.module);
    }
}

/// Reusable Vulkan pipeline for `result[i] = lhs[i] + rhs[i]`.
pub struct ElementwiseAdd {
    kernel: Kernel,
}

impl ElementwiseAdd {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(ELEMENTWISE_SPIRV))?,
        })
    }

    /// Dispatch the add on the device's compute queue and return the result.
    ///
    /// Rejects empty and unequal-length inputs; element count is passed to the
    /// shader so a non-multiple of the local size does not write out of bounds.
    pub fn run(&self, lhs: &[f32], rhs: &[f32]) -> Result<Vec<f32>, VkError> {
        if lhs.is_empty() || lhs.len() != rhs.len() {
            return Err(VkError::Device(
                "elementwise_add: inputs must be non-empty and equal length".into(),
            ));
        }
        let count = u32::try_from(lhs.len())
            .map_err(|_| VkError::Device("elementwise_add: too many elements".into()))?;
        let byte_len = lhs
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("elementwise_add: byte length overflow".into()))?;
        let local_size = usize::try_from(ELEMENTWISE_LOCAL_SIZE).expect("64 fits usize");
        let workgroups = u32::try_from(lhs.len().div_ceil(local_size))
            .map_err(|_| VkError::Device("elementwise_add: too many workgroups".into()))?;
        let byte_len_u64 = u64::try_from(byte_len)
            .map_err(|_| VkError::Device("elementwise_add: buffer too large".into()))?;

        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: byte_len_u64,
            ..CapacityRequirements::default()
        })?;

        let left = GpuBuffer::new(&self.kernel.device, f32_bytes(lhs))?;
        let right = GpuBuffer::new(&self.kernel.device, f32_bytes(rhs))?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; byte_len])?;
        let length = GpuBuffer::new(&self.kernel.device, &count.to_le_bytes())?;
        let bytes = self.kernel.dispatch(
            &[left, right, output, length],
            [byte_len_u64, byte_len_u64, byte_len_u64, 4],
            2,
            byte_len,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&bytes))
    }

    /// Add a row-wise bias: `result[row * bias.len() + i] = values[…] + bias[i]`.
    ///
    /// ponytail: the bias is repeated on the host before the existing kernel
    /// runs; no second shader for a few thousand floats. Add a broadcast
    /// shader when profiling shows the copy matters.
    pub fn run_broadcast(&self, values: &[f32], bias: &[f32]) -> Result<Vec<f32>, VkError> {
        if bias.is_empty() || !values.len().is_multiple_of(bias.len()) {
            return Err(VkError::Device(
                "elementwise_add: bias must be non-empty and divide the value count".into(),
            ));
        }
        let repeats = values.len() / bias.len();
        let mut expanded = Vec::with_capacity(values.len());
        for _ in 0..repeats {
            expanded.extend_from_slice(bias);
        }
        self.run(values, &expanded)
    }
}

#[cfg(test)]
#[path = "compute/tests.rs"]
mod tests;
