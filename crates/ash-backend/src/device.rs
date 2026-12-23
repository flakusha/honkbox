//! [`VulkanDevice`]: loader + headless instance + logical device + compute
//! queue, with explicit physical-device selection (properties, limits,
//! device-local VRAM) feeding capacity admission and bounded dispatch.
//!
//! Design record: `.tmp/research/ash-vulkan-backend-licensing-extensibility-2026-11-22.md` §6: init,
//! selection, and compute-queue acquisition only — no buffers, pools, or
//! dispatch yet (those arrive with the allocator work, P1+).

use crate::{VkError, raw};
use ash::{Device, Entry, Instance, vk};
use std::ffi::CStr;

/// Preference rank for [`PhysicalDeviceInfo::device_type`]; the derived
/// `Ord` follows variant order (discrete > integrated > virtual > cpu >
/// other), implementing the design note's selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeviceType {
    /// Unknown or driver-reported other (ranked last).
    Other,
    /// Software implementation (lavapipe / CPU rasterizer).
    Cpu,
    /// Virtualized GPU (VM passthrough).
    Virtual,
    /// Integrated GPU (shares system memory).
    Integrated,
    /// Discrete GPU (dedicated memory) — preferred.
    Discrete,
}

impl DeviceType {
    /// Map a raw Vulkan device type; unknown values fall back to [`Self::Other`].
    pub fn from_raw(ty: vk::PhysicalDeviceType) -> Self {
        if ty == vk::PhysicalDeviceType::DISCRETE_GPU {
            Self::Discrete
        } else if ty == vk::PhysicalDeviceType::INTEGRATED_GPU {
            Self::Integrated
        } else if ty == vk::PhysicalDeviceType::VIRTUAL_GPU {
            Self::Virtual
        } else if ty == vk::PhysicalDeviceType::CPU {
            Self::Cpu
        } else {
            Self::Other
        }
    }
}

/// Capability bits reported by the driver and consumed by the ledger.
// Independent Vulkan feature bits, not a state machine; enums would obscure the 1:1 mapping to spec names.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFeatures {
    /// `storageBuffer8BitAccess` (`VK_KHR_8bit_storage`).
    pub storage_8_bit: bool,
    /// `storageBuffer16BitAccess` (`VK_KHR_16bit_storage`).
    pub storage_16_bit: bool,
    /// `shaderFloat16` (`VK_KHR_shader_float16_int8`).
    pub shader_float16: bool,
    /// `shaderInt8` (`VK_KHR_shader_float16_int8`).
    pub shader_int8: bool,
    /// Driver-reported subgroup size (`0` on pre-1.1 devices).
    pub subgroup_size: u32,
}

/// Features to request at logical-device creation.
///
/// [`DeviceFeatures`] is what the driver *reports*; this is what the device is
/// *created with*. Requested bits are enabled exactly as asked: a bit the
/// device does not report is an error ([`Self::validate`]), never silently
/// dropped or silently enabled.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestedFeatures {
    /// Enable `storageBuffer8BitAccess`.
    pub storage_8_bit: bool,
    /// Enable `storageBuffer16BitAccess`.
    pub storage_16_bit: bool,
    /// Enable `shaderFloat16`.
    pub shader_float16: bool,
    /// Enable `shaderInt8`.
    pub shader_int8: bool,
}

impl RequestedFeatures {
    /// The baseline F32 device: no optional feature enabled.
    pub const NONE: Self = Self {
        storage_8_bit: false,
        storage_16_bit: false,
        shader_float16: false,
        shader_int8: false,
    };

    /// The int8 cooperative-matrix baseline: its shaders hold `int8_t`
    /// operands in storage buffers, so 8-bit storage and int8 shader
    /// arithmetic are both required (the matrix feature itself is enabled
    /// separately together with the device extension).
    pub const COOPMAT_INT8: Self = Self {
        storage_8_bit: true,
        storage_16_bit: false,
        shader_float16: false,
        shader_int8: true,
    };

    /// First requested feature `supported` does not report, by Vulkan spec
    /// name, or `None` when every requested bit is supported.
    pub fn missing(&self, supported: &DeviceFeatures) -> Option<&'static str> {
        if self.storage_8_bit && !supported.storage_8_bit {
            return Some("storageBuffer8BitAccess");
        }
        if self.storage_16_bit && !supported.storage_16_bit {
            return Some("storageBuffer16BitAccess");
        }
        if self.shader_float16 && !supported.shader_float16 {
            return Some("shaderFloat16");
        }
        if self.shader_int8 && !supported.shader_int8 {
            return Some("shaderInt8");
        }
        None
    }

    /// Reject the request unless the device reports every requested bit,
    /// naming the first missing feature.
    pub fn validate(&self, supported: &DeviceFeatures) -> Result<(), VkError> {
        match self.missing(supported) {
            Some(capability) => Err(VkError::InsufficientCapacity {
                capability,
                required: 1,
                available: 0,
            }),
            None => Ok(()),
        }
    }
}

/// Minimum capabilities a model needs on the selected device before its
/// load is reserved. Defaults mean "no additional requirement".
// Each flag maps to a separate driver capability; zero defaults mean "optional".
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CapacityRequirements {
    /// Require 8-bit storage-buffer access.
    pub storage_8_bit: bool,
    /// Require 16-bit storage-buffer access.
    pub storage_16_bit: bool,
    /// Require float16 arithmetic in shaders.
    pub shader_float16: bool,
    /// Require int8 arithmetic in shaders.
    pub shader_int8: bool,
    /// Device extensions a model cannot run without.
    pub required_extensions: &'static [&'static str],
    /// Minimum subgroup size (`0` disables the check).
    pub subgroup_size: u32,
    /// Largest per-axis workgroup count the model will dispatch.
    pub workgroup_count: [u32; 3],
    /// Largest single storage-buffer binding the model will use.
    pub storage_range: u64,
}

/// A dispatch already clamped to the selected device's reported limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchPlan {
    /// Per-axis workgroup counts, each within `maxComputeWorkGroupCount`.
    pub workgroups: [u32; 3],
    /// Storage binding size, within `maxStorageBufferRange`.
    pub storage_range: u64,
}

/// One physical device as the instance sees it: identity plus the numbers
/// the capacity ledger needs (device-local VRAM, limits, features).
#[derive(Debug, Clone)]
pub struct PhysicalDeviceInfo {
    /// `VkPhysicalDevice` handle (valid while the creating instance lives).
    pub handle: vk::PhysicalDevice,
    /// Driver-reported device name (invalid bytes replaced, per lossy UTF-8).
    pub name: String,
    /// Vendor PCI id (e.g. AMD `0x1002`, NVIDIA `0x10DE`).
    pub vendor_id: u32,
    /// Device PCI id.
    pub device_id: u32,
    /// Coarse kind driving the selection preference.
    pub device_type: DeviceType,
    /// Sum of `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT` heap sizes, in bytes.
    pub vram_bytes: u64,
    /// Full driver properties (API versions, vendor strings, ...).
    pub properties: vk::PhysicalDeviceProperties,
    /// Full limit block (`max_compute_*`, `max_storage_buffer_range`, ...).
    pub limits: vk::PhysicalDeviceLimits,
    /// Feature bits the admission gates check.
    pub features: DeviceFeatures,
    /// Device extension names; optional paths query these directly.
    pub supported_extensions: Vec<String>,
    /// First queue family exposing `VK_QUEUE_COMPUTE_BIT`, if any.
    pub compute_queue_family: Option<u32>,
}

const WORKGROUP_AXES: [&str; 3] = [
    "maxComputeWorkGroupCount.x",
    "maxComputeWorkGroupCount.y",
    "maxComputeWorkGroupCount.z",
];

fn require(needed: bool, present: bool, capability: &'static str) -> Result<(), VkError> {
    if needed && !present {
        Err(VkError::InsufficientCapacity {
            capability,
            required: 1,
            available: 0,
        })
    } else {
        Ok(())
    }
}

impl PhysicalDeviceInfo {
    /// Query every physical device visible to `instance`.
    pub fn enumerate(instance: &Instance) -> Result<Vec<Self>, VkError> {
        let handles = raw::enumerate_physical_devices(instance)?;
        handles
            .iter()
            .map(|handle| {
                let properties = raw::physical_device_properties(instance, *handle);
                let features = query_features(instance, *handle, properties.api_version);
                let name = device_name(&properties);
                let memory = raw::physical_device_memory_properties(instance, *handle);
                let vram_bytes = (0..memory.memory_heap_count)
                    .filter(|&i| {
                        memory.memory_heaps[i as usize]
                            .flags
                            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                    })
                    .map(|i| memory.memory_heaps[i as usize].size)
                    .sum();
                let compute_queue_family = raw::queue_family_properties(instance, *handle)
                    .iter()
                    .enumerate()
                    .find(|(_, family)| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|(i, _)| u32::try_from(i).expect("queue family count fits u32"));
                let supported_extensions = raw::enumerate_device_extensions(instance, *handle)?;
                Ok(Self {
                    handle: *handle,
                    name,
                    vendor_id: properties.vendor_id,
                    device_id: properties.device_id,
                    device_type: DeviceType::from_raw(properties.device_type),
                    vram_bytes,
                    properties,
                    limits: properties.limits,
                    features,
                    supported_extensions,
                    compute_queue_family,
                })
            })
            .collect()
    }

    /// True when the driver advertises `name`; optional fast paths use this
    /// to pick a fallback without failing admission.
    pub fn has_extension(&self, name: &str) -> bool {
        self.supported_extensions.iter().any(|ext| ext == name)
    }

    /// Reject `req` when this device cannot satisfy it, naming the first
    /// missing feature or limit in [`VkError::InsufficientCapacity`].
    pub fn admit(&self, req: &CapacityRequirements) -> Result<(), VkError> {
        if self.compute_queue_family.is_none() {
            return Err(VkError::NoComputeQueue);
        }
        require(
            req.storage_8_bit,
            self.features.storage_8_bit,
            "storageBuffer8BitAccess",
        )?;
        require(
            req.storage_16_bit,
            self.features.storage_16_bit,
            "storageBuffer16BitAccess",
        )?;
        require(
            req.shader_float16,
            self.features.shader_float16,
            "shaderFloat16",
        )?;
        require(req.shader_int8, self.features.shader_int8, "shaderInt8")?;
        for &name in req.required_extensions {
            require(true, self.has_extension(name), name)?;
        }
        if req.subgroup_size > self.features.subgroup_size {
            return Err(VkError::InsufficientCapacity {
                capability: "subgroupSize",
                required: u64::from(req.subgroup_size),
                available: u64::from(self.features.subgroup_size),
            });
        }
        for (axis, &needed) in req.workgroup_count.iter().enumerate() {
            let available = self.limits.max_compute_work_group_count[axis];
            if needed > available {
                return Err(VkError::InsufficientCapacity {
                    capability: WORKGROUP_AXES[axis],
                    required: u64::from(needed),
                    available: u64::from(available),
                });
            }
        }
        let available = u64::from(self.limits.max_storage_buffer_range);
        if req.storage_range > available {
            return Err(VkError::InsufficientCapacity {
                capability: "maxStorageBufferRange",
                required: req.storage_range,
                available,
            });
        }
        Ok(())
    }

    /// Clamp a proposed dispatch to this device's reported limits.
    ///
    /// Returns `None` for an empty dispatch or a device without a compute
    /// queue; the plan can never exceed `maxComputeWorkGroupCount` or
    /// `maxStorageBufferRange`.
    pub fn bound_dispatch(&self, workgroups: [u32; 3], storage_range: u64) -> Option<DispatchPlan> {
        if self.compute_queue_family.is_none() || workgroups.contains(&0) {
            return None;
        }
        let max = self.limits.max_compute_work_group_count;
        Some(DispatchPlan {
            workgroups: [
                workgroups[0].min(max[0]),
                workgroups[1].min(max[1]),
                workgroups[2].min(max[2]),
            ],
            storage_range: storage_range.min(u64::from(self.limits.max_storage_buffer_range)),
        })
    }

    /// Stable, loggable capability snapshot for this physical device.
    pub fn snapshot(&self, enabled_features: RequestedFeatures) -> DeviceCapabilitySnapshot {
        DeviceCapabilitySnapshot {
            name: self.name.clone(),
            device_type: self.device_type,
            vendor_id: self.vendor_id,
            device_id: self.device_id,
            api_version: self.properties.api_version,
            vram_bytes: self.vram_bytes,
            compute_queue_family: self.compute_queue_family,
            features: self.features,
            enabled_features,
            subgroup_size: self.features.subgroup_size,
            max_compute_work_group_count: self.limits.max_compute_work_group_count,
            max_storage_buffer_range: u64::from(self.limits.max_storage_buffer_range),
        }
    }
}

/// Driver-reported device name as UTF-8 (Vulkan pads with NUL; lossy on the
/// rare non-UTF-8 driver string, empty when the NUL terminator is missing).
fn device_name(properties: &vk::PhysicalDeviceProperties) -> String {
    let mut bytes = [0u8; vk::MAX_PHYSICAL_DEVICE_NAME_SIZE];
    for (dst, &src) in bytes.iter_mut().zip(properties.device_name.iter()) {
        // Bit-copy `i8` -> `u8` without a `as` cast (clippy cast_sign_loss).
        *dst = u8::from_le_bytes(src.to_le_bytes());
    }
    CStr::from_bytes_until_nul(&bytes).map_or_default(|name| name.to_string_lossy().into_owned())
}

/// Query the capability bits the ledger gates on. Same 1:1 audited-query
/// shape as [`crate::raw`]; only plain data is read, no device objects made.
fn query_features(
    instance: &Instance,
    handle: vk::PhysicalDevice,
    api_version: u32,
) -> DeviceFeatures {
    // `vkGetPhysicalDeviceFeatures2` / `vkGetPhysicalDeviceProperties2` are
    // core only from Vulkan 1.1; no extension queries are enabled here.
    if api_version < vk::API_VERSION_1_1 {
        return DeviceFeatures {
            storage_8_bit: false,
            storage_16_bit: false,
            shader_float16: false,
            shader_int8: false,
            subgroup_size: 0,
        };
    }
    let mut storage8 = vk::PhysicalDevice8BitStorageFeatures::default();
    let mut storage16 = vk::PhysicalDevice16BitStorageFeatures::default();
    raw::physical_device_storage_features(instance, handle, &mut storage8, &mut storage16);
    let mut shader = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    raw::physical_device_shader_features(instance, handle, &mut shader);
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    raw::physical_device_subgroup_properties(instance, handle, &mut subgroup);
    DeviceFeatures {
        storage_8_bit: storage8.storage_buffer8_bit_access != 0,
        storage_16_bit: storage16.storage_buffer16_bit_access != 0,
        shader_float16: shader.shader_float16 != 0,
        shader_int8: shader.shader_int8 != 0,
        subgroup_size: subgroup.subgroup_size,
    }
}

/// Runtime device-selection policy. `Auto` preserves historical ranking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DevicePolicy {
    /// Discrete > integrated > virtual > cpu > other, best compute-capable device.
    #[default]
    Auto,
    /// Prefer discrete GPUs; fall back to normal ranking when none exists.
    PreferDiscrete,
    /// Prefer integrated GPUs; fall back to normal ranking when none exists.
    PreferIntegrated,
    /// Only `DeviceType::Cpu` devices. Errors when no CPU Vulkan ICD exists.
    CpuOnly,
    /// Prefer non-CPU (GPU-class) devices; allow CPU only when none exist.
    AllowCpuFallback,
}

impl DevicePolicy {
    /// Read `HONKBOX_ASH_DEVICE_POLICY` (case-insensitive). Unknown/missing => `Auto`.
    pub fn from_env() -> Self {
        std::env::var("HONKBOX_ASH_DEVICE_POLICY")
            .ok()
            .and_then(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }

    /// Parse a policy name (`auto`, `prefer-discrete`, `prefer-integrated`,
    /// `cpu-only`, `allow-cpu-fallback`). Returns `None` for unknown names.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "prefer-discrete" | "prefer_discrete" | "discrete" => Some(Self::PreferDiscrete),
            "prefer-integrated" | "prefer_integrated" | "integrated" => {
                Some(Self::PreferIntegrated)
            }
            "cpu-only" | "cpu_only" | "cpu" => Some(Self::CpuOnly),
            "allow-cpu-fallback" | "allow_cpu_fallback" | "cpu-fallback" => {
                Some(Self::AllowCpuFallback)
            }
            _ => None,
        }
    }

    /// Stable config name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::PreferDiscrete => "prefer-discrete",
            Self::PreferIntegrated => "prefer-integrated",
            Self::CpuOnly => "cpu-only",
            Self::AllowCpuFallback => "allow-cpu-fallback",
        }
    }
}

impl std::fmt::Display for DevicePolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Stable, loggable snapshot of a selected Vulkan device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCapabilitySnapshot {
    pub name: String,
    pub device_type: DeviceType,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub vram_bytes: u64,
    pub compute_queue_family: Option<u32>,
    pub features: DeviceFeatures,
    pub enabled_features: RequestedFeatures,
    pub subgroup_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_storage_buffer_range: u64,
}

fn device_types_seen(devices: &[PhysicalDeviceInfo]) -> String {
    if devices.is_empty() {
        return "none".to_owned();
    }
    let mut seen: Vec<String> = devices
        .iter()
        .map(|d| format!("{:?}", d.device_type).to_ascii_lowercase())
        .collect();
    seen.sort();
    seen.dedup();
    seen.join(",")
}

fn rank_key(d: &PhysicalDeviceInfo) -> (DeviceType, u64, std::cmp::Reverse<u32>) {
    (d.device_type, d.vram_bytes, std::cmp::Reverse(d.device_id))
}

/// Selection policy (design note §6): prefer discrete over
/// integrated over cpu, then more device-local VRAM, then the lower device
/// id as a deterministic tie-break. Only compute-capable devices qualify —
/// a device without a compute queue cannot host the future kernels.
///
/// Caveat: `device_id` is the vendor PCI device id, so two identical GPU
/// models (same type, VRAM, and `device_id`) tie completely and `max_by_key`
/// then falls back to driver enumeration order (`max_by_key` returns the
/// last of equal maxima). A stable tie-break needs a per-device UUID (e.g. `VK_KHR` deviceUUID), deferred until the instance
/// requests extensions (P1 allocator work).
pub fn select_device(devices: &[PhysicalDeviceInfo]) -> Result<&PhysicalDeviceInfo, VkError> {
    select_device_with_policy(devices, DevicePolicy::Auto)
}

/// Policy-aware device selection. `CpuOnly` never falls back to GPU; missing
/// CPU ICD returns [`VkError::NoCpuDevice`] with the enumerated device types.
pub fn select_device_with_policy(
    devices: &[PhysicalDeviceInfo],
    policy: DevicePolicy,
) -> Result<&PhysicalDeviceInfo, VkError> {
    if devices.is_empty() {
        return Err(VkError::NoDevices);
    }
    let compute = || devices.iter().filter(|d| d.compute_queue_family.is_some());
    let pick = match policy {
        DevicePolicy::Auto | DevicePolicy::PreferDiscrete => compute().max_by_key(|d| rank_key(d)),
        DevicePolicy::PreferIntegrated => compute().max_by_key(|d| {
            let preferred = d.device_type == DeviceType::Integrated;
            (
                preferred,
                d.device_type,
                d.vram_bytes,
                std::cmp::Reverse(d.device_id),
            )
        }),
        DevicePolicy::CpuOnly => compute()
            .filter(|d| d.device_type == DeviceType::Cpu)
            .max_by_key(|d| (d.vram_bytes, std::cmp::Reverse(d.device_id))),
        DevicePolicy::AllowCpuFallback => compute().max_by_key(|d| {
            let gpu_class = matches!(
                d.device_type,
                DeviceType::Discrete | DeviceType::Integrated | DeviceType::Virtual
            );
            (
                gpu_class,
                d.device_type,
                d.vram_bytes,
                std::cmp::Reverse(d.device_id),
            )
        }),
    };
    pick.ok_or_else(|| match policy {
        DevicePolicy::CpuOnly => VkError::NoCpuDevice {
            seen: device_types_seen(devices),
        },
        _ => VkError::NoComputeQueue,
    })
}

/// Owned Vulkan context: loader, headless instance, logical device, and the
/// compute queue future pipelines dispatch on. Destruction order (logical
/// device → instance → loader) is enforced in `Drop`.
pub struct VulkanDevice {
    /// Vulkan loader entry. Never read after init: it exists so the dlopened
    /// loader library outlives every instance/device handle — it is the
    /// first-declared field, dropped last (after `Drop` tears down the
    /// device and instance).
    #[allow(dead_code)]
    entry: Entry,
    instance: Instance,
    device: Device,
    /// Handle of the single compute queue created from
    /// [`PhysicalDeviceInfo::compute_queue_family`].
    queue: vk::Queue,
    /// Family index of [`Self::queue`].
    queue_family: u32,
    /// Version from `vkEnumerateInstanceVersion` (`None`: 1.0-only loader);
    /// surfaced for the future `doctor` probe (design note §2).
    pub instance_version: Option<u32>,
    /// The selected physical device.
    pub info: PhysicalDeviceInfo,
    /// Optional device features enabled when the logical device was created
    /// ([`RequestedFeatures::NONE`] for the baseline F32 device).
    enabled_features: RequestedFeatures,
    /// Test-only cooperative-matrix capability of the selected device.
    /// `None` without the `coopmat` feature or when the driver lacks the
    /// extension/feature/shape needed by the baseline shader.
    #[cfg(feature = "coopmat")]
    pub coopmat: Option<crate::coopmat::CoopMatCaps>,
    /// Driver identity the persisted pipeline cache is keyed by. `None`
    /// when the driver reports no device UUID: nothing persists then.
    pub(crate) cache_identity: Option<crate::pipeline_cache::CacheIdentity>,
    /// The device-wide Vulkan pipeline cache, seeded from the data dir.
    /// `None` when the driver refuses one: pipelines then compile uncached.
    pub(crate) pipeline_cache: Option<vk::PipelineCache>,
    /// Whether the cache was seeded from a persisted blob.
    pub(crate) pipeline_cache_seeded: bool,
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // ash handles carry no Debug impl; report the identity instead.
        f.debug_struct("VulkanDevice")
            .field("name", &self.info.name)
            .field("device_type", &self.info.device_type)
            .field("vram_bytes", &self.info.vram_bytes)
            .field("queue_family", &self.queue_family)
            .field("instance_version", &self.instance_version)
            .field("enabled_features", &self.enabled_features)
            .finish_non_exhaustive()
    }
}

impl VulkanDevice {
    /// Bring up the full headless chain: loader → instance → enumerate →
    /// select → logical device + compute queue.
    ///
    /// Errors: [`VkError::Loader`] (no system libvulkan),
    /// [`VkError::NoDevices`], [`VkError::NoComputeQueue`], or wrapped API
    /// failures ([`VkError::Instance`] / [`VkError::Device`]).
    pub fn headless() -> Result<Self, VkError> {
        Self::headless_with_policy(DevicePolicy::Auto)
    }

    /// Headless init using `HONKBOX_ASH_DEVICE_POLICY` (defaults to `Auto`).
    pub fn headless_from_env() -> Result<Self, VkError> {
        Self::headless_with_policy(DevicePolicy::from_env())
    }

    /// Headless init with an explicit device-selection policy.
    pub fn headless_with_policy(policy: DevicePolicy) -> Result<Self, VkError> {
        Self::headless_with_policy_index(policy, None)
    }

    /// Convenience: select only a CPU Vulkan ICD (`CpuOnly` policy).
    pub fn headless_cpu_only() -> Result<Self, VkError> {
        Self::headless_with_policy(DevicePolicy::CpuOnly)
    }

    /// Test-only selector for same-window A/B benchmarks: `Some(index)` picks
    /// exactly that enumerated device, `None` uses the normal preference.
    #[doc(hidden)]
    pub fn headless_index(index: Option<usize>) -> Result<Self, VkError> {
        Self::headless_with_policy_index(DevicePolicy::Auto, index)
    }

    /// Policy-aware headless init with optional explicit device index.
    #[doc(hidden)]
    pub fn headless_with_policy_index(
        policy: DevicePolicy,
        index: Option<usize>,
    ) -> Result<Self, VkError> {
        let entry = raw::load_entry()?;
        let instance_version = raw::instance_version(&entry)?;
        let instance = raw::create_instance(&entry)?;
        let devices = PhysicalDeviceInfo::enumerate(&instance)?;
        let info = match index {
            Some(index) => devices.get(index).ok_or(VkError::NoDevices)?.clone(),
            None => select_device_with_policy(&devices, policy)?.clone(),
        };
        let queue_family = info
            .compute_queue_family
            .expect("select_device only returns compute-capable devices");
        #[cfg(feature = "coopmat")]
        let coopmat = crate::coopmat::probe(&entry, &instance, &info);
        #[cfg(feature = "coopmat")]
        let enabled_features = if coopmat.is_some() {
            RequestedFeatures::COOPMAT_INT8
        } else {
            RequestedFeatures::NONE
        };
        #[cfg(not(feature = "coopmat"))]
        let enabled_features = RequestedFeatures::NONE;
        // Queried support is not enabled support: refuse a request the device
        // does not report instead of creating a device without it.
        enabled_features.validate(&info.features)?;
        #[cfg(feature = "coopmat")]
        let (device, queue) = if coopmat.is_some() {
            raw::create_logical_device_coopmat(
                &instance,
                info.handle,
                queue_family,
                enabled_features,
            )?
        } else {
            raw::create_logical_device(&instance, info.handle, queue_family, enabled_features)?
        };
        #[cfg(not(feature = "coopmat"))]
        let (device, queue) =
            raw::create_logical_device(&instance, info.handle, queue_family, enabled_features)?;
        // Seed the pipeline cache. An unknown driver, an absent or foreign
        // file and a driver that refuses the data all leave an empty cache:
        // every pipeline is still created, only uncached.
        let cache_identity =
            raw::physical_device_uuid(&instance, info.handle, info.properties.api_version).map(
                |uuid| crate::pipeline_cache::CacheIdentity {
                    uuid,
                    vendor_id: info.vendor_id,
                    device_id: info.device_id,
                    driver_version: info.properties.driver_version,
                    api_version: info.properties.api_version,
                },
            );
        let seeded = cache_identity.as_ref().and_then(|identity| {
            crate::pipeline_cache::directory()
                .and_then(|dir| crate::pipeline_cache::load(dir, identity))
        });
        let was_seeded = seeded.is_some();
        let (pipeline_cache, pipeline_cache_seeded) =
            match raw::create_pipeline_cache(&device, seeded.as_deref()) {
                Ok(cache) => (Some(cache), was_seeded),
                Err(_) => (raw::create_pipeline_cache(&device, None).ok(), false),
            };
        Ok(Self {
            entry,
            instance,
            device,
            queue,
            queue_family,
            instance_version,
            info,
            enabled_features,
            #[cfg(feature = "coopmat")]
            coopmat,
            cache_identity,
            pipeline_cache,
            pipeline_cache_seeded,
        })
    }

    /// The logical device future pipelines allocate and dispatch on.
    pub fn logical(&self) -> &Device {
        &self.device
    }

    /// The owning instance, needed for physical-device memory queries.
    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// The compute queue.
    pub fn compute_queue(&self) -> vk::Queue {
        self.queue
    }

    /// Family index of [`Self::compute_queue`].
    pub fn compute_queue_family(&self) -> u32 {
        self.queue_family
    }

    /// The selected physical device handle.
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.info.handle
    }

    /// Build a dispatch that cannot exceed the selected device's reported
    /// workgroup-count or storage-range limits.
    pub fn dispatch_plan(&self, workgroups: [u32; 3], storage_range: u64) -> Option<DispatchPlan> {
        self.info.bound_dispatch(workgroups, storage_range)
    }

    /// Optional device features enabled at logical-device creation
    /// ([`RequestedFeatures::NONE`] for the baseline F32 device).
    pub fn enabled_features(&self) -> RequestedFeatures {
        self.enabled_features
    }

    /// Stable, loggable capability snapshot of the selected device.
    pub fn snapshot(&self) -> DeviceCapabilitySnapshot {
        self.info.snapshot(self.enabled_features)
    }

    /// The cache every pipeline of this device is created against (a null
    /// handle when the driver refused one).
    pub(crate) fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache.unwrap_or(vk::PipelineCache::null())
    }

    /// Whether pipelines are created against persisted bytes.
    pub(crate) fn pipeline_cache_seeded(&self) -> bool {
        self.pipeline_cache_seeded
    }

    /// Write the cache for a later run of the same driver. Best effort: an
    /// unknown driver, an unset directory or a failed write changes nothing.
    pub(crate) fn persist_pipeline_cache(&self) {
        let (Some(cache), Some(identity), Some(dir)) = (
            self.pipeline_cache,
            self.cache_identity.as_ref(),
            crate::pipeline_cache::directory(),
        ) else {
            return;
        };
        if let Ok(blob) = raw::pipeline_cache_data(&self.device, cache)
            && !blob.is_empty()
        {
            let _ = crate::pipeline_cache::store(dir, identity, &blob);
        }
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // Child-first destruction: the logical device must die before the
        // instance; the loader (`entry`) drops last via normal field drop.
        self.persist_pipeline_cache();
        if let Some(cache) = self.pipeline_cache {
            raw::destroy_pipeline_cache(&self.device, cache);
        }
        raw::destroy_device(&self.device);
        raw::destroy_instance(&self.instance);
    }
}

// `SdPipeline` and the future LLM/STT/TTS seams require `Send + Sync`; ash
// handles are plain wrappers over driver tables with an owned loader field,
// so this must keep holding as fields grow.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VulkanDevice>();
};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ash::vk::Handle;

    /// Placeholder row for the pure selection tests (no Vulkan needed).
    pub(crate) fn fake_info(
        device_type: DeviceType,
        vram: u64,
        id: u32,
        compute: bool,
    ) -> PhysicalDeviceInfo {
        PhysicalDeviceInfo {
            handle: vk::PhysicalDevice::default(),
            name: format!("fake-{id}"),
            vendor_id: 0,
            device_id: id,
            device_type,
            vram_bytes: vram,
            properties: vk::PhysicalDeviceProperties::default(),
            limits: vk::PhysicalDeviceLimits {
                max_compute_work_group_count: [65535; 3],
                max_storage_buffer_range: u32::MAX,
                ..vk::PhysicalDeviceLimits::default()
            },
            features: DeviceFeatures {
                storage_8_bit: true,
                storage_16_bit: true,
                shader_float16: true,
                shader_int8: true,
                subgroup_size: 8,
            },
            supported_extensions: Vec::new(),
            compute_queue_family: compute.then_some(0),
        }
    }

    #[test]
    fn device_type_order_is_discrete_integrated_cpu() {
        assert!(DeviceType::Discrete > DeviceType::Integrated);
        assert!(DeviceType::Integrated > DeviceType::Cpu);
        assert!(DeviceType::Cpu > DeviceType::Other);
    }

    #[test]
    fn selection_prefers_discrete_then_most_vram() {
        let devices = [
            fake_info(DeviceType::Integrated, 16 << 30, 1, true),
            fake_info(DeviceType::Discrete, 8 << 30, 2, true),
            fake_info(DeviceType::Discrete, 24 << 30, 3, true),
            fake_info(DeviceType::Cpu, 1 << 30, 4, true),
        ];
        let picked = select_device(&devices).expect("a compute-capable device exists");
        assert_eq!(picked.device_id, 3, "discrete with most VRAM wins");
        assert_eq!(picked.name, "fake-3");
    }

    #[test]
    fn selection_skips_devices_without_compute_queue() {
        let devices = [fake_info(DeviceType::Discrete, 8 << 30, 1, false)];
        assert!(matches!(
            select_device(&devices),
            Err(VkError::NoComputeQueue)
        ));
    }

    #[test]
    fn selection_between_identical_devices_is_enumeration_order_dependent() {
        // Two identical GPU models tie on (type, VRAM, device_id); document
        // that `max_by_key` then resolves the tie by enumeration order.
        // Distinct handles make the pick observable: all key fields tie, so
        // which element wins is decided purely by iteration order.
        // `Iterator::max_by_key` returns the LAST of equal maxima, so the
        // second array element wins in both orders.
        let mut order_a = [
            fake_info(DeviceType::Discrete, 8 << 30, 7, true),
            fake_info(DeviceType::Discrete, 8 << 30, 7, true),
        ];
        order_a[0].handle = vk::PhysicalDevice::from_raw(1);
        order_a[1].handle = vk::PhysicalDevice::from_raw(2);
        let mut order_b = [
            fake_info(DeviceType::Discrete, 8 << 30, 7, true),
            fake_info(DeviceType::Discrete, 8 << 30, 7, true),
        ];
        order_b[0].handle = vk::PhysicalDevice::from_raw(1);
        order_b[1].handle = vk::PhysicalDevice::from_raw(2);
        assert!(select_device(&order_a).is_ok());
        assert!(select_device(&order_b).is_ok());
        assert_eq!(select_device(&order_a).unwrap().handle, order_a[1].handle);
        assert_eq!(select_device(&order_b).unwrap().handle, order_b[1].handle);
    }

    #[test]
    fn selection_reports_empty_enumeration() {
        assert!(matches!(select_device(&[]), Err(VkError::NoDevices)));
    }

    #[test]
    fn policy_default_is_auto() {
        assert_eq!(DevicePolicy::default(), DevicePolicy::Auto);
    }

    #[test]
    fn policy_parse_accepts_known_names() {
        assert_eq!(DevicePolicy::parse("auto"), Some(DevicePolicy::Auto));
        assert_eq!(DevicePolicy::parse("cpu-only"), Some(DevicePolicy::CpuOnly));
        assert_eq!(DevicePolicy::parse("cpu_only"), Some(DevicePolicy::CpuOnly));
        assert_eq!(DevicePolicy::parse("CPU"), Some(DevicePolicy::CpuOnly));
        assert_eq!(
            DevicePolicy::parse("prefer-integrated"),
            Some(DevicePolicy::PreferIntegrated)
        );
        assert_eq!(
            DevicePolicy::parse("allow-cpu-fallback"),
            Some(DevicePolicy::AllowCpuFallback)
        );
        assert_eq!(DevicePolicy::parse("nope"), None);
    }

    #[test]
    fn auto_policy_preserves_existing_ranking() {
        let devices = [
            fake_info(DeviceType::Integrated, 16 << 30, 1, true),
            fake_info(DeviceType::Discrete, 8 << 30, 2, true),
            fake_info(DeviceType::Discrete, 24 << 30, 3, true),
            fake_info(DeviceType::Cpu, 1 << 30, 4, true),
        ];
        let picked = select_device_with_policy(&devices, DevicePolicy::Auto)
            .expect("a compute-capable device exists");
        assert_eq!(
            picked.device_id, 3,
            "auto keeps discrete-with-most-VRAM ranking"
        );
    }

    #[test]
    fn cpu_only_policy_selects_cpu_device() {
        let devices = [
            fake_info(DeviceType::Discrete, 24 << 30, 1, true),
            fake_info(DeviceType::Cpu, 1 << 30, 2, true),
            fake_info(DeviceType::Integrated, 16 << 30, 3, true),
        ];
        let picked =
            select_device_with_policy(&devices, DevicePolicy::CpuOnly).expect("cpu device exists");
        assert_eq!(picked.device_type, DeviceType::Cpu);
        assert_eq!(picked.device_id, 2);
    }

    #[test]
    fn cpu_only_policy_errors_when_no_cpu_device() {
        let devices = [
            fake_info(DeviceType::Discrete, 24 << 30, 1, true),
            fake_info(DeviceType::Integrated, 16 << 30, 2, true),
        ];
        let err =
            select_device_with_policy(&devices, DevicePolicy::CpuOnly).expect_err("no cpu device");
        assert!(matches!(err, VkError::NoCpuDevice { .. }));
        let msg = err.to_string();
        assert!(msg.contains("no CPU Vulkan device found"));
        assert!(msg.contains("discrete"));
    }

    #[test]
    fn cpu_only_policy_ignores_non_compute_cpu() {
        let devices = [fake_info(DeviceType::Cpu, 1 << 30, 1, false)];
        let err = select_device_with_policy(&devices, DevicePolicy::CpuOnly)
            .expect_err("cpu without compute queue is not selectable");
        assert!(matches!(err, VkError::NoCpuDevice { .. }));
    }

    #[test]
    fn prefer_integrated_policy_picks_integrated() {
        let devices = [
            fake_info(DeviceType::Discrete, 24 << 30, 1, true),
            fake_info(DeviceType::Integrated, 8 << 30, 2, true),
            fake_info(DeviceType::Cpu, 1 << 30, 3, true),
        ];
        let picked = select_device_with_policy(&devices, DevicePolicy::PreferIntegrated)
            .expect("integrated exists");
        assert_eq!(picked.device_type, DeviceType::Integrated);
    }

    #[test]
    fn allow_cpu_fallback_prefers_gpu_then_cpu() {
        let devices = [
            fake_info(DeviceType::Cpu, 64 << 30, 1, true),
            fake_info(DeviceType::Integrated, 1 << 30, 2, true),
        ];
        let picked = select_device_with_policy(&devices, DevicePolicy::AllowCpuFallback)
            .expect("gpu exists");
        assert_eq!(picked.device_type, DeviceType::Integrated);

        let cpu_only_env = [fake_info(DeviceType::Cpu, 64 << 30, 1, true)];
        let picked = select_device_with_policy(&cpu_only_env, DevicePolicy::AllowCpuFallback)
            .expect("cpu fallback allowed");
        assert_eq!(picked.device_type, DeviceType::Cpu);
    }

    #[test]
    fn snapshot_captures_device_capabilities() {
        let dev = fake_info(DeviceType::Cpu, 2 << 30, 42, true);
        let snap = dev.snapshot(RequestedFeatures::NONE);
        assert_eq!(snap.name, "fake-42");
        assert_eq!(snap.device_type, DeviceType::Cpu);
        assert_eq!(snap.vram_bytes, 2 << 30);
        assert_eq!(snap.subgroup_size, 8);
        assert_eq!(snap.max_compute_work_group_count, [65535; 3]);
        assert_eq!(snap.enabled_features, RequestedFeatures::NONE);
    }

    fn demanding_req() -> CapacityRequirements {
        CapacityRequirements {
            storage_8_bit: true,
            storage_16_bit: true,
            shader_float16: true,
            shader_int8: true,
            subgroup_size: 8,
            workgroup_count: [8, 8, 1],
            storage_range: 1024,
            ..CapacityRequirements::default()
        }
    }

    #[test]
    fn admit_accepts_default_requirements() {
        let dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        assert_eq!(dev.admit(&CapacityRequirements::default()), Ok(()));
    }

    #[test]
    fn requested_features_default_is_none() {
        assert_eq!(RequestedFeatures::default(), RequestedFeatures::NONE);
    }

    #[test]
    fn requested_features_validate_reported_bits() {
        let dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        assert_eq!(RequestedFeatures::NONE.validate(&dev.features), Ok(()));
        assert_eq!(
            RequestedFeatures::COOPMAT_INT8.validate(&dev.features),
            Ok(())
        );
    }

    #[test]
    fn requested_features_name_each_missing_bit() {
        let all = RequestedFeatures {
            storage_8_bit: true,
            storage_16_bit: true,
            shader_float16: true,
            shader_int8: true,
        };
        let names = [
            "storageBuffer8BitAccess",
            "storageBuffer16BitAccess",
            "shaderFloat16",
            "shaderInt8",
        ];
        for (i, name) in names.iter().enumerate() {
            let mut features = fake_info(DeviceType::Cpu, 1 << 30, 1, true).features;
            match i {
                0 => features.storage_8_bit = false,
                1 => features.storage_16_bit = false,
                2 => features.shader_float16 = false,
                _ => features.shader_int8 = false,
            }
            assert_eq!(
                all.validate(&features),
                Err(VkError::InsufficientCapacity {
                    capability: name,
                    required: 1,
                    available: 0,
                }),
                "{name} must be reported missing"
            );
        }
    }

    #[test]
    fn admit_names_missing_8_bit_storage() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.features.storage_8_bit = false;
        assert_eq!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "storageBuffer8BitAccess",
                required: 1,
                available: 0,
            })
        );
    }

    #[test]
    fn admit_names_missing_16_bit_storage() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.features.storage_16_bit = false;
        assert!(matches!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "storageBuffer16BitAccess",
                ..
            })
        ));
    }

    #[test]
    fn admit_names_missing_shader_float16() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.features.shader_float16 = false;
        assert_eq!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "shaderFloat16",
                required: 1,
                available: 0,
            })
        );
    }

    #[test]
    fn admit_names_missing_shader_int8() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.features.shader_int8 = false;
        assert!(matches!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "shaderInt8",
                ..
            })
        ));
    }

    #[test]
    fn has_extension_matches_advertised_names_only() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.supported_extensions = vec!["VK_KHR_cooperative_matrix".into()];
        assert!(dev.has_extension("VK_KHR_cooperative_matrix"));
        assert!(!dev.has_extension("VK_KHR_not_installed"));
    }

    #[test]
    fn admit_names_missing_required_extension() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        let req = CapacityRequirements {
            required_extensions: &["VK_KHR_cooperative_matrix"],
            ..CapacityRequirements::default()
        };
        assert_eq!(
            dev.admit(&req),
            Err(VkError::InsufficientCapacity {
                capability: "VK_KHR_cooperative_matrix",
                required: 1,
                available: 0,
            })
        );
        dev.supported_extensions = vec!["VK_KHR_cooperative_matrix".into()];
        assert_eq!(dev.admit(&req), Ok(()));
    }

    #[test]
    fn admit_names_small_subgroup_size() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.features.subgroup_size = 4;
        assert_eq!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "subgroupSize",
                required: 8,
                available: 4,
            })
        );
    }

    #[test]
    fn admit_names_workgroup_count_over_limit() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.limits.max_compute_work_group_count = [4, 8, 8];
        assert_eq!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "maxComputeWorkGroupCount.x",
                required: 8,
                available: 4,
            })
        );
    }

    #[test]
    fn admit_names_storage_range_over_limit() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.limits.max_compute_work_group_count = [16, 16, 16];
        dev.limits.max_storage_buffer_range = 512;
        assert_eq!(
            dev.admit(&demanding_req()),
            Err(VkError::InsufficientCapacity {
                capability: "maxStorageBufferRange",
                required: 1024,
                available: 512,
            })
        );
    }

    #[test]
    fn admit_rejects_device_without_compute_queue() {
        let dev = fake_info(DeviceType::Cpu, 1 << 30, 1, false);
        assert_eq!(dev.admit(&demanding_req()), Err(VkError::NoComputeQueue));
    }

    #[test]
    fn bound_dispatch_clamps_to_reported_limits() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        dev.limits.max_compute_work_group_count = [4, 8, 16];
        dev.limits.max_storage_buffer_range = 512;
        assert_eq!(
            dev.bound_dispatch([9, 5, 2], 4096),
            Some(DispatchPlan {
                workgroups: [4, 5, 2],
                storage_range: 512,
            })
        );
    }

    #[test]
    fn bound_dispatch_rejects_empty_or_queue_less() {
        let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
        assert_eq!(dev.bound_dispatch([0, 1, 1], 0), None);
        dev.compute_queue_family = None;
        assert_eq!(dev.bound_dispatch([1, 1, 1], 0), None);
    }

    #[test]
    fn insufficient_capacity_error_names_capability() {
        let err = VkError::InsufficientCapacity {
            capability: "storageBuffer8BitAccess",
            required: 1,
            available: 0,
        };
        assert!(err.to_string().contains("storageBuffer8BitAccess"));
        let err = VkError::InsufficientCapacity {
            capability: "maxStorageBufferRange",
            required: 1024,
            available: 512,
        };
        assert!(err.to_string().contains("maxStorageBufferRange"));
    }

    #[test]
    fn headless_init_smoke() {
        // P0 smoke: loader → instance → select → compute queue. Skips
        // gracefully on loader-less machines; the default CI matrix builds
        // without `ash-sd`, so this only runs in opt-in
        // (--features) local/dev runs.
        match VulkanDevice::headless() {
            Ok(dev) => {
                assert_ne!(dev.info.name, "");
                // lavapipe and real GPUs both expose a device-local heap;
                // soften for exotic drivers reporting zero.
                assert!(dev.info.vram_bytes > 0 || dev.info.device_type == DeviceType::Cpu);
                assert_ne!(dev.compute_queue_family(), u32::MAX);
                assert!(!dev.info.has_extension("VK_HONKBOX_no_such_extension"));
                eprintln!(
                    "headless smoke: selected {} ({:?}, {} MiB device-local, {} extensions, instance version {:?})",
                    dev.info.name,
                    dev.info.device_type,
                    dev.info.vram_bytes / (1 << 20),
                    dev.info.supported_extensions.len(),
                    dev.instance_version,
                );
            }
            // Unavailable environment: not a test failure.
            Err(
                VkError::Loader(_)
                | VkError::NoDevices
                | VkError::NoComputeQueue
                | VkError::NoCpuDevice { .. },
            ) => {
                eprintln!("skipping headless smoke: no usable Vulkan environment");
            }
            // Real API failures indicate a bug in this crate: fail loudly.
            Err(
                e @ (VkError::Instance(_)
                | VkError::Device(_)
                | VkError::OutOfMemory { .. }
                | VkError::DeviceLost { .. }
                | VkError::Timeout { .. }
                | VkError::InsufficientCapacity { .. }),
            ) => {
                panic!("vulkan api failed during headless smoke: {e:?}")
            }
        }
    }
}
