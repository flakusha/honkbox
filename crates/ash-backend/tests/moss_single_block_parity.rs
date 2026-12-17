//! CPU/Vulkan parity for one synthetic MOSS-Image block. No model files are read.
//!
//! Resource contract: both tests open their own headless Vulkan device, but the
//! physical device is one shared external resource. They serialize on a single
//! create-only lock file; no residency lease is taken and no lock file is
//! deleted. Each test builds its own fixture and releases its lock on drop.

#![cfg(feature = "ash-sd")]
#![allow(clippy::cast_precision_loss)]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::device::VulkanDevice;
use honkbox_ash_backend::dit::DitBlockWeights;
use honkbox_ash_backend::moss_gpu::MossGpu;
use honkbox_ash_backend::moss_image::{MossTinyConfig, MossTinyWeights, single_block};
use std::sync::Arc;

const TOL: f32 = 1e-4;

/// Shared device lock path: create-only, never removed, unlocked on drop.
struct DeviceLease(std::fs::File);

impl DeviceLease {
    fn acquire() -> Self {
        let path = honkbox_residency::bucket_dir("ash-tests")
            .expect("tmp bucket")
            .join("honkbox-ash-moss-vulkan-device.lock");
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(path)
            .expect("device lease file");
        file.lock().expect("exclusive device lease");
        Self(file)
    }
}

impl Drop for DeviceLease {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            assert!(
                std::env::var("HONKBOX_ASH_REQUIRE_VULKAN").as_deref() != Ok("1"),
                "HONKBOX_ASH_REQUIRE_VULKAN=1 but no usable Vulkan device"
            );
            eprintln!("skipping MOSS parity: no usable Vulkan device");
            None
        }
        Err(error) => panic!("vulkan initialization failed: {error}"),
    }
}

/// Exact f32 fractions: no rounding drift between host and GPU arithmetic.
fn synth(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let step = (i * 37 + seed * 17) % 33;
            (i32::try_from(step).expect("step bounded") - 16) as f32 / 64.0
        })
        .collect()
}

fn fixture() -> (MossTinyConfig, Vec<f32>, Vec<f32>, MossTinyWeights) {
    let spec = MossTinyConfig {
        width: 8,
        heads: 2,
        head_dim: 4,
        ffn_width: 8,
        freq_dim: 8,
        height: 1,
        width_sites: 2,
        latent_channels: 2,
    };
    let width = spec.width;
    let text_block = || honkbox_ash_backend::moss_image::MossTextWeights {
        qkv: synth(width * 3 * width, 1),
        out: synth(width * width, 2),
        ffn: synth(width * 2 * spec.ffn_width, 3),
        ffn_down: synth(spec.ffn_width * width, 4),
    };
    let weights = MossTinyWeights {
        time0: synth(spec.freq_dim * width, 5),
        time2: synth(width * width, 6),
        head: synth(width * 2 * width, 7),
        text: [text_block(), text_block()],
        block: DitBlockWeights {
            ada: synth(width * 6 * width, 8),
            qkv: synth(width * 3 * width, 9),
            qk_gain: synth(spec.head_dim, 10),
            out: synth(width * width, 11),
            ffn: synth(width * 2 * spec.ffn_width, 12),
            ffn_down: synth(spec.ffn_width * width, 13),
        },
        final_linear: synth(width * spec.latent_channels, 14),
    };
    (
        spec,
        synth(spec.height * spec.width_sites * width, 15),
        synth(2 * width, 16),
        weights,
    )
}

fn assert_close(gpu: &[f32], cpu: &[f32]) {
    assert_eq!(gpu.len(), cpu.len());
    assert!(gpu.iter().all(|value| value.is_finite()));
    for (i, (got, want)) in gpu.iter().zip(cpu).enumerate() {
        assert!(
            (got - want).abs() <= TOL,
            "element {i}: GPU {got}, CPU {want}"
        );
    }
}

#[test]
fn moss_single_block_cpu_vulkan_parity() {
    let _lease = DeviceLease::acquire();
    let Some(device) = device() else {
        return;
    };
    let (spec, image, text, weights) = fixture();
    let gpu = MossGpu::new(device).expect("MOSS GPU pipelines");

    let cpu = single_block(&image, &text, 0.25, &[], &spec, &weights).expect("CPU block");
    let actual = gpu
        .single_block(&image, &text, 0.25, &[], &spec, &weights)
        .expect("GPU block");
    assert_close(&actual, &cpu);

    let skipped = single_block(&image, &text, 0.25, &[0], &spec, &weights).expect("CPU skip");
    let actual_skip = gpu
        .single_block(&image, &text, 0.25, &[0], &spec, &weights)
        .expect("GPU skip");
    assert_close(&actual_skip, &skipped);
    assert_ne!(skipped, cpu);
}

#[test]
fn moss_single_block_gpu_rejects_bad_geometry() {
    let _lease = DeviceLease::acquire();
    let Some(device) = device() else {
        return;
    };
    let (spec, image, text, weights) = fixture();
    let gpu = MossGpu::new(device).expect("MOSS GPU pipelines");
    let error = gpu
        .single_block(&image[..image.len() - 1], &text, 0.25, &[], &spec, &weights)
        .expect_err("truncated image must be refused");
    assert!(
        error.to_string().contains("image states"),
        "unexpected error: {error}"
    );
}
