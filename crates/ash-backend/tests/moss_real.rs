//! Opt-in real-artifact preflight for MOSS `Base`/`SFT` component sets.
//!
//! Set `HONKBOX_ASH_MOSS_MANIFEST` to an operator-supplied manifest. The test
//! hashes and validates every component, infers geometry from the `DiT` header,
//! then takes the exclusive SD lease and a headless Vulkan device. It proves
//! admission and reservation only: no generation, prefill or VAE decode runs,
//! and no artifact is downloaded or bundled.

#![cfg(feature = "ash-compute")]

mod common;

use honkbox_ash_backend::moss_conditioning::{
    MOSS_MAX_TOKENS, MOSS_TEXT_WIDTH, MossConditioningSpec,
};
use honkbox_ash_backend::{device::VulkanDevice, moss_manifest::MossManifest};
use honkbox_residency::{ResourceKind, global};
use std::fs::{File, OpenOptions};

/// Shared device lock path: create-only, never removed, unlocked on drop.
struct DeviceLease(File);

impl DeviceLease {
    fn acquire() -> Self {
        let path = honkbox_residency::bucket_dir("ash-tests")
            .expect("tmp bucket")
            .join("honkbox-ash-moss-real-device.lock");
        let file = OpenOptions::new()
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

#[test]
#[ignore = "opt-in: needs an operator-supplied MOSS manifest and a headless Vulkan device"]
fn moss_real_preflight_admission_and_lease() {
    let manifest_path = std::env::var_os("HONKBOX_ASH_MOSS_MANIFEST")
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
        .expect("real preflight requires HONKBOX_ASH_MOSS_MANIFEST");
    let manifest = MossManifest::read(&manifest_path).expect("manifest admission");
    assert!(
        manifest.geometry.width > 0,
        "manifest width must be positive"
    );
    assert!(
        manifest.geometry.depth > 0,
        "manifest depth must be positive"
    );
    assert!(
        manifest.geometry.text_width > 0,
        "manifest text width must be positive"
    );
    let conditioning = MossConditioningSpec::from_manifest(&manifest)
        .expect("manifest text width must match the MOSS conditioning contract");
    assert_eq!(conditioning.text_width, MOSS_TEXT_WIDTH);
    assert_eq!(conditioning.max_tokens, MOSS_MAX_TOKENS);
    assert!(
        manifest.geometry.latent_channels > 0,
        "manifest latent channels must be positive"
    );

    let _serial = common::sd_lease_guard();
    let _lease = global()
        .try_acquire(ResourceKind::Sd)
        .expect("real preflight requires the exclusive SD lease");
    let _device_lease = DeviceLease::acquire();
    let _device = VulkanDevice::headless().expect("real preflight needs a headless Vulkan device");

    println!(
        "moss real preflight: flavor={} dit={} qwen={} vae={} tokenizer={} width={} depth={} text_width={} latent_channels={}",
        manifest.flavor.label(),
        manifest.dit.path.display(),
        manifest.qwen.path.display(),
        manifest.vae.path.display(),
        manifest.tokenizer.path.display(),
        manifest.geometry.width,
        manifest.geometry.depth,
        manifest.geometry.text_width,
        manifest.geometry.latent_channels,
    );
}
