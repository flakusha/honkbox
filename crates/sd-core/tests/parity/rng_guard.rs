//! RNG-mode comparison guard for the parity harness
//! (`TASK-parity-recipe-rng-guard`).
//!
//! Attribution: upstream RNG duality (`rng_mt19937.hpp` torch-cpu port,
//! `rng_philox.hpp` torch-cuda port) observed in `leejet/stable-diffusion.cpp`
//! (MIT). Method: white-room; no upstream code is copied and no upstream
//! `--rng` flag spelling is assumed - modes keep honkbox-side names until the
//! vendored revision is pinned.
//!
//! A byte comparison across different RNG modes is refused with a named
//! failure carrying both mode names; it is never a silent skip.

use super::digest::sha256_hex;
use honkbox_sd_core::{SdPipeline, StubPipeline};
use std::fmt;

/// Honkbox-side RNG mode of a parity leg.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RngMode {
    /// Deterministic host stream keyed by the request seed (`splitmix64`):
    /// the stub's pixels and the Ash backend's seeded latent noise.
    HostSeeded,
    /// The vendored engine's built-in RNG. Whether it is the CPU reference or
    /// the device stream is `[UNKNOWN]` until the vendored revision is pinned,
    /// so a leg under it never compares byte-wise against another leg.
    EngineDefault,
}

impl RngMode {
    /// Wire name recorded in every leg identity.
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::HostSeeded => "host_seeded",
            Self::EngineDefault => "engine_default_unpinned",
        }
    }
}

/// One leg's output as the guard sees it: producing backend, RNG mode, bytes.
#[derive(Clone, Copy)]
pub(super) struct ParityOutput<'a> {
    backend: &'static str,
    rng_mode: RngMode,
    bytes: &'a [u8],
}

/// Tag one leg's bytes with the backend that produced them and its RNG mode.
pub(super) fn output<'a>(
    pipeline: &'a dyn SdPipeline,
    rng_mode: RngMode,
    bytes: &'a [u8],
) -> ParityOutput<'a> {
    ParityOutput {
        backend: pipeline.backend_id(),
        rng_mode,
        bytes,
    }
}

/// Named failure of a byte-level parity comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ByteParityError {
    /// The legs ran under different RNG modes; each identity is `backend[mode]`.
    CrossRngMode { left: String, right: String },
    /// Same mode, different bytes; each side is its SHA-256.
    BytesDiverged {
        mode: &'static str,
        left: String,
        right: String,
    },
}

impl fmt::Display for ByteParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CrossRngMode { left, right } => write!(
                f,
                "cross-RNG-mode byte comparison refused: {left} vs {right}; only structural checks are valid across RNG modes"
            ),
            Self::BytesDiverged { mode, left, right } => {
                write!(
                    f,
                    "byte divergence under RNG mode '{mode}': {left} vs {right}"
                )
            }
        }
    }
}

/// Leg identity as the guard reports it: `backend[mode]`.
pub(super) fn identity(backend: &str, rng_mode: RngMode) -> String {
    format!("{backend}[{}]", rng_mode.name())
}

/// Byte-compare two legs. A mode mismatch is refused with both mode names
/// before any byte is inspected; it is never a silent skip.
pub(super) fn compare_parity_bytes(
    left: ParityOutput<'_>,
    right: ParityOutput<'_>,
) -> Result<(), ByteParityError> {
    if left.rng_mode != right.rng_mode {
        return Err(ByteParityError::CrossRngMode {
            left: identity(left.backend, left.rng_mode),
            right: identity(right.backend, right.rng_mode),
        });
    }
    if left.bytes != right.bytes {
        return Err(ByteParityError::BytesDiverged {
            mode: left.rng_mode.name(),
            left: sha256_hex(left.bytes),
            right: sha256_hex(right.bytes),
        });
    }
    Ok(())
}

#[test]
fn cross_rng_mode_byte_comparison_fails_loudly_with_mode_names() {
    let payload = b"byte-identical payload must not let a cross-mode comparison through";
    let host = output(&StubPipeline, RngMode::HostSeeded, payload);
    let engine = ParityOutput {
        backend: "sd-cpp",
        rng_mode: RngMode::EngineDefault,
        bytes: payload,
    };
    // Identical bytes do not matter: the mode mismatch is refused first.
    let refusal = compare_parity_bytes(host, engine)
        .expect_err("cross-mode byte comparison must be refused, not skipped");
    assert_eq!(
        refusal,
        ByteParityError::CrossRngMode {
            left: "stub[host_seeded]".to_owned(),
            right: "sd-cpp[engine_default_unpinned]".to_owned(),
        }
    );
    let message = refusal.to_string();
    assert!(message.contains("host_seeded"), "{message}");
    assert!(message.contains("engine_default_unpinned"), "{message}");
    // The refusal is symmetric in argument order.
    assert_eq!(
        compare_parity_bytes(engine, host).expect_err("refusal is symmetric"),
        ByteParityError::CrossRngMode {
            left: "sd-cpp[engine_default_unpinned]".to_owned(),
            right: "stub[host_seeded]".to_owned(),
        }
    );

    // Same mode but different bytes is a byte divergence, never a mode refusal.
    assert_eq!(
        compare_parity_bytes(
            output(&StubPipeline, RngMode::HostSeeded, b"left"),
            output(&StubPipeline, RngMode::HostSeeded, b"right"),
        )
        .expect_err("same-mode bytes that differ must fail"),
        ByteParityError::BytesDiverged {
            mode: "host_seeded",
            left: sha256_hex(b"left"),
            right: sha256_hex(b"right"),
        }
    );
}
