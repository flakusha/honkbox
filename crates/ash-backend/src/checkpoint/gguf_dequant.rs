// size-allow: 570 - reference decoders per dtype in one module
//! Reference CPU decode for GGUF scalar, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
//! `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` and `IQ4_XS` tensors.
//!
//! Provenance: `Q4_K` layout and scale/min unpacking translated from pinned
//! `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/ggml/src/ggml-quants.c`
//! (`get_scale_min_k4`, `dequantize_row_q4_K`), llama-cpp-sys-4 0.11.0 crate
//! SHA-256 `814738cddce0c910aa0f5192fd9d3e2ff7e447453e66326dd2f5df7f1375aea3`.
//! `Q8_0` block layout is from `ggml/src/ggml-common.h:251-256` and the decode
//! equation from `ggml/src/ggml-quants.c:556-570` at the same pin.
//! `IQ4_XS` and `Q4_1` layouts are from `block_iq4_xs`/`block_q4_1` in
//! `ggml/src/ggml-common.h` and their decode from `dequantize_row_iq4_xs`/
//! `dequantize_row_q4_1` in `ggml/src/ggml-quants.c`, llama-cpp-sys-4 0.12.0.
//! `Q4_0`, `Q5_0` and `Q5_1` layouts and decode are from `block_q4_0`,
//! `block_q5_0`, `block_q5_1`, `dequantize_row_q4_0`, `dequantize_row_q5_0`
//! and `dequantize_row_q5_1` in the same 0.12.0 tree. `Q3_K` and `Q2_K`
//! layouts and decode are from `block_q3_K`, `block_q2_K`,
//! `dequantize_row_q3_K` and `dequantize_row_q2_K` in the same tree.
//! `IQ2_XS`, `IQ3_XXS` and `MXFP4` layouts and decode are from
//! `block_iq2_xs`, `block_iq3_xxs`, `block_mxfp4`, `dequantize_row_iq2_xs`,
//! `dequantize_row_iq3_xxs` and `dequantize_row_mxfp4` in the same tree, with
//! `iq2xs_grid`, `iq3xxs_grid`, `ksigns_iq2xs`, `kmask_iq2xs` and
//! `kvalues_fp4` from `ggml-common.h`.
//! Modified to checked Rust slices, shared IEEE conversion and named errors.

use super::{GgufTensor, bfloat16_bits_to_f32, half_bits_to_f32, invalid};
use crate::dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES};
use std::io;

const Q4_0_VALUES: usize = 32;
const Q4_K_VALUES: usize = 256;
const Q4_K_BYTES: usize = 144;
const Q5_K_VALUES: usize = 256;
const Q5_K_BYTES: usize = 176;
const Q6_K_VALUES: usize = 256;
const Q6_K_BYTES: usize = 210;
const Q2_K_VALUES: usize = 256;
const Q2_K_BYTES: usize = 84;
const Q3_K_VALUES: usize = 256;
const Q3_K_BYTES: usize = 110;
const IQ4_NL_VALUES: usize = 32;
const IQ4_NL_BYTES: usize = 18;
const Q4_0_BYTES: usize = 18;
const Q4_1_VALUES: usize = 32;
const Q4_1_BYTES: usize = 20;
const Q5_0_VALUES: usize = 32;
const Q5_0_BYTES: usize = 22;
const Q5_1_VALUES: usize = 32;
const Q5_1_BYTES: usize = 24;
const IQ4_XS_VALUES: usize = 256;
const IQ4_XS_BYTES: usize = 136;
const MXFP4_VALUES: usize = 32;
const MXFP4_BYTES: usize = 17;
const NVFP4_VALUES: usize = 64;
const NVFP4_BYTES: usize = 36;
const NVFP4_SUB: usize = 16;
const IQ2_XS_VALUES: usize = 256;
const IQ2_XS_BYTES: usize = 74;
const IQ3_XXS_VALUES: usize = 256;
const IQ3_XXS_BYTES: usize = 98;
/// `kvalues_iq4nl` from `ggml-common.h` at the pinned vendor tree: a fixed
/// 16-entry non-linear table indexed by the stored nibble.
const IQ4_NL_TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// `kvalues_fp4` (`kvalues_mxfp4`) from `ggml-common.h` in
/// `vendor/llama-cpp-sys-4-0.12.0`: E2M1 magnitudes doubled, shared with NVFP4.
const MXFP4_KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `kmask_iq2xs` and `ksigns_iq2xs` from the same vendor file: entry `signs`
/// holds the sign-flip bits of eight values, tested with `KMASK_IQ2XS[j]`.
const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[allow(clippy::unreadable_literal)]
const KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15, 144, 17, 18, 147, 20, 149,
    150, 23, 24, 153, 154, 27, 156, 29, 30, 159, 160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170,
    43, 172, 45, 46, 175, 48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207, 80, 209, 210, 83, 212,
    85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95, 96, 225, 226, 99, 228, 101, 102, 231, 232,
    105, 106, 235, 108, 237, 238, 111, 240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123,
    252, 125, 126, 255,
];

/// `iq2xs_grid` from `ggml-common.h` in `vendor/llama-cpp-sys-4-0.12.0`: 512
/// eight-byte codebook entries indexed by the low nine bits of an `IQ2_XS`
/// word. Each byte is a magnitude (8, 25 or 43); signs come from
/// `KSIGNS_IQ2XS`. Copied verbatim.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
const IQ2_XS_GRID: [u64; 512] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
];

/// `iq3xxs_grid` from `ggml-common.h` in `vendor/llama-cpp-sys-4-0.12.0`: 256
/// four-byte codebook entries indexed by one stored byte. Copied verbatim.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
const IQ3_XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
];
/// Decode one validated GGUF tensor payload to flat f32 in file `ne` order.
///
/// Shape permutation belongs to the consumer; this function never infers a
/// model family or rewrites dimensions. Supported ggml types are F32 (0),
/// F16 (1), `Q4_0` (2), `Q4_1` (3), `Q5_0` (6), `Q5_1` (7), `Q8_0` (8),
/// `Q2_K` (10), `Q3_K` (11), `Q4_K` (12), `Q5_K` (13), `Q6_K` (14),
/// `IQ2_XS` (17), `IQ3_XXS` (18), `IQ4_NL` (20), `IQ4_XS` (23),
/// BF16 (30), `MXFP4` (39) and `NVFP4` (40).
// ponytail: block-aligned thread chunks capped at 8 workers; raise the cap
// if debug-build dequant on >8 cores becomes the measured bottleneck.
const MIN_BLOCKS_PER_WORKER: usize = 4096;

pub fn decode_gguf_tensor(bytes: &[u8], tensor: &GgufTensor) -> io::Result<Vec<f32>> {
    let elements = checked_elements(tensor)?;
    if bytes.len() != tensor.byte_len {
        return Err(invalid(format!(
            "GGUF tensor '{}': read {} bytes, expected {}",
            tensor.name,
            bytes.len(),
            tensor.byte_len
        )));
    }
    let (values_per_block, bytes_per_block) = row_block(tensor.dtype).ok_or_else(|| {
        invalid(format!(
            "GGUF tensor '{}': unsupported dtype {}",
            tensor.name, tensor.dtype
        ))
    })?;
    if elements % values_per_block != 0 {
        return Err(invalid(format!(
            "GGUF tensor '{}': element count {elements} is not a multiple of {values_per_block}",
            tensor.name
        )));
    }
    let blocks = elements / values_per_block;
    let expected = blocks.checked_mul(bytes_per_block).ok_or_else(|| {
        invalid(format!(
            "GGUF tensor '{}': byte length overflow",
            tensor.name
        ))
    })?;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "GGUF tensor '{}': payload has {} bytes, expected {expected}",
            tensor.name,
            bytes.len()
        )));
    }
    let max_workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(8);
    let workers = (blocks / MIN_BLOCKS_PER_WORKER).clamp(1, max_workers);
    if workers == 1 {
        return decode_slice(bytes, elements, tensor);
    }
    let mut slots: Vec<Option<io::Result<Vec<f32>>>> = (0..workers).map(|_| None).collect();
    let blocks_per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        for (worker, slot) in slots.iter_mut().enumerate() {
            let start = worker * blocks_per;
            if start >= blocks {
                break;
            }
            let end = (start + blocks_per).min(blocks);
            let chunk = &bytes[start * bytes_per_block..end * bytes_per_block];
            let chunk_elements = (end - start) * values_per_block;
            scope.spawn(move || *slot = Some(decode_slice(chunk, chunk_elements, tensor)));
        }
    });
    let mut out = Vec::with_capacity(elements);
    for slot in slots {
        out.extend(slot.unwrap_or_else(|| unreachable!("every worker ran"))?);
    }
    Ok(out)
}

fn decode_slice(bytes: &[u8], elements: usize, tensor: &GgufTensor) -> io::Result<Vec<f32>> {
    if let Some(decode) = block_decoder(tensor.dtype) {
        return decode(bytes, elements, &tensor.name);
    }
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{}': allocation failed", tensor.name)))?;
    match tensor.dtype {
        0 => out.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        ),
        1 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| half_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))),
        ),
        30 => out.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| bfloat16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))),
        ),
        _ => unreachable!("dtype validated above"),
    }
    Ok(out)
}

/// Decode one `IQ4_NL` block: `d` (F16) then 16 nibble bytes; byte `j`
/// carries value `j` in its low nibble and value `j + 16` in its high nibble.
fn iq4_nl_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let scale = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !scale.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite IQ4_NL scale in block {index}"
        )));
    }
    for (j, &quant) in block[2..].iter().enumerate() {
        out[j] = f32::from(IQ4_NL_TABLE[usize::from(quant & 0xF)]) * scale;
        out[j + 16] = f32::from(IQ4_NL_TABLE[usize::from(quant >> 4)]) * scale;
    }
    Ok(())
}

fn decode_iq4_nl(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (block, values)) in bytes
        .as_chunks::<IQ4_NL_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<IQ4_NL_VALUES>().0)
        .enumerate()
    {
        iq4_nl_block(block, values, name, index)?;
    }
    Ok(out)
}

#[allow(clippy::unnecessary_wraps)] // uniform BlockDecoder signature; MXFP4 blocks cannot fail
fn mxfp4_block(block: &[u8], out: &mut [f32], _name: &str, _index: usize) -> io::Result<()> {
    let scale = e8m0_to_f32_half(block[0]);
    for (j, &quant) in block[1..].iter().enumerate() {
        out[j] = f32::from(MXFP4_KVALUES[usize::from(quant & 0xF)]) * scale;
        out[j + 16] = f32::from(MXFP4_KVALUES[usize::from(quant >> 4)]) * scale;
    }
    Ok(())
}

/// E8M0 exponent byte to the half-scale float `2^(byte - 128)`, matching
/// `ggml_e8m0_to_fp32_half` (ggml-impl.h of llama-cpp-sys-4 0.12.0): two
/// denormal patterns below 2, then a normal exponent field of `byte - 1`.
fn e8m0_to_f32_half(byte: u8) -> f32 {
    let bits = if byte < 2 {
        0x0020_0000_u32 << byte
    } else {
        u32::from(byte - 1) << 23
    };
    f32::from_bits(bits)
}

fn decode_mxfp4(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(
        bytes,
        elements,
        name,
        MXFP4_VALUES,
        MXFP4_BYTES,
        mxfp4_block,
    )
}

/// Unsigned E4M3 (bias 7, 3 mantissa bits) scale byte returned as `raw * 0.5`,
/// matching `ggml_ue4m3_to_fp32` (`ggml-impl.h` of llama-cpp-sys-4 0.12.0).
/// `0` and `0x7F` (NaN) decode to zero.
fn ue4m3_to_f32_half(byte: u8) -> f32 {
    if byte == 0 || byte == 0x7F {
        return 0.0;
    }
    let exp = u32::from(byte >> 3);
    let man = byte & 0x7;
    if exp == 0 {
        // man * 2^-9 * 0.5 = man * 2^-10 (exact binary power).
        f32::from(man) * (1.0 / 1024.0)
    } else {
        // (1 + man/8) * 2^(exp - 8), encoded as a normal f32.
        f32::from_bits((119 + exp) << 23 | u32::from(man) << 20)
    }
}

/// Decode one `NVFP4` super-block: four 16-value sub-blocks, each with one
/// UE4M3 scale byte, followed by 32 packed E2M1 nibbles (pinned
/// `block_nvfp4` / `ggml_vec_dot_nvfp4_q8_0_generic` in vendor 0.12.0).
#[allow(clippy::unnecessary_wraps)] // uniform BlockDecoder signature; NVFP4 blocks cannot fail
fn nvfp4_block(block: &[u8], out: &mut [f32], _name: &str, _index: usize) -> io::Result<()> {
    for sub in 0..4 {
        let scale = ue4m3_to_f32_half(block[sub]);
        let start = 4 + sub * (NVFP4_SUB / 2);
        for (j, &quant) in block[start..start + NVFP4_SUB / 2].iter().enumerate() {
            out[sub * NVFP4_SUB + j] = f32::from(MXFP4_KVALUES[usize::from(quant & 0xF)]) * scale;
            out[sub * NVFP4_SUB + j + NVFP4_SUB / 2] =
                f32::from(MXFP4_KVALUES[usize::from(quant >> 4)]) * scale;
        }
    }
    Ok(())
}

fn decode_nvfp4(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(
        bytes,
        elements,
        name,
        NVFP4_VALUES,
        NVFP4_BYTES,
        nvfp4_block,
    )
}

/// Decode one `IQ2_XS` super-block: `d` (F16), 32 little-endian `qs` words and
/// eight scale bytes. Group `ib32` in `0..8` covers 32 values at `32 * ib32`;
/// its scale byte gives `d * (0.5 + half) * 0.25` for each half (`& 0xF` for
/// the first 16 values, `>> 4` for the second). Word `qs[4 * ib32 + l]` selects
/// eight codebook values `IQ2_XS_GRID[word & 511]` and sign byte
/// `KSIGNS_IQ2XS[word >> 9]` (`dequantize_row_iq2_xs`).
fn iq2_xs_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !d.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite IQ2_XS scale in block {index}"
        )));
    }
    for ib32 in 0..8 {
        let scale = block[66 + ib32];
        let db = [
            d * (0.5 + f32::from(scale & 0xF)) * 0.25,
            d * (0.5 + f32::from(scale >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let offset = 2 + 8 * ib32 + 2 * l;
            let word = u16::from_le_bytes([block[offset], block[offset + 1]]);
            let grid = IQ2_XS_GRID[usize::from(word & 511)].to_le_bytes();
            let signs = KSIGNS_IQ2XS[usize::from(word >> 9)];
            for (j, &magnitude) in grid.iter().enumerate() {
                let sign = if signs & KMASK_IQ2XS[j] == 0 {
                    1.0
                } else {
                    -1.0
                };
                out[32 * ib32 + 8 * l + j] = db[l / 2] * f32::from(magnitude) * sign;
            }
        }
    }
    Ok(())
}

fn decode_iq2_xs(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(
        bytes,
        elements,
        name,
        IQ2_XS_VALUES,
        IQ2_XS_BYTES,
        iq2_xs_block,
    )
}

/// Decode one `IQ3_XXS` super-block: `d` (F16), 64 grid-index bytes and 32
/// scale/sign bytes. Group `ib32` in `0..8` covers 32 values; its little-endian
/// `aux` word in the trailing 32 bytes gives scale `d * (0.5 + (aux >> 28)) *
/// 0.5`. For `l` in `0..4`, index pair `qs[2 * l]`/`qs[2 * l + 1]` selects two
/// four-value codebook entries and `KSIGNS_IQ2XS[(aux >> 7 * l) & 127]` the
/// signs (`dequantize_row_iq3_xxs`).
fn iq3_xxs_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !d.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite IQ3_XXS scale in block {index}"
        )));
    }
    for ib32 in 0..8 {
        let offset = 66 + 4 * ib32;
        let aux = u32::from_le_bytes([
            block[offset],
            block[offset + 1],
            block[offset + 2],
            block[offset + 3],
        ]);
        let scale = f32::from(u8::try_from(aux >> 28).expect("four-bit scale"));
        let db = d * (0.5 + scale) * 0.5;
        for l in 0..4 {
            let sign_index = usize::try_from((aux >> (7 * l)) & 127).expect("seven-bit index");
            let signs = KSIGNS_IQ2XS[sign_index];
            let grid1 = IQ3_XXS_GRID[usize::from(block[2 + 8 * ib32 + 2 * l])].to_le_bytes();
            let grid2 = IQ3_XXS_GRID[usize::from(block[3 + 8 * ib32 + 2 * l])].to_le_bytes();
            let flip = |bit: usize| {
                if signs & KMASK_IQ2XS[bit] == 0 {
                    1.0
                } else {
                    -1.0
                }
            };
            for j in 0..4 {
                out[32 * ib32 + 8 * l + j] = db * f32::from(grid1[j]) * flip(j);
                out[32 * ib32 + 8 * l + j + 4] = db * f32::from(grid2[j]) * flip(j + 4);
            }
        }
    }
    Ok(())
}

fn decode_iq3_xxs(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(
        bytes,
        elements,
        name,
        IQ3_XXS_VALUES,
        IQ3_XXS_BYTES,
        iq3_xxs_block,
    )
}
/// Decode one `Q4_1` block: `d` and `m` (F16 each) then 16 nibble bytes;
/// byte `j` carries value `j` in its low nibble and value `j + 16` in its
/// high nibble, and every value is `d * quant + m`.
fn q4_1_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    if !d.is_finite() || !m.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite Q4_1 scale/min in block {index}"
        )));
    }
    for (j, &quant) in block[4..].iter().enumerate() {
        out[j] = f32::from(quant & 0xF) * d + m;
        out[j + 16] = f32::from(quant >> 4) * d + m;
    }
    Ok(())
}

/// Decode one `IQ4_XS` block: `d` (F16), the little-endian `scales_h`, four
/// `scales_l` bytes and 128 nibble bytes. Sub-block `ib` in `0..8` covers 32
/// values with scale `d * (ls - 32)`, where `ls` joins the four low bits of
/// `scales_l[ib / 2]` (high half for odd `ib`) with two bits of `scales_h`,
/// and every quant indexes the shared `IQ4_NL_TABLE`.
fn iq4_xs_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !d.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite IQ4_XS scale in block {index}"
        )));
    }
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    for ib in 0..IQ4_XS_VALUES / 32 {
        let low = u16::from(block[4 + ib / 2] >> (4 * (ib % 2)) & 0xF);
        let ls = low | ((scales_h >> (2 * ib)) & 3) << 4;
        let scale = d * (f32::from(ls) - 32.0);
        let quants = &block[8 + ib * 16..8 + ib * 16 + 16];
        for (j, &quant) in quants.iter().enumerate() {
            out[ib * 32 + j] = scale * f32::from(IQ4_NL_TABLE[usize::from(quant & 0xF)]);
            out[ib * 32 + j + 16] = scale * f32::from(IQ4_NL_TABLE[usize::from(quant >> 4)]);
        }
    }
    Ok(())
}

fn decode_q4_1(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (block, values)) in bytes
        .as_chunks::<Q4_1_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<Q4_1_VALUES>().0)
        .enumerate()
    {
        q4_1_block(block, values, name, index)?;
    }
    Ok(out)
}

/// Decode one `Q4_0` block: `d` (F16) then 16 nibble bytes; byte `j`
/// carries value `j` in its low nibble and value `j + 16` in its high
/// nibble, and every value is `d * (quant - 8)`.
fn q4_0_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !d.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite Q4_0 scale in block {index}"
        )));
    }
    for (j, &quant) in block[2..].iter().enumerate() {
        out[j] = (f32::from(quant & 0xF) - 8.0) * d;
        out[j + 16] = (f32::from(quant >> 4) - 8.0) * d;
    }
    Ok(())
}

/// Decode one `Q5_0` block: `d` (F16), a little-endian 32-bit `qh` and 16
/// nibble bytes. The 5th bit of value `j` is bit `j` of `qh`, of value
/// `j + 16` it is bit `j + 16`, and every value is `d * (quant - 16)`.
fn q5_0_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !d.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite Q5_0 scale in block {index}"
        )));
    }
    let qh = [block[2], block[3], block[4], block[5]];
    for (j, &quant) in block[6..].iter().enumerate() {
        let low = (quant & 0xF) | ((qh[j / 8] >> (j % 8)) & 1) << 4;
        let high = (quant >> 4) | ((qh[(j + 16) / 8] >> ((j + 16) % 8)) & 1) << 4;
        out[j] = (f32::from(low) - 16.0) * d;
        out[j + 16] = (f32::from(high) - 16.0) * d;
    }
    Ok(())
}

/// Decode one `Q5_1` block: `d` and `m` (F16 each), a little-endian 32-bit
/// `qh` and 16 nibble bytes. The 5th bit works as for `Q5_0`, and every
/// value is `d * quant + m`.
fn q5_1_block(block: &[u8], out: &mut [f32], name: &str, index: usize) -> io::Result<()> {
    let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    if !d.is_finite() || !m.is_finite() {
        return Err(invalid(format!(
            "GGUF tensor '{name}': non-finite Q5_1 scale/min in block {index}"
        )));
    }
    let qh = [block[4], block[5], block[6], block[7]];
    for (j, &quant) in block[8..].iter().enumerate() {
        let low = (quant & 0xF) | ((qh[j / 8] >> (j % 8)) & 1) << 4;
        let high = (quant >> 4) | ((qh[(j + 16) / 8] >> ((j + 16) % 8)) & 1) << 4;
        out[j] = f32::from(low) * d + m;
        out[j + 16] = f32::from(high) * d + m;
    }
    Ok(())
}

/// One block decoder: `(block, values, tensor name, block index)`.
type BlockDecoder = fn(&[u8], &mut [f32], &str, usize) -> io::Result<()>;

/// Decode a quantized payload with one per-block decoder shared by the
/// whole-tensor and row entry points.
fn decode_blocks(
    bytes: &[u8],
    elements: usize,
    name: &str,
    values_per_block: usize,
    bytes_per_block: usize,
    block: BlockDecoder,
) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (chunk, values)) in bytes
        .chunks_exact(bytes_per_block)
        .zip(out.chunks_mut(values_per_block))
        .enumerate()
    {
        block(chunk, values, name, index)?;
    }
    Ok(out)
}

fn decode_q4_0(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(bytes, elements, name, Q4_0_VALUES, Q4_0_BYTES, q4_0_block)
}

fn decode_q5_0(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(bytes, elements, name, Q5_0_VALUES, Q5_0_BYTES, q5_0_block)
}

fn decode_q5_1(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    decode_blocks(bytes, elements, name, Q5_1_VALUES, Q5_1_BYTES, q5_1_block)
}
fn decode_iq4_xs(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    out.resize(elements, 0.0);
    for (index, (block, values)) in bytes
        .as_chunks::<IQ4_XS_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<IQ4_XS_VALUES>().0)
        .enumerate()
    {
        iq4_xs_block(block, values, name, index)?;
    }
    Ok(out)
}

/// ggml type ids the decoders in this module accept. [`row_block`] is the
/// match both decoders dispatch through; this list is pinned against it by
/// test so the server support verdict can read coverage from one place.
pub const SUPPORTED_GGML_DTYPES: &[u32] = &[
    0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 17, 18, 20, 23, 30, 39, 40,
];

/// Values and payload bytes in one quant block of `dtype`, when a row of it
/// can be decoded by [`decode_gguf_row`]. `None` names an unsupported type.
#[must_use]
pub fn row_block(dtype: u32) -> Option<(usize, usize)> {
    match dtype {
        0 => Some((1, 4)),
        1 | 30 => Some((1, 2)),
        2 => Some((Q4_0_VALUES, Q4_0_BYTES)),
        3 => Some((Q4_1_VALUES, Q4_1_BYTES)),
        6 => Some((Q5_0_VALUES, Q5_0_BYTES)),
        7 => Some((Q5_1_VALUES, Q5_1_BYTES)),
        8 => Some((Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES)),
        10 => Some((Q2_K_VALUES, Q2_K_BYTES)),
        11 => Some((Q3_K_VALUES, Q3_K_BYTES)),
        12 => Some((Q4_K_VALUES, Q4_K_BYTES)),
        13 => Some((Q5_K_VALUES, Q5_K_BYTES)),
        14 => Some((Q6_K_VALUES, Q6_K_BYTES)),
        17 => Some((IQ2_XS_VALUES, IQ2_XS_BYTES)),
        18 => Some((IQ3_XXS_VALUES, IQ3_XXS_BYTES)),
        20 => Some((IQ4_NL_VALUES, IQ4_NL_BYTES)),
        23 => Some((IQ4_XS_VALUES, IQ4_XS_BYTES)),
        39 => Some((MXFP4_VALUES, MXFP4_BYTES)),
        40 => Some((NVFP4_VALUES, NVFP4_BYTES)),
        _ => None,
    }
}

/// Block decoder returning a freshly decoded vector.
type TensorDecoder = fn(&[u8], usize, &str) -> io::Result<Vec<f32>>;

/// Block decoder for each dtype [`row_block`] admits beyond the plain
/// F32/F16/BF16 tails, or `None` for those.
fn block_decoder(dtype: u32) -> Option<TensorDecoder> {
    Some(match dtype {
        2 => decode_q4_0,
        3 => decode_q4_1,
        6 => decode_q5_0,
        7 => decode_q5_1,
        8 => decode_q8_0,
        10 => decode_q2_k,
        11 => decode_q3_k,
        12 => decode_q4_k,
        13 => decode_q5_k,
        14 => decode_q6_k,
        17 => decode_iq2_xs,
        18 => decode_iq3_xxs,
        20 => decode_iq4_nl,
        23 => decode_iq4_xs,
        39 => decode_mxfp4,
        40 => decode_nvfp4,
        _ => return None,
    })
}

/// Whole-block row decoders shared by [`decode_gguf_tensor`] and [`decode_gguf_row`].
fn decode_block_tensor_row(
    dtype: u32,
    bytes: &[u8],
    elements: usize,
    name: &str,
) -> Option<io::Result<Vec<f32>>> {
    Some(match dtype {
        2 => decode_q4_0(bytes, elements, name),
        6 => decode_q5_0(bytes, elements, name),
        7 => decode_q5_1(bytes, elements, name),
        8 => decode_q8_0(bytes, elements, name),
        10 => decode_q2_k(bytes, elements, name),
        11 => decode_q3_k(bytes, elements, name),
        12 => decode_q4_k(bytes, elements, name),
        13 => decode_q5_k(bytes, elements, name),
        14 => decode_q6_k(bytes, elements, name),
        17 => decode_iq2_xs(bytes, elements, name),
        18 => decode_iq3_xxs(bytes, elements, name),
        39 => decode_mxfp4(bytes, elements, name),
        40 => decode_nvfp4(bytes, elements, name),
        _ => return None,
    })
}
/// Decode one row of `out.len()` values from a tensor payload slice.
///
/// Row-level counterpart of [`decode_gguf_tensor`] for sparse readers that
/// never hold a whole tensor: every dtype [`row_block`] admits (F32, F16,
/// BF16, the `Q*`/`IQ*` block formats, `MXFP4` and `NVFP4`) is supported; any other
/// dtype is a named error, never a silent fallback.
pub fn decode_gguf_row(dtype: u32, bytes: &[u8], out: &mut [f32]) -> io::Result<()> {
    let (values_per_block, bytes_per_block) = row_block(dtype).ok_or_else(|| {
        invalid(format!(
            "GGUF row: unsupported dtype {dtype}; supported are F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ3_XXS, IQ4_NL, IQ4_XS and MXFP4"
        ))
    })?;
    if out.is_empty() || !out.len().is_multiple_of(values_per_block) {
        return Err(invalid(format!(
            "GGUF row: {} values is not a non-zero multiple of {values_per_block}",
            out.len()
        )));
    }
    let expected = out.len() / values_per_block * bytes_per_block;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "GGUF row: payload has {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    if let Some(decoded) = decode_block_tensor_row(dtype, bytes, out.len(), "row") {
        out.copy_from_slice(&decoded?);
        return Ok(());
    }
    if dtype == 20 {
        for (index, (block, values)) in bytes
            .as_chunks::<IQ4_NL_BYTES>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<IQ4_NL_VALUES>().0)
            .enumerate()
        {
            iq4_nl_block(block, values, "row", index)?;
        }
        return Ok(());
    }
    if dtype == 3 {
        for (index, (block, values)) in bytes
            .as_chunks::<Q4_1_BYTES>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<Q4_1_VALUES>().0)
            .enumerate()
        {
            q4_1_block(block, values, "row", index)?;
        }
        return Ok(());
    }
    if dtype == 23 {
        for (index, (block, values)) in bytes
            .as_chunks::<IQ4_XS_BYTES>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<IQ4_XS_VALUES>().0)
            .enumerate()
        {
            iq4_xs_block(block, values, "row", index)?;
        }
        return Ok(());
    }
    match dtype {
        0 => out
            .iter_mut()
            .zip(bytes.as_chunks::<4>().0)
            .for_each(|(value, chunk)| *value = f32::from_le_bytes(*chunk)),
        1 => out
            .iter_mut()
            .zip(bytes.as_chunks::<2>().0)
            .for_each(|(value, chunk)| *value = half_bits_to_f32(u16::from_le_bytes(*chunk))),
        30 => out
            .iter_mut()
            .zip(bytes.as_chunks::<2>().0)
            .for_each(|(value, chunk)| *value = bfloat16_bits_to_f32(u16::from_le_bytes(*chunk))),
        _ => unreachable!("dtype validated above"),
    }
    Ok(())
}

fn checked_elements(tensor: &GgufTensor) -> io::Result<usize> {
    if tensor.shape.is_empty() {
        return Err(invalid(format!(
            "GGUF tensor '{}': empty shape",
            tensor.name
        )));
    }
    tensor.shape.iter().try_fold(1usize, |elements, &dim| {
        if dim == 0 {
            return Err(invalid(format!(
                "GGUF tensor '{}': zero dimension",
                tensor.name
            )));
        }
        elements.checked_mul(dim).ok_or_else(|| {
            invalid(format!(
                "GGUF tensor '{}': element count overflow",
                tensor.name
            ))
        })
    })
}

/// Decode `Q8_0`: one F16 scale followed by 32 signed `int8` quants per block.
fn decode_q8_0(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{name}': allocation failed")))?;
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        // Real FP8->Q8_0 MoE checkpoints carry non-finite F16 scales in some
        // blocks; zero those blocks instead of aborting the whole tensor.
        let raw_scale = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let scale = if raw_scale.is_finite() {
            raw_scale
        } else {
            0.0
        };
        for &quant in &block[2..] {
            out.push(f32::from(quant.cast_signed()) * scale);
        }
    }
    Ok(out)
}

fn decode_q4_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{name}': allocation failed")))?;
    for (block_index, block) in bytes.as_chunks::<Q4_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q4_K scale in block {block_index}"
            )));
        }
        let scales = &block[4..16];
        for half in 0..4 {
            let quant = &block[16 + half * 32..48 + half * 32];
            let (scale, min) = scale_min(scales, half * 2);
            let scale = d * f32::from(scale);
            let min = dmin * f32::from(min);
            out.extend(
                quant
                    .iter()
                    .map(|byte| scale * f32::from(byte & 0x0f) - min),
            );
            let (scale, min) = scale_min(scales, half * 2 + 1);
            let scale = d * f32::from(scale);
            let min = dmin * f32::from(min);
            out.extend(quant.iter().map(|byte| scale * f32::from(byte >> 4) - min));
        }
    }
    Ok(out)
}

fn reserve_out(elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|_| invalid(format!("GGUF tensor '{name}': allocation failed")))?;
    Ok(out)
}

/// Decode `Q5_K` (`dequantize_row_q5_K`, ggml-quants.c of llama-cpp-sys-4
/// 0.12.0; block layout `block_q5_K`, ggml-common.h).
///
/// A 256-value block is `d` (F16), `dmin` (F16), twelve scale/min bytes
/// (`get_scale_min_k4`, as for `Q4_K`), 32 high-bit bytes `qh` and 128 low
/// nibbles `qs`. Half `h` in `0..4` covers `qs[32h..32h+32]`; the masks start
/// at `u1 = 1`, `u2 = 2` and shift left by two per half:
///
/// * low nibble: `d * sc * ((qs[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - dmin * m`
/// * high nibble: `d * sc' * ((qs[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - dmin * m'`
fn decode_q5_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    for (block_index, block) in bytes.as_chunks::<Q5_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q5_K scale in block {block_index}"
            )));
        }
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];
        for half in 0..4 {
            let quant = &qs[half * 32..half * 32 + 32];
            let high = qh;
            let (u1, u2) = (1_u8 << (half * 2), 2_u8 << (half * 2));
            let (scale, min) = scale_min(scales, half * 2);
            let (scale, min) = (d * f32::from(scale), dmin * f32::from(min));
            out.extend(quant.iter().zip(high).map(|(&low, &high)| {
                scale * f32::from((low & 0x0f) + if high & u1 != 0 { 16 } else { 0 }) - min
            }));
            let (scale, min) = scale_min(scales, half * 2 + 1);
            let (scale, min) = (d * f32::from(scale), dmin * f32::from(min));
            out.extend(quant.iter().zip(high).map(|(&low, &high)| {
                scale * f32::from((low >> 4) + if high & u2 != 0 { 16 } else { 0 }) - min
            }));
        }
    }
    Ok(out)
}

/// Decode `Q6_K` (`dequantize_row_q6_K`, same sources).
///
/// A 256-value block is `ql[128]` (low nibbles), `qh[64]` (two-bit highs),
/// sixteen signed 8-bit scales and `d` (F16) at the end. For chunk `n` in
/// `0..2` (`ql + 64n`, `qh + 32n`, `sc + 8n`) and `l` in `0..32`, `is = l/16`:
///
/// * `q1 = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4) - 32` -> `y[l]`
/// * `q2 = (ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4) - 32` -> `y[l+32]`
/// * `q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4) - 32` -> `y[l+64]`
/// * `q4 = (ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4) - 32` -> `y[l+96]`
///
/// each scaled by `d * sc[is + {0,2,4,6}]`.
fn decode_q6_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    for (block_index, block) in bytes.as_chunks::<Q6_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[208], block[209]]));
        if !d.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q6_K scale in block {block_index}"
            )));
        }
        let ql = &block[..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let quant = |low: u8, bits: u8, shift: u32| -> f32 {
            f32::from((low & 0x0f) | (((bits >> shift) & 3) << 4)) - 32.0
        };
        let quant_high = |low: u8, bits: u8, shift: u32| -> f32 {
            f32::from((low >> 4) | (((bits >> shift) & 3) << 4)) - 32.0
        };
        let apply_scale =
            |value: f32, group_scale: u8| d * f32::from(group_scale.cast_signed()) * value;
        for chunk in 0..2 {
            let ql = &ql[chunk * 64..chunk * 64 + 64];
            let qh = &qh[chunk * 32..chunk * 32 + 32];
            let sc = &scales[chunk * 8..chunk * 8 + 8];
            for l in 0..32 {
                out.push(apply_scale(quant(ql[l], qh[l], 0), sc[l / 16]));
            }
            for l in 0..32 {
                out.push(apply_scale(quant(ql[l + 32], qh[l], 2), sc[l / 16 + 2]));
            }
            for l in 0..32 {
                out.push(apply_scale(quant_high(ql[l], qh[l], 4), sc[l / 16 + 4]));
            }
            for l in 0..32 {
                out.push(apply_scale(
                    quant_high(ql[l + 32], qh[l], 6),
                    sc[l / 16 + 6],
                ));
            }
        }
    }
    Ok(out)
}

fn scale_min(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 0x0f) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

/// Decode `Q2_K` (`dequantize_row_q2_K`, ggml-quants.c of llama-cpp-sys-4
/// 0.12.0; block layout `block_q2_K`, ggml-common.h).
///
/// A 256-value block is `scales[16]`, `qs[64]`, `d` (F16) and `dmin` (F16).
/// Group `g` in `0..16` covers 16 values at `(g / 8) * 128 + (g % 8) * 16`:
/// its 2-bit quants are bits `2 * ((g % 8) / 2)` of
/// `qs[(g / 8) * 32 + (g % 2) * 16 + l]`, its 4-bit scale is `scales[g] & 0xF`
/// and its 4-bit min is `scales[g] >> 4`, so every value is
/// `d * scale * q - dmin * min`.
fn decode_q2_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    for (block_index, block) in bytes.as_chunks::<Q2_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[80], block[81]]));
        let dmin = half_bits_to_f32(u16::from_le_bytes([block[82], block[83]]));
        if !d.is_finite() || !dmin.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q2_K scale/min in block {block_index}"
            )));
        }
        let scales = &block[..16];
        let qs = &block[16..80];
        for group in 0..16 {
            let scale = scales[group];
            let dl = d * f32::from(scale & 0x0f);
            let ml = dmin * f32::from(scale >> 4);
            let shift = 2 * ((group % 8) / 2);
            let quant = &qs[(group / 8) * 32 + (group % 2) * 16..][..16];
            out.extend(
                quant
                    .iter()
                    .map(|byte| dl * f32::from((byte >> shift) & 3) - ml),
            );
        }
    }
    Ok(out)
}

/// Decode `Q3_K` (`dequantize_row_q3_K`, same sources).
///
/// A 256-value block is `hmask[32]`, `qs[64]`, twelve scale bytes and `d`
/// (F16) at the end. [`q3_k_scales`] expands the scale bytes to sixteen
/// six-bit values biased by 32. Group `g` in `0..16` covers 16 values at
/// `(g / 8) * 128 + (g % 8) * 16`: its 2-bit low quants are bits
/// `2 * ((g % 8) / 2)` of `qs[(g / 8) * 32 + (g % 2) * 16 + l]`, and bit
/// `(g / 8) * 4 + (g % 8) / 2` of `hmask[(g % 2) * 16 + l]` is the third
/// bit: when set the quant stays `low`, when clear it is `low - 4`. Every
/// value is `d * (scale - 32) * quant`.
fn decode_q3_k(bytes: &[u8], elements: usize, name: &str) -> io::Result<Vec<f32>> {
    let mut out = reserve_out(elements, name)?;
    for (block_index, block) in bytes.as_chunks::<Q3_K_BYTES>().0.iter().enumerate() {
        let d = half_bits_to_f32(u16::from_le_bytes([block[108], block[109]]));
        if !d.is_finite() {
            return Err(invalid(format!(
                "GGUF tensor '{name}': non-finite Q3_K scale in block {block_index}"
            )));
        }
        let hmask = &block[..32];
        let qs = &block[32..96];
        let scales = q3_k_scales(&block[96..108]);
        for group in 0..16 {
            let dl = d * (f32::from(scales[group]) - 32.0);
            let shift = 2 * ((group % 8) / 2);
            let mask = 1_u8 << ((group / 8) * 4 + (group % 8) / 2);
            let quant = &qs[(group / 8) * 32 + (group % 2) * 16..][..16];
            let high = &hmask[(group % 2) * 16..][..16];
            out.extend(quant.iter().zip(high).map(|(&low, &high)| {
                let low = f32::from((low >> shift) & 3);
                let high = if high & mask != 0 { 0.0 } else { 4.0 };
                dl * (low - high)
            }));
        }
    }
    Ok(out)
}

/// Expand the twelve `Q3_K` scale bytes into sixteen six-bit scales.
///
/// Bytes `0..8` hold the low nibbles (even scale in the low half, odd in the
/// high half); byte `8 + k` holds the two high bits of scales `k`, `4 + k`,
/// `8 + k` and `12 + k` as bit pairs 0-1, 2-3, 4-5 and 6-7. The stored values
/// are biased by 32; this returns them raw as `i8` and [`decode_q3_k`]
/// subtracts the bias.
fn q3_k_scales(bytes: &[u8]) -> [i8; 16] {
    let mut scales = [0_i8; 16];
    for k in 0..4 {
        let high = bytes[8 + k];
        scales[k] = ((bytes[k] & 0xF) | ((high & 3) << 4)).cast_signed();
        scales[4 + k] = ((bytes[4 + k] & 0xF) | (((high >> 2) & 3) << 4)).cast_signed();
        scales[8 + k] = ((bytes[k] >> 4) | (((high >> 4) & 3) << 4)).cast_signed();
        scales[12 + k] = ((bytes[4 + k] >> 4) | (((high >> 6) & 3) << 4)).cast_signed();
    }
    scales
}
#[cfg(test)]
#[path = "gguf_dequant/tests.rs"]
mod tests;
