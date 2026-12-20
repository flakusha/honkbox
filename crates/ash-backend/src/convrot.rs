//! ConvRot W8A8 reference arithmetic for group size 256 (CPU only).
//!
//! ConvRot is a compute scheme, **not a GGUF dtype**: the weight stays `I8`
//! with a separate `F32` scale per output row, and the activation is rotated by
//! an orthonormal 256-point Walsh-Hadamard transform and then symmetrically
//! quantized to `I8` per token row. The integer GEMM is `I8 x I8 -> I32`, and
//! the result is dequantized to `F32` with
//! `acc * weight_scale[row] * x_scale[token] + bias[row]`.
//!
//! # Provenance
//!
//! Formulation read from the vendored sources (both trees are
//! AGPL-3.0-or-later; this crate is covered by the repository license and the
//! `REUSE.toml` annotations, and `vendor/` is fetched scratch, never
//! committed):
//!
//! - `vendor/audio-cpp-sys-0.9.0/audio.cpp/external/ggml/src/ggml-cuda/convrot-linear.cu`
//!   - `:17-24` four-point butterfly `h4_row_dot`
//!   - `:91-105` four stages, strides 1/4/16/64, each stage scaled by 0.5
//!   - `:108-118` per-token max-abs scale `max/127`, round-to-nearest, clamp
//!   - `:122-146` dequantization `acc * weight_scale * x_scale (+ bias)`
//!   - `:157` group size 256 asserted
//!   - `:222-241` `cublasGemmEx` with `CUDA_R_8I` operands and
//!     `CUBLAS_COMPUTE_32I`
//! - `vendor/diffusion-rs/sys/stable-diffusion.cpp/src/core/cuda/convrot_kernel.h`
//!   - `:35-41` the same butterfly `convrot_h4_cuda`
//!   - `:122`, `:196` normalization by 1/16 applied before the stages
//!   - `:144-171`, `:207-225` the same stride order and stage writes
//!   - `:229-260` per-row scale and INT8 clamp
//!
//! Normalization placement differs between the vendors but not the result:
//! the ggml CUDA kernel folds `0.5` into each of the four stages
//! (`0.5^4 = 1/16`), sd.cpp multiplies the input by `1/16` before the stages,
//! and this reference runs the four unscaled stages and normalizes once at the
//! end. The transform is linear, so all three are the same orthonormal
//! transform.
//!
//! # Rounding
//!
//! Both vendors convert with round-to-nearest-even (`__float2int_rn`); this
//! module uses `f32::round_ties_even`. The ggml CUDA kernel clamps to
//! `[-128, 127]` and floors the scale at `1e-8`; sd.cpp clamps to `[-127, 127]`
//! and uses a zero scale for an all-zero row. This reference follows sd.cpp
//! (`max/127`, zero row -> zero scale and zero bytes), the symmetric INT8
//! convention.

/// ConvRot group size: the only size the ggml CUDA op accepts
/// (`convrot-linear.cu:157`; sd.cpp validates `{1,4,16,64,256}` upstream).
pub const GROUP_SIZE: usize = 256;

/// One four-point butterfly output `d`: row `d` of
/// `H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`, matching
/// `h4_row_dot` (`convrot-linear.cu:17-24`) and `convrot_h4_cuda`
/// (`convrot_kernel.h:35-41`).
#[must_use]
fn h4(d: usize, x: [f32; 4]) -> f32 {
    let [x0, x1, x2, x3] = x;
    match d {
        0 => x0 + x1 + x2 - x3,
        1 => x0 + x1 - x2 + x3,
        2 => x0 - x1 + x2 + x3,
        _ => -x0 + x1 + x2 + x3,
    }
}

fn is_power_of_four(n: usize) -> bool {
    n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2)
}

/// Apply the four butterfly stages (strides 1, 4, 16, 64) in place, stopping
/// at the vector length and without normalization.
///
/// For a length `4^m` slice this computes `H4^(x)m x`, exactly the vendor
/// stage order (`convrot-linear.cu:91-105`; `convrot_kernel.h:207-225`).
///
/// # Panics
///
/// If `x.len()` is not a power of four.
pub fn butterfly_in_place(x: &mut [f32]) {
    assert!(
        is_power_of_four(x.len()),
        "butterfly length must be a power of four, got {}",
        x.len()
    );
    for stride in [1_usize, 4, 16, 64] {
        if stride >= x.len() {
            break;
        }
        for base in (0..x.len()).step_by(4 * stride) {
            for lane in 0..stride {
                let i = base + lane;
                let v = [x[i], x[i + stride], x[i + 2 * stride], x[i + 3 * stride]];
                for d in 0..4 {
                    x[i + d * stride] = h4(d, v);
                }
            }
        }
    }
}

/// Orthonormal ConvRot rotation of one 256-wide group: the four butterfly
/// stages followed by the final `1/16` normalization
/// (`convrot_kernel.h:122,:196`; the CUDA kernel's per-stage `0.5` gives the
/// same total).
///
/// # Panics
///
/// If `group.len() != 256`.
pub fn rotate_group(group: &mut [f32]) {
    assert_eq!(group.len(), GROUP_SIZE, "ConvRot group size is 256");
    butterfly_in_place(group);
    for v in group.iter_mut() {
        *v *= 1.0 / 16.0;
    }
}

/// Quantize one row symmetrically to INT8, returning the row scale.
///
/// `scale = max|x| / 127`; an all-zero row gets scale 0 and all-zero bytes.
/// Bytes round to nearest even and saturate to `[-127, 127]`
/// (`convrot_kernel.h:245,:256-260`).
///
/// # Panics
///
/// If `values` and `out` have different lengths.
pub fn quantize_row(values: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(values.len(), out.len(), "quantize_row length mismatch");
    let max_abs = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    if max_abs == 0.0 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    for (q, v) in out.iter_mut().zip(values) {
        *q = saturate_i8(*v / scale);
    }
    scale
}

// The clamp below bounds the value, so the float-to-int cast cannot truncate.
#[allow(clippy::cast_possible_truncation)]
fn saturate_i8(v: f32) -> i8 {
    v.round_ties_even().clamp(-127.0, 127.0) as i8
}

/// Rotate every 256-wide group of every token row, then quantize each token
/// row. Returns `(qx, x_scale)` with `qx` row-major `[token][k]`.
///
/// The rotation is per group but the scale is per token row, over the whole
/// `k` (`convrot-linear.cu:108-118`).
///
/// # Panics
///
/// If `x.len() != tokens * k` or `k` is not a positive multiple of 256.
pub fn quantize_activation(x: &[f32], tokens: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(x.len(), tokens * k, "activation length mismatch");
    assert!(
        k > 0 && k.is_multiple_of(GROUP_SIZE),
        "k must be a multiple of 256"
    );
    let mut rotated = x.to_vec();
    for group in rotated.as_chunks_mut::<GROUP_SIZE>().0 {
        rotate_group(group);
    }
    let mut qx = vec![0_i8; tokens * k];
    let mut x_scale = vec![0.0_f32; tokens];
    for (token, (row, q_row)) in rotated
        .chunks_exact(k)
        .zip(qx.chunks_exact_mut(k))
        .enumerate()
    {
        x_scale[token] = quantize_row(row, q_row);
    }
    (qx, x_scale)
}

/// Quantize each output row of an `F32` weight matrix `[rows][k]` to INT8 with
/// one scale per row (`convrot-linear.cu:281`: `weight_scale` has one entry per
/// output row). No rotation: the vendor op receives the weight already
/// prepared.
///
/// # Panics
///
/// If `w.len() != rows * k` or `k == 0`.
pub fn quantize_weight_rows(w: &[f32], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(w.len(), rows * k, "weight length mismatch");
    assert!(k > 0, "k must be positive");
    let mut qw = vec![0_i8; rows * k];
    let mut weight_scale = vec![0.0_f32; rows];
    for (row, (src, dst)) in w.chunks_exact(k).zip(qw.chunks_exact_mut(k)).enumerate() {
        weight_scale[row] = quantize_row(src, dst);
    }
    (qw, weight_scale)
}

/// `I8 x I8 -> I32` reference GEMM:
/// `out[token][row] = sum_j weight[row][j] * x[token][j]`.
///
/// Operand order matches the vendor `cublasGemmEx` call
/// (`convrot-linear.cu:222-241`).
///
/// # Panics
///
/// If `weight.len() != rows * k` or `x.len() != tokens * k`.
pub fn gemm_i8_i32(weight: &[i8], x: &[i8], rows: usize, tokens: usize, k: usize) -> Vec<i32> {
    assert_eq!(weight.len(), rows * k, "weight length mismatch");
    assert_eq!(x.len(), tokens * k, "activation length mismatch");
    let mut out = vec![0_i32; tokens * rows];
    for token in 0..tokens {
        for row in 0..rows {
            let mut acc = 0_i32;
            for j in 0..k {
                acc += i32::from(weight[row * k + j]) * i32::from(x[token * k + j]);
            }
            out[token * rows + row] = acc;
        }
    }
    out
}

/// `F32` dequantization of an `I32` accumulator:
/// `acc * weight_scale[row] * x_scale[token] + bias[row]`, in the vendor's
/// multiply order (`convrot-linear.cu:141-144`).
///
/// # Panics
///
/// If `acc.len() != tokens * rows`, `weight_scale.len() != rows`,
/// `x_scale.len() != tokens`, or a provided `bias` is not `rows` long.
#[allow(clippy::cast_precision_loss)] // i32 -> f32 matches the vendor static_cast
pub fn dequantize_i32(
    acc: &[i32],
    weight_scale: &[f32],
    x_scale: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    tokens: usize,
) -> Vec<f32> {
    assert_eq!(acc.len(), tokens * rows, "accumulator length mismatch");
    assert_eq!(weight_scale.len(), rows, "weight scale length mismatch");
    assert_eq!(x_scale.len(), tokens, "activation scale length mismatch");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), rows, "bias length mismatch");
    }
    let mut out = vec![0.0_f32; tokens * rows];
    for (token, &token_scale) in x_scale.iter().enumerate() {
        for row in 0..rows {
            let i = token * rows + row;
            let mut value = (acc[i] as f32) * weight_scale[row] * token_scale;
            if let Some(bias) = bias {
                value += bias[row];
            }
            out[i] = value;
        }
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)] // small indices and INT8 magnitudes
mod tests {
    use super::*;

    const H4: [[f32; 4]; 4] = [
        [1.0, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];

    /// Dense `H4^(x)m` for `n = 4^m`, the unnormalized Hadamard matrix the
    /// butterfly stages should reproduce.
    fn dense_hadamard(n: usize) -> Vec<f32> {
        let mut m = vec![1.0_f32];
        let mut d = 1;
        while d < n {
            let mut next = vec![0.0_f32; 16 * d * d];
            for r in 0..4 * d {
                for c in 0..4 * d {
                    next[r * 4 * d + c] = H4[r / d][c / d] * m[(r % d) * d + (c % d)];
                }
            }
            m = next;
            d *= 4;
        }
        m
    }

    /// Deterministic, exactly representable fixed vector.
    fn fixed(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37) % 101) as f32 / 8.0 - 6.0)
            .collect()
    }

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn butterfly_matches_dense_hadamard() {
        for n in [4, 16, 64, 256] {
            let x = fixed(n);
            let mut got = x.clone();
            butterfly_in_place(&mut got);
            let h = dense_hadamard(n);
            for r in 0..n {
                let want: f32 = (0..n).map(|c| h[r * n + c] * x[c]).sum();
                assert!(
                    close(got[r], want, 1e-2 * n as f32),
                    "n={n} row={r}: got {} want {want}",
                    got[r]
                );
            }
        }
    }

    #[test]
    fn rotation_is_orthonormal_on_fixed_vectors() {
        // Rotated one-hot vectors are rows of H/16 (entries +-1/16), so their
        // pairwise dot products are exact: <H e_i, H e_j> = delta_ij is
        // H H^T = I (H is symmetric).
        let basis: Vec<Vec<f32>> = (0..8)
            .map(|i| {
                let mut e = vec![0.0_f32; 256];
                e[i * 31] = 1.0;
                rotate_group(&mut e);
                e
            })
            .collect();
        for (a, u) in basis.iter().enumerate() {
            for (b, v) in basis.iter().enumerate() {
                let dot: f32 = u.iter().zip(v).map(|(x, y)| x * y).sum();
                let want = if a == b { 1.0 } else { 0.0 };
                assert!(close(dot, want, 1e-6), "H H^T [{a},{b}] = {dot}");
            }
        }

        // Two rotations are the identity for a fixed vector.
        let x = fixed(256);
        let mut y = x.clone();
        rotate_group(&mut y);
        rotate_group(&mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!(close(*a, *b, 1e-4), "{a} != {b}");
        }
    }

    #[test]
    fn quantize_row_hand_computed() {
        let mut q = [0_i8; 8];
        let scale = quantize_row(&[0.0, 63.5, -127.0, 127.0, 0.5, 1.5, 2.5, -0.5], &mut q);
        assert_eq!(scale, 1.0);
        // Ties to even: 63.5 -> 64, 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -0.5 -> 0.
        assert_eq!(q, [0, 64, -127, 127, 0, 2, 2, 0]);

        let mut q = [0_i8; 4];
        let scale = quantize_row(&[1.0, 3.0, 5.0, -254.0], &mut q);
        assert_eq!(scale, 2.0);
        // 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -127 -> -127.
        assert_eq!(q, [0, 2, 2, -127]);

        let mut q = [9_i8; 4];
        assert_eq!(quantize_row(&[0.0; 4], &mut q), 0.0);
        assert_eq!(q, [0; 4]);

        let mut q = [0_i8; 2];
        quantize_row(&[-5.0, 5.0], &mut q);
        assert_eq!(q, [-127, 127]);
    }

    #[test]
    fn quantize_activation_rotates_per_group_scales_per_row() {
        // All-ones rotates to all-ones (each stage doubles: 16/16 = 1).
        let (q, scales) = quantize_activation(&[1.0; 256], 1, 256);
        assert_eq!(scales, [1.0 / 127.0]);
        assert!(q.iter().all(|&b| b == 127));

        // Two groups in one token: the zero group stays zero but the row
        // scale spans both groups.
        let mut x = [0.0_f32; 512];
        x[..256].fill(1.0);
        let (q, scales) = quantize_activation(&x, 1, 512);
        assert_eq!(scales, [1.0 / 127.0]);
        assert!(q[..256].iter().all(|&b| b == 127));
        assert!(q[256..].iter().all(|&b| b == 0));
    }

    #[test]
    fn quantize_weight_rows_has_one_scale_per_row() {
        let w = [1.0, -1.0, 1.0, -1.0, 2.0, 0.0, 0.0, 0.0];
        let (q, scales) = quantize_weight_rows(&w, 2, 4);
        assert_eq!(scales, [1.0 / 127.0, 2.0 / 127.0]);
        assert_eq!(q, [127, -127, 127, -127, 127, 0, 0, 0]);
    }

    #[test]
    fn gemm_i32_matches_widened_reference() {
        let (rows, tokens, k) = (5, 3, 256);
        let w: Vec<i8> = (0..rows * k)
            .map(|i| (((i * 37) % 255) as i32 - 127) as i8)
            .collect();
        let x: Vec<i8> = (0..tokens * k)
            .map(|i| (((i * 53) % 255) as i32 - 127) as i8)
            .collect();
        let got = gemm_i8_i32(&w, &x, rows, tokens, k);
        for token in 0..tokens {
            for row in 0..rows {
                let wide: i64 = (0..k)
                    .map(|j| i64::from(w[row * k + j]) * i64::from(x[token * k + j]))
                    .sum();
                assert!(
                    wide.abs() <= i64::from(i32::MAX),
                    "fixture must fit i32 so the comparison is exact"
                );
                assert_eq!(i64::from(got[token * rows + row]), wide);
            }
        }
    }

    #[test]
    fn dequantize_matches_hand_computed_formula() {
        // acc is token-major: [token][row].
        let acc = [3, -2, 7, 0];
        let weight_scale = [0.5, 2.0];
        let x_scale = [0.25, 0.125];
        let bias = [1.0, -1.0];
        let got = dequantize_i32(&acc, &weight_scale, &x_scale, Some(&bias), 2, 2);
        // 3*0.5*0.25+1 = 1.375, -2*2*0.25-1 = -2, 7*0.5*0.125+1 = 1.4375,
        // 0*2*0.125-1 = -1.
        assert_eq!(got, [1.375, -2.0, 1.4375, -1.0]);
        let no_bias = dequantize_i32(&acc, &weight_scale, &x_scale, None, 2, 2);
        assert_eq!(no_bias, [0.375, -1.0, 0.4375, 0.0]);
    }
}
