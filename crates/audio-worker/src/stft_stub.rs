//! CPU-only STFT feature front-end for mono `f32` PCM (normalized `i16 / 32768`).
//!
//! [`analyze`] turns samples into magnitude/phase [`StftFrame`]s using an
//! explicit [`StftConfig`]; [`synthesize`] inverts them with window-power
//! overlap-add and [`causal_conv1d`] applies a causal stride kernel. Every
//! failure is a named [`StftError`]; the API is public and re-exported from
//! the crate root. No model, GPU, network, or new dependency is involved —
//! this is a feature front-end, not served STT.

// Integer geometry and bin indices intentionally widen to f64 in this front-end.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::fmt;

/// Failure from STFT analysis, synthesis, or causal convolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StftError {
    /// Empty signal or empty frame set.
    Empty,
    /// Malformed window/hop/kernel/step/sample count.
    Format(String),
    /// Frame shape or kernel/signal length mismatch.
    Length(String),
}

impl fmt::Display for StftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "empty input"),
            Self::Format(e) => write!(f, "format error: {e}"),
            Self::Length(e) => write!(f, "length error: {e}"),
        }
    }
}

impl std::error::Error for StftError {}

/// Synthesis normalization: overlap-add, then divide each sample by the sum
/// of squared window weights that covered it (`window-power`). Exact for a
/// shifted Hann window with `hop == window / 4` (constant overlap-add).
pub const SYNTHESIS_NORMALIZATION: &str = "window-power";

/// Explicit frame geometry; `window` is the FFT size and `hop` the advance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StftConfig {
    /// Power-of-two FFT size / frame length, at least 2.
    pub window: usize,
    /// Positive advance between frame starts (typically `window / 4`).
    pub hop: usize,
}

impl StftConfig {
    fn validate(self) -> Result<(), StftError> {
        if self.window < 2 || !self.window.is_power_of_two() {
            return Err(StftError::Format(
                "window must be a power of two and at least 2".into(),
            ));
        }
        if self.hop == 0 {
            return Err(StftError::Format("hop must be non-zero".into()));
        }
        Ok(())
    }
}

/// One analysis frame: `window / 2 + 1` non-negative-frequency bins.
#[derive(Debug, Clone, PartialEq)]
pub struct StftFrame {
    /// Magnitude per bin, non-negative.
    pub magnitude: Vec<f32>,
    /// Principal phase per bin in radians (`atan2(im, re)`; 0 at DC).
    pub phase: Vec<f32>,
}

/// Half-sample-shifted Hann: `0.5 - 0.5*cos(2*pi*(n+0.5)/window)`.
fn hann_window(window: usize) -> Vec<f64> {
    (0..window)
        .map(|n| {
            let phase = std::f64::consts::PI * (2.0 * n as f64 + 1.0) / window as f64;
            0.5 - 0.5 * phase.cos()
        })
        .collect()
}

/// In-place radix-2 Cooley–Tukey. `inverse` flips the twiddle sign and
/// scales by `1/n`; analysis and synthesis share one implementation.
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = if inverse { 2.0 } else { -2.0 } * std::f64::consts::PI / len as f64;
        let (wr, wi) = (angle.cos(), angle.sin());
        for base in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (base + k, base + k + len / 2);
                let (ur, ui) = (re[a], im[a]);
                let (vr, vi) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[a] = ur + vr;
                im[a] = ui + vi;
                re[b] = ur - vr;
                im[b] = ui - vi;
                (cr, ci) = (cr * wr - ci * wi, cr * wi + ci * wr);
            }
        }
        len *= 2;
    }
    if inverse {
        let scale = 1.0 / n as f64;
        for value in re.iter_mut().chain(im.iter_mut()) {
            *value *= scale;
        }
    }
}

/// Analyze mono f32 samples into `ceil(len / hop)` windowed magnitude/phase
/// frames. The tail is zero-padded; no lookahead past each frame's window.
pub fn analyze(signal: &[f32], config: StftConfig) -> Result<Vec<StftFrame>, StftError> {
    config.validate()?;
    if signal.is_empty() {
        return Err(StftError::Empty);
    }
    let n = config.window;
    let bins = n / 2 + 1;
    let window = hann_window(n);
    let frame_count = (signal.len() - 1) / config.hop + 1;
    let mut frames = Vec::with_capacity(frame_count);
    for frame in 0..frame_count {
        let start = frame * config.hop;
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for (i, re_sample) in re.iter_mut().enumerate() {
            let sample = signal.get(start + i).copied().unwrap_or(0.0);
            *re_sample = f64::from(sample) * window[i];
        }
        fft(&mut re, &mut im, false);
        let mut magnitude = Vec::with_capacity(bins);
        let mut phase = Vec::with_capacity(bins);
        for k in 0..bins {
            magnitude.push(re[k].hypot(im[k]) as f32);
            phase.push(if re[k] == 0.0 && im[k] == 0.0 {
                0.0
            } else {
                im[k].atan2(re[k]) as f32
            });
        }
        frames.push(StftFrame { magnitude, phase });
    }
    Ok(frames)
}

/// Reconstruct `sample_count` mono samples with windowed overlap-add and
/// [`SYNTHESIS_NORMALIZATION`]. Samples outside the covered range are zero.
pub fn synthesize(
    frames: &[StftFrame],
    config: StftConfig,
    sample_count: usize,
) -> Result<Vec<f32>, StftError> {
    config.validate()?;
    if frames.is_empty() {
        return Err(StftError::Empty);
    }
    if sample_count == 0 {
        return Err(StftError::Format("sample count must be non-zero".into()));
    }
    let n = config.window;
    let bins = n / 2 + 1;
    for (index, frame) in frames.iter().enumerate() {
        if frame.magnitude.len() != bins || frame.phase.len() != bins {
            return Err(StftError::Length(format!(
                "frame {index}: expected {bins} bins, got {}/{}",
                frame.magnitude.len(),
                frame.phase.len()
            )));
        }
    }
    let window = hann_window(n);
    let mut acc = vec![0.0f64; sample_count];
    let mut norm = vec![0.0f64; sample_count];
    for (frame_index, frame) in frames.iter().enumerate() {
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for k in 0..bins {
            let mag = f64::from(frame.magnitude[k]);
            let phase = f64::from(frame.phase[k]);
            re[k] = mag * phase.cos();
            im[k] = mag * phase.sin();
            if k != 0 && k != n / 2 {
                re[n - k] = re[k];
                im[n - k] = -im[k];
            }
        }
        fft(&mut re, &mut im, true);
        let start = frame_index * config.hop;
        for i in 0..n {
            let index = start + i;
            if index < sample_count {
                acc[index] += window[i] * re[i];
                norm[index] += window[i] * window[i];
            }
        }
    }
    Ok(acc
        .iter()
        .zip(norm)
        .map(|(&sample, weight)| {
            if weight > 0.0 {
                (sample / weight) as f32
            } else {
                0.0
            }
        })
        .collect())
}

/// Causal stride-`step` conv1d: output `o` samples input `o * step`;
/// `kernel[0]` weights that current sample and `kernel[k]` the sample `k`
/// steps earlier. Left padding is zero; length is `ceil(signal.len() / step)`.
pub fn causal_conv1d(signal: &[f32], kernel: &[f32], step: usize) -> Result<Vec<f32>, StftError> {
    if signal.is_empty() {
        return Err(StftError::Empty);
    }
    if kernel.is_empty() {
        return Err(StftError::Format("kernel must be non-empty".into()));
    }
    if step == 0 {
        return Err(StftError::Format("step must be non-zero".into()));
    }
    if kernel.len() > signal.len() {
        return Err(StftError::Length("kernel longer than signal".into()));
    }
    let out_len = (signal.len() - 1) / step + 1;
    let mut out = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let current = o * step;
        let mut acc = 0.0f64;
        for (k, &weight) in kernel.iter().enumerate() {
            let lag = k;
            if lag <= current {
                acc += f64::from(weight) * f64::from(signal[current - lag]);
            }
        }
        out.push(acc as f32);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "stft_stub/tests.rs"]
mod tests;
