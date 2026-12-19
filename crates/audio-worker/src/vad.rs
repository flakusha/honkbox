//! Silero VAD behind the non-default `vad` feature (ort, CPU).
//! Expects a Silero v5 ONNX model (`input`/`state`/`sr` in, `output`/`stateN` out).

use super::VadError;
use ort::value::Tensor;
use std::path::Path;
use std::sync::Mutex;

/// 16 kHz mono, 512-sample (32 ms) Silero window.
const SAMPLE_RATE: u32 = 16_000;
const WINDOW: usize = 512;
/// Speech probability threshold.
const THRESHOLD: f32 = 0.5;

/// Speech span in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VadSpan {
    /// Speech start in milliseconds.
    pub start_ms: u32,
    /// Speech end in milliseconds.
    pub end_ms: u32,
}

/// Silero VAD session. `Send + Sync` via an internal mutex (ort `run` takes
/// `&mut self`).
#[derive(Debug)]
pub struct SileroVad {
    session: Mutex<ort::session::Session>,
}

impl SileroVad {
    /// Load a Silero ONNX model from `model_path`.
    pub fn load(model_path: &Path) -> Result<Self, VadError> {
        if !model_path.is_file() {
            return Err(VadError::Io(format!(
                "vad model not found: {}",
                model_path.display()
            )));
        }
        let env = ort::init()
            .with_name("honkbox-silero-vad")
            .build()
            .map_err(|e| VadError::Model(e.to_string()))?;
        let mut builder =
            ort::session::Session::builder(&env).map_err(|e| VadError::Model(e.to_string()))?;
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| VadError::Model(e.to_string()))?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }

    /// Speech spans over mono PCM16 at `sample_rate` Hz (resampled to 16 kHz).
    /// Timestamps are frame-start times, so a span that closes on frame `idx`
    /// reports `end_ms` at the END of the last voiced frame (one 32 ms
    /// window past its start, clamped to the buffer duration); spans whose
    /// timestamps degenerate to `end_ms == start_ms` (speech first seen
    /// only in the zero-padded tail) are never pushed.
    pub fn spans(&self, pcm16: &[i16], sample_rate: u32) -> Result<Vec<VadSpan>, VadError> {
        if pcm16.is_empty() {
            return Err(VadError::Empty);
        }
        if sample_rate == 0 {
            return Err(VadError::Format("sample rate must be non-zero".into()));
        }
        let mono: Vec<f32> = pcm16.iter().map(|s| f32::from(*s) / 32768.0).collect();
        let audio = super::resample_f32(&mono, sample_rate, SAMPLE_RATE);
        let mut session = self
            .session
            .lock()
            .map_err(|e| VadError::Inference(format!("session poisoned: {e}")))?;
        let mut state = vec![0.0f32; 2 * 128];
        let mut spans = Vec::new();
        let mut open: Option<u32> = None;
        let total_ms = total_duration_ms(audio.len());
        let mut chunks = audio.chunks(WINDOW).enumerate();
        while let Some((idx, chunk)) = chunks.next() {
            let mut window = vec![0.0f32; WINDOW];
            window[..chunk.len()].copy_from_slice(chunk); // zero-padded tail
            let input = Tensor::from_array(([1usize, WINDOW], window.into_boxed_slice()))
                .map_err(|e| VadError::Inference(e.to_string()))?
                .into_dyn();
            let state_in = Tensor::from_array(([2usize, 1, 128], state.clone().into_boxed_slice()))
                .map_err(|e| VadError::Inference(e.to_string()))?
                .into_dyn();
            let sr =
                Tensor::from_array(([1usize], vec![i64::from(SAMPLE_RATE)].into_boxed_slice()))
                    .map_err(|e| VadError::Inference(e.to_string()))?
                    .into_dyn();
            let outputs = session
                .run(ort::inputs!["input" => input, "state" => state_in, "sr" => sr])
                .map_err(|e| VadError::Inference(e.to_string()))?;
            let prob = outputs
                .get("output")
                .and_then(|v| v.try_extract_tensor::<f32>().ok())
                .and_then(|(_, d)| d.first().copied())
                .ok_or_else(|| VadError::Inference("vad model missing `output`".into()))?;
            let next: Vec<f32> = outputs
                .get("stateN")
                .and_then(|v| v.try_extract_tensor::<f32>().ok())
                .map(|(_, d)| d.to_vec())
                .ok_or_else(|| VadError::Inference("vad model missing `stateN`".into()))?;
            if next.len() != state.len() {
                return Err(VadError::Format("unexpected vad state shape".into()));
            }
            state = next;
            let t = frame_start_ms(idx, audio.len());
            if prob >= THRESHOLD {
                if open.is_none() {
                    open = Some(t);
                }
            } else if let Some(start) = open.take() {
                // Close at the END of the last voiced frame: the first
                // silent frame's START would clip up to 32 ms of speech.
                push_span(&mut spans, start, frame_end_ms(idx, audio.len()));
            }
        }
        if let Some(start) = open.take() {
            push_span(&mut spans, start, total_ms);
        }
        Ok(spans)
    }
}

impl SileroVad {
    /// Speech spans cut into windows of at most `max_ms` — the bounded view
    /// the streaming STT chunker consumes. Long VAD spans are split on
    /// `max_ms` boundaries; empty/inverted spans are dropped. Window count
    /// is bounded by total speech length, so no input produces unbounded
    /// buffering.
    pub fn bounded_spans(
        &self,
        pcm16: &[i16],
        sample_rate: u32,
        max_ms: u32,
    ) -> Result<Vec<VadSpan>, VadError> {
        if max_ms == 0 {
            return Err(VadError::Format("max window must be non-zero".into()));
        }
        Ok(split_bounded(&self.spans(pcm16, sample_rate)?, max_ms))
    }
}

/// Exact duration of a 16 kHz resampled buffer in milliseconds. The last
/// chunk is zero-padded, so a frame timestamp never exceeds it.
fn total_duration_ms(resampled_len: usize) -> u32 {
    (resampled_len as u64 * 1000 / u64::from(SAMPLE_RATE)) as u32
}

/// Start timestamp of frame `idx` in milliseconds: one 512-sample Silero
/// window is 32 ms at 16 kHz. Clamped to the resampled duration because the
/// zero-padded tail cannot push a frame past it.
fn frame_start_ms(idx: usize, resampled_len: usize) -> u32 {
    (idx as u64 * 32).min(u64::from(total_duration_ms(resampled_len))) as u32
}

/// End timestamp of frame `idx` in milliseconds: one full 32 ms window after
/// its start, clamped to the resampled duration. Closing a span at the END
/// of the last voiced frame keeps chunkers from clipping word endings.
fn frame_end_ms(idx: usize, resampled_len: usize) -> u32 {
    ((idx as u64 + 1) * 32).min(u64::from(total_duration_ms(resampled_len))) as u32
}

/// Push one speech span unless the clamped frame timestamps degenerate.
/// Speech first seen only in the zero-padded tail window clamps both
/// timestamps to `total_duration_ms`, so `end_ms == start_ms`; such
/// degenerate spans are never surfaced (`bounded_spans` already dropped
/// them via its `start < end` loop).
fn push_span(spans: &mut Vec<VadSpan>, start_ms: u32, end_ms: u32) {
    if end_ms > start_ms {
        spans.push(VadSpan { start_ms, end_ms });
    }
}

/// Split VAD speech spans into bounded windows. Pure and model-free so the
/// ceiling is unit-testable without an ort session.
fn split_bounded(spans: &[VadSpan], max_ms: u32) -> Vec<VadSpan> {
    let mut windows = Vec::new();
    for span in spans {
        let mut start = span.start_ms;
        while start < span.end_ms {
            let end = span.end_ms.min(start.saturating_add(max_ms));
            windows.push(VadSpan {
                start_ms: start,
                end_ms: end,
            });
            start = end;
        }
    }
    windows
}

#[cfg(test)]
#[path = "vad/tests.rs"]
mod tests;
