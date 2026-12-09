//! Operator timing for the SD pipeline: wall-clock spans of the three
//! `AshSdPipeline::generate` stages. The parity harnesses print them with
//! `eprintln!`; nothing asserts them and no gate or record field reads them.

use std::time::{Duration, Instant};

/// Wall-clock spans of one `AshSdPipeline` generation. Diagnostics only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimings {
    /// Tokenizer load, prompt encoding, CLIP weight load and conditioning.
    pub text_encoder: Duration,
    /// `UNet` and VAE weight loads, pipeline construction and every sampling
    /// step (both pipelines are built before sampling starts).
    pub unet: Duration,
    /// The latent decode through the VAE.
    pub vae_decode: Duration,
}

/// A running stage span. [`StageClock::stop`] hands the elapsed time to the
/// recorder only when a sink is attached; without one it is a no-op.
pub(super) struct StageClock<'a> {
    sink: Option<&'a mut StageTimings>,
    started: Instant,
}

impl<'a> StageClock<'a> {
    /// Start the span, recording into `sink` when given.
    pub(super) fn start(sink: Option<&'a mut StageTimings>) -> Self {
        Self {
            sink,
            started: Instant::now(),
        }
    }

    /// End the span; `record` receives the sink and the elapsed time.
    pub(super) fn stop(self, record: impl FnOnce(&mut StageTimings, Duration)) {
        if let Some(sink) = self.sink {
            record(sink, self.started.elapsed());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, StageClock, StageTimings};

    /// An attached sink receives exactly the recorder's write; the spans it
    /// does not touch stay at their default.
    #[test]
    fn clock_writes_only_through_an_attached_sink() {
        let mut spans = StageTimings::default();
        StageClock::start(Some(&mut spans)).stop(|sink, _| sink.unet = Duration::from_millis(7));
        assert_eq!(
            spans,
            StageTimings {
                text_encoder: Duration::ZERO,
                unet: Duration::from_millis(7),
                vae_decode: Duration::ZERO,
            }
        );
    }

    /// Without a sink the clock never records (the plain `generate` path).
    #[test]
    fn clock_without_sink_is_a_no_op() {
        StageClock::start(None).stop(|_, _| panic!("no sink must never record"));
    }
}
