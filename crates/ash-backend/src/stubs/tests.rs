use crate::VkError;
use crate::device::VulkanDevice;
use std::sync::Arc;

/// One shared device: `None` on loader-less machines (tests skip), a
/// panic on real API failures (those are bugs in this crate).
fn test_device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(dev) => Some(Arc::new(dev)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            None
        }
        Err(e) => panic!("device creation failed: {e}"),
    }
}

#[cfg(feature = "ash-stt")]
mod stt {
    use super::test_device;
    use crate::stubs::AshSttPipeline;
    use honkbox_audio_worker::{SttError, SttPipeline, TranscribeRequest};

    #[test]
    fn backend_id_is_ash_stt() {
        let Some(device) = test_device() else {
            return;
        };
        let pipeline = AshSttPipeline::new(device);
        assert_eq!(SttPipeline::backend_id(&pipeline), "ash-stt");
    }

    #[test]
    fn transcribe_returns_named_unimplemented_error() {
        let Some(device) = test_device() else {
            return;
        };
        let pipeline = AshSttPipeline::new(device);
        let err = pipeline
            .transcribe(
                &[0, 1, 2, 3],
                16_000,
                &TranscribeRequest {
                    model: "test".to_string(),
                    language: None,
                    translate: false,
                },
            )
            .expect_err("placeholder must not serve");
        assert!(matches!(err, SttError::Model(_)));
        let message = err.to_string();
        assert!(message.contains("not implemented"));
        assert!(message.contains("no output is faked"));
    }
}

#[cfg(feature = "ash-tts")]
mod tts {
    use super::test_device;
    use crate::stubs::AshTtsPipeline;
    use honkbox_audio_worker::{SynthesizeRequest, TtsError, TtsPipeline};

    #[test]
    fn backend_id_is_ash_tts() {
        let Some(device) = test_device() else {
            return;
        };
        let pipeline = AshTtsPipeline::new(device);
        assert_eq!(TtsPipeline::backend_id(&pipeline), "ash-tts");
    }

    #[test]
    fn synthesize_returns_named_unimplemented_error() {
        let Some(device) = test_device() else {
            return;
        };
        let pipeline = AshTtsPipeline::new(device);
        let err = pipeline
            .synthesize(&SynthesizeRequest {
                model: "test".to_string(),
                text: "hi".to_string(),
                voice: None,
                sample_rate: None,
            })
            .expect_err("placeholder must not serve");
        assert!(matches!(err, TtsError::Model(_)));
        let message = err.to_string();
        assert!(message.contains("not implemented"));
        assert!(message.contains("no output is faked"));
    }
}
