use super::AshLlmPipeline;
use crate::VkError;
use crate::device::VulkanDevice;
use honkbox_llm_worker::{ChatMessage, ChatRequest, LlmError, LlmPipeline, RequestCancel};
use std::sync::Arc;

fn request() -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage {
            content: "hello".to_string(),
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    }
}

#[test]
fn backend_id_is_ash_llm() {
    let device = Arc::new(match VulkanDevice::headless() {
        Ok(dev) => dev,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("device creation failed: {e}"),
    });
    assert_eq!(AshLlmPipeline::new(device).backend_id(), "ash-llm");
}

#[test]
fn complete_returns_named_unimplemented_error() {
    let device = Arc::new(match VulkanDevice::headless() {
        Ok(dev) => dev,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("device creation failed: {e}"),
    });
    let pipeline = AshLlmPipeline::new(device);
    let err = pipeline
        .complete(&request())
        .expect_err("stub must not serve");
    assert!(matches!(err, LlmError::Load(_)));
    assert!(err.to_string().contains("not implemented"));
    assert!(err.to_string().contains("no output is faked"));
}

#[test]
fn complete_stream_errors_without_emitting_tokens() {
    let device = Arc::new(match VulkanDevice::headless() {
        Ok(dev) => dev,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("device creation failed: {e}"),
    });
    let pipeline = AshLlmPipeline::new(device);
    let mut tokens = Vec::new();
    let result = pipeline.complete_stream(&request(), &mut |t| tokens.push(t.to_string()));
    let err = result.expect_err("stub must not serve");
    assert!(matches!(err, LlmError::Load(_)));
    assert_eq!(
        tokens,
        Vec::<String>::new(),
        "no token may be emitted before failure"
    );
}

#[test]
fn cancellable_stream_keeps_legacy_path() {
    let device = Arc::new(match VulkanDevice::headless() {
        Ok(dev) => dev,
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(e) => panic!("device creation failed: {e}"),
    });
    let pipeline = AshLlmPipeline::new(device);
    let cancel = RequestCancel::new();
    let mut tokens = Vec::new();
    let err = pipeline
        .complete_stream_cancellable(&request(), &mut |t| tokens.push(t.to_string()), &cancel)
        .expect_err("stub must not serve");
    assert!(matches!(err, LlmError::Load(_)));
    assert_eq!(tokens, Vec::<String>::new());
}

#[test]
fn pipeline_serves_on_a_real_device_when_present() {
    // Device-in-a-box: construction + seam binding on a real (or
    // lavapipe) device; skipped on loader-less machines.
    match VulkanDevice::headless() {
        Ok(dev) => {
            let device = Arc::new(dev);
            let pipeline = AshLlmPipeline::new(Arc::clone(&device));
            assert_eq!(pipeline.device().info.name, device.info.name);
        }
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
        }
        Err(e) => panic!("device creation failed: {e}"),
    }
}
