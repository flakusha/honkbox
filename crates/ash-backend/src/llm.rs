//! Placeholder direct-Vulkan LLM seam: real `LlmPipeline`, no inference yet.
//!
//! Unlike the deterministic `StubLlm` (which fakes replies for tests), this
//! backend NEVER produces output: every verb returns a named
//! [`honkbox_llm_worker::LlmError`] naming the missing capability. It exists
//! so the server can construct and route the direct-Vulkan chat path end to
//! end (device selection, residency, accounting) while the transformer
//! kernels (embedding, attention over KV cache, sampler) land slice by slice.

use crate::device::VulkanDevice;
use honkbox_llm_worker::{ChatRequest, ChatResponse, LlmError, LlmPipeline, RequestCancel};
use std::sync::Arc;

pub mod qwen35;
pub mod sampling;
pub mod state;

/// Why the direct-Vulkan chat path cannot serve a request yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotYet;

impl std::fmt::Display for NotYet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "direct-Vulkan chat is not implemented yet: transformer decode \
             kernels land in later slices; no output is faked",
        )
    }
}

impl std::error::Error for NotYet {}

/// Placeholder direct-Vulkan chat pipeline (backend id `ash-llm`).
///
/// Holds the selected execution device so later slices build kernels on it
/// without re-plumbing the server seam. Every [`LlmPipeline`] verb fails
/// with [`LlmError::Load`] wrapping [`NotYet`] — the pipeline has no model,
/// so load-time failure is the honest classification, and it surfaces
/// before any decode could run.
///
/// Cancellation: no generation ever starts. Request validation still runs at
/// this boundary, and a pre-cancelled stream returns [`LlmError::Cancelled`]
/// without invoking its sink. [`LlmPipeline::abort`] remains a no-op until a
/// real generation loop exists.
#[derive(Debug)]
pub struct AshLlmPipeline {
    device: Arc<VulkanDevice>,
}

impl AshLlmPipeline {
    /// Bind the execution device.
    pub fn new(device: Arc<VulkanDevice>) -> Self {
        Self { device }
    }

    /// The device this seam will execute on.
    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }
}

fn unimplemented() -> LlmError {
    LlmError::Load(NotYet.to_string())
}

impl LlmPipeline for AshLlmPipeline {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        sampling::validate_request(req)?;
        Err(unimplemented())
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        _sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        sampling::validate_request(req)?;
        // The sink is never invoked: failing before any token exists is the
        // same honest posture as `complete`.
        Err(unimplemented())
    }

    fn complete_stream_cancellable(
        &self,
        req: &ChatRequest,
        _sink: &mut dyn FnMut(&str),
        cancel: &RequestCancel,
    ) -> Result<ChatResponse, LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        sampling::validate_request(req)?;
        Err(unimplemented())
    }

    fn backend_id(&self) -> &'static str {
        "ash-llm"
    }
}

// Pin the worker-seam thread-safety contract on the stub so it cannot
// regress as fields grow (same posture as the STT/TTS seams in `stubs.rs`).
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AshLlmPipeline>();
};

#[cfg(test)]
#[path = "llm/tests.rs"]
mod tests;
