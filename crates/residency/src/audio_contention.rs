//! Audio/LLM residency slot-contention policy (`TASK-audio-residency-contention-policy`).
//!
//! # Policy
//! - STT, TTS, and LLM workloads share the [`ResourceKind::Llm`] admission bucket
//!   under strict FIFO queue ordering.
//! - An active LLM lease queues incoming STT/TTS requests, and an active STT/TTS
//!   lease queues incoming LLM requests.
//! - No weights, contexts, or caches are shared between LLM and audio backends.
//! - Queue depth and wait counts/microseconds are recorded in bounded per-workload
//!   metrics (`llm`, `stt`, `tts`) so contention is always observable rather than
//!   silent latency.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::{EnqueueError, Lease, Ledger, PollOutcome, ResourceKind, Ticket};

/// Closed 3-element workload vocabulary for bounded contention metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioWorkload {
    /// Shared LLM slot.
    Llm,
    /// Speech-to-text worker.
    Stt,
    /// Text-to-speech worker.
    Tts,
}

impl AudioWorkload {
    /// All workload variants in fixed exposition order.
    pub const ALL: [Self; 3] = [Self::Llm, Self::Stt, Self::Tts];

    /// Stable lowercase Prometheus label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Stt => "stt",
            Self::Tts => "tts",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Llm => 0,
            Self::Stt => 1,
            Self::Tts => 2,
        }
    }
}

/// Snapshot of one workload's contention counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkloadContentionStats {
    /// Turns admitted without queueing.
    pub admitted_immediate: u64,
    /// Turns that entered the bounded queue.
    pub queued_total: u64,
    /// Queued turns eventually admitted.
    pub admitted_after_wait: u64,
    /// Bounded sum of queue wait in microseconds.
    pub wait_micros_total: u64,
}

/// Result of requesting an audio/LLM residency slot under the contention policy.
#[derive(Debug)]
pub enum ContentionOutcome<'a> {
    /// Acquired immediately with zero queue wait.
    Acquired(Lease<'a>),
    /// Enqueued behind an active lease; caller must poll until admitted.
    Queued(ContentionWaiter<'a>),
}

/// Queued waiter carrying its [`Ticket`], workload label, and enqueue timestamp.
#[derive(Debug)]
pub struct ContentionWaiter<'a> {
    /// Queued ledger ticket, cancelled on drop.
    pub ticket: Ticket<'a>,
    /// Workload whose metric bucket the wait belongs to.
    pub workload: AudioWorkload,
    enqueued_at: Instant,
}

/// Bounded per-workload contention metrics tracker over a [`Ledger`].
#[derive(Debug, Default)]
pub struct AudioContentionPolicy {
    admitted_immediate: [AtomicU64; 3],
    queued_total: [AtomicU64; 3],
    admitted_after_wait: [AtomicU64; 3],
    wait_micros_total: [AtomicU64; 3],
}

impl AudioContentionPolicy {
    /// Create a fresh policy tracker (per-test or per-process).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            admitted_immediate: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            queued_total: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            admitted_after_wait: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            wait_micros_total: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    /// Attempt immediate acquisition on [`ResourceKind::Llm`]; if contended,
    /// enqueue in FIFO order and record the queued transition.
    ///
    /// # Errors
    /// Returns [`EnqueueError`] if the bounded queue is full or the demand is oversized.
    pub fn acquire_or_enqueue<'a>(
        &self,
        ledger: &'a Ledger,
        workload: AudioWorkload,
    ) -> Result<ContentionOutcome<'a>, EnqueueError> {
        if let Ok(lease) = ledger.try_acquire(ResourceKind::Llm) {
            self.admitted_immediate[workload.index()].fetch_add(1, Ordering::Relaxed);
            return Ok(ContentionOutcome::Acquired(lease));
        }
        let ticket = ledger.enqueue(ResourceKind::Llm)?;
        self.queued_total[workload.index()].fetch_add(1, Ordering::Relaxed);
        Ok(ContentionOutcome::Queued(ContentionWaiter {
            ticket,
            workload,
            enqueued_at: Instant::now(),
        }))
    }

    /// Poll a queued waiter. When admitted, records wait duration in microseconds.
    #[must_use]
    pub fn poll<'a>(&self, waiter: &ContentionWaiter<'a>) -> PollOutcome<'a> {
        let outcome = waiter.ticket.poll();
        if matches!(outcome, PollOutcome::Granted(_)) {
            let idx = waiter.workload.index();
            let micros =
                u64::try_from(waiter.enqueued_at.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.admitted_after_wait[idx].fetch_add(1, Ordering::Relaxed);
            self.wait_micros_total[idx].fetch_add(micros, Ordering::Relaxed);
        }
        outcome
    }

    /// Current FIFO queue depth on the shared LLM/audio residency bucket.
    #[must_use]
    pub fn queue_depth(ledger: &Ledger) -> u64 {
        ledger.stats(ResourceKind::Llm).queue_depth
    }

    /// Snapshot bounded counters for one workload.
    #[must_use]
    pub fn stats(&self, workload: AudioWorkload) -> WorkloadContentionStats {
        let idx = workload.index();
        WorkloadContentionStats {
            admitted_immediate: self.admitted_immediate[idx].load(Ordering::Relaxed),
            queued_total: self.queued_total[idx].load(Ordering::Relaxed),
            admitted_after_wait: self.admitted_after_wait[idx].load(Ordering::Relaxed),
            wait_micros_total: self.wait_micros_total[idx].load(Ordering::Relaxed),
        }
    }

    /// Render bounded Prometheus text metrics (fixed 3-label set: `llm`, `stt`, `tts`).
    #[must_use]
    pub fn exposition(&self, ledger: &Ledger) -> String {
        let mut out = String::new();
        let _ = writeln!(
            &mut out,
            "# HELP honkbox_audio_llm_queue_depth Current queued waiters on the shared LLM/audio slot."
        );
        let _ = writeln!(&mut out, "# TYPE honkbox_audio_llm_queue_depth gauge");
        let _ = writeln!(
            &mut out,
            "honkbox_audio_llm_queue_depth {}",
            Self::queue_depth(ledger)
        );
        let _ = writeln!(
            &mut out,
            "# HELP honkbox_audio_llm_queued_total Total contended requests queued by workload."
        );
        let _ = writeln!(&mut out, "# TYPE honkbox_audio_llm_queued_total counter");
        for workload in AudioWorkload::ALL {
            let s = self.stats(workload);
            let _ = writeln!(
                &mut out,
                "honkbox_audio_llm_queued_total{{workload=\"{}\"}} {}",
                workload.label(),
                s.queued_total
            );
        }
        let _ = writeln!(
            &mut out,
            "# HELP honkbox_audio_llm_wait_micros_total Cumulative queue wait in microseconds."
        );
        let _ = writeln!(
            &mut out,
            "# TYPE honkbox_audio_llm_wait_micros_total counter"
        );
        for workload in AudioWorkload::ALL {
            let s = self.stats(workload);
            let _ = writeln!(
                &mut out,
                "honkbox_audio_llm_wait_micros_total{{workload=\"{}\"}} {}",
                workload.label(),
                s.wait_micros_total
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stt_and_tts_queue_behind_active_llm_lease_in_fifo_order() {
        let mut cfg = crate::LedgerConfig::new();
        cfg.kind_mut(ResourceKind::Llm).queue_cap = 2;
        let ledger = Ledger::with_config(cfg);
        let policy = AudioContentionPolicy::new();

        let llm_lease = match policy.acquire_or_enqueue(&ledger, AudioWorkload::Llm) {
            Ok(ContentionOutcome::Acquired(lease)) => lease,
            other => panic!("expected immediate LLM lease, got {other:?}"),
        };
        assert_eq!(AudioContentionPolicy::queue_depth(&ledger), 0);

        let stt_waiter = match policy.acquire_or_enqueue(&ledger, AudioWorkload::Stt) {
            Ok(ContentionOutcome::Queued(waiter)) => waiter,
            other => panic!("expected queued STT waiter, got {other:?}"),
        };
        assert_eq!(AudioContentionPolicy::queue_depth(&ledger), 1);

        let tts_waiter = match policy.acquire_or_enqueue(&ledger, AudioWorkload::Tts) {
            Ok(ContentionOutcome::Queued(waiter)) => waiter,
            other => panic!("expected queued TTS waiter, got {other:?}"),
        };
        assert_eq!(AudioContentionPolicy::queue_depth(&ledger), 2);

        // While LLM holds the slot, neither waiter is admitted.
        assert!(matches!(policy.poll(&stt_waiter), PollOutcome::Waiting));
        assert!(matches!(policy.poll(&tts_waiter), PollOutcome::Waiting));

        // Release LLM -> FIFO head (STT) acquires, TTS still waits.
        drop(llm_lease);
        assert!(matches!(policy.poll(&tts_waiter), PollOutcome::Waiting));
        let stt_lease = match policy.poll(&stt_waiter) {
            PollOutcome::Granted(lease) => lease,
            other => panic!("expected STT acquisition, got {other:?}"),
        };
        assert_eq!(AudioContentionPolicy::queue_depth(&ledger), 1);

        // Release STT -> TTS acquires.
        drop(stt_lease);
        let tts_lease = match policy.poll(&tts_waiter) {
            PollOutcome::Granted(lease) => lease,
            other => panic!("expected TTS acquisition, got {other:?}"),
        };
        assert_eq!(AudioContentionPolicy::queue_depth(&ledger), 0);
        drop(tts_lease);

        assert_eq!(policy.stats(AudioWorkload::Llm).admitted_immediate, 1);
        assert_eq!(policy.stats(AudioWorkload::Stt).queued_total, 1);
        assert_eq!(policy.stats(AudioWorkload::Stt).admitted_after_wait, 1);
        assert_eq!(policy.stats(AudioWorkload::Tts).queued_total, 1);
        assert_eq!(policy.stats(AudioWorkload::Tts).admitted_after_wait, 1);
    }

    #[test]
    fn llm_queues_behind_active_audio_lease_and_exposes_metrics() {
        let ledger = Ledger::new();
        let policy = AudioContentionPolicy::new();

        let stt_lease = match policy.acquire_or_enqueue(&ledger, AudioWorkload::Stt) {
            Ok(ContentionOutcome::Acquired(lease)) => lease,
            other => panic!("expected immediate STT lease, got {other:?}"),
        };
        let llm_waiter = match policy.acquire_or_enqueue(&ledger, AudioWorkload::Llm) {
            Ok(ContentionOutcome::Queued(waiter)) => waiter,
            other => panic!("expected queued LLM waiter, got {other:?}"),
        };
        let text_while_contended = policy.exposition(&ledger);
        assert!(text_while_contended.contains("honkbox_audio_llm_queue_depth 1"));
        assert!(
            text_while_contended.contains("honkbox_audio_llm_queued_total{workload=\"llm\"} 1")
        );

        drop(stt_lease);
        let llm_lease = match policy.poll(&llm_waiter) {
            PollOutcome::Granted(lease) => lease,
            other => panic!("expected LLM acquisition, got {other:?}"),
        };
        drop(llm_lease);

        let text_after_drain = policy.exposition(&ledger);
        assert!(text_after_drain.contains("honkbox_audio_llm_queue_depth 0"));
    }
}
