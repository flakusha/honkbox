//! Joint voice pipeline admission (TASK-voice-pipeline-admission).
//!
//! One immutable profile resolves the STT + LLM + TTS demand; one decision
//! acquires the whole triple before the first audio frame, or refuses the
//! whole turn. A demand that can never fit is a named 503; transient
//! contention waits in the ledger's bounded per-kind queues for at most the
//! profile's `queue_wait` and then answers a bounded 429. Every terminal
//! path (cancel, disconnect, timeout, failure) releases exactly the demand
//! it acquired: queued tickets cancel on drop, granted leases join one
//! [`MultiLease`] that drops with the [`VoiceLease`].
//!
//! Idle hold: an admitted turn keeps its demand between utterances up to
//! `idle_hold` (the keepalive pattern extended to the audio workers). The
//! held kinds/bytes are published through `/v1/memory` ([`voice_holds`]).

use std::sync::LazyLock;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use honkbox_api_types::VoiceHold;
use honkbox_residency::{
    Demand, EnqueueError, JointError, Ledger, Member, MultiLease, PollOutcome, ResourceKind,
};

/// How long an admitted turn may stay idle before it releases its demand.
pub(crate) const DEFAULT_IDLE_HOLD: Duration = Duration::from_secs(60);
/// Longest wait in the bounded queues before the turn answers 429.
pub(crate) const DEFAULT_QUEUE_WAIT: Duration = Duration::from_secs(30);
/// Queue poll interval.
const POLL: Duration = Duration::from_millis(5);

/// The immutable voice demand profile. STT and TTS ride the same CPU-only
/// admission bucket as the audio routes (`rag`, no GPU slot); the LLM slot
/// is the triple's only GPU claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VoiceProfile {
    /// Demand of the STT worker.
    pub stt: Demand,
    /// Demand of the LLM.
    pub llm: Demand,
    /// Demand of the TTS worker.
    pub tts: Demand,
    /// Longest bounded-queue wait before a 429.
    pub queue_wait: Duration,
    /// Idle window an admitted turn is held between utterances.
    pub idle_hold: Duration,
}

impl VoiceProfile {
    /// The one profile every voice turn is admitted under.
    pub(crate) const DEFAULT: Self = Self {
        stt: Demand {
            gpu_slots: 0,
            vram_bytes: 0,
            ram_bytes: 0,
            cpu_threads: 0,
        },
        llm: Demand {
            gpu_slots: 1,
            vram_bytes: 0,
            ram_bytes: 0,
            cpu_threads: 0,
        },
        tts: Demand {
            gpu_slots: 0,
            vram_bytes: 0,
            ram_bytes: 0,
            cpu_threads: 0,
        },
        queue_wait: DEFAULT_QUEUE_WAIT,
        idle_hold: DEFAULT_IDLE_HOLD,
    };

    /// The triple in admission order (STT, LLM, TTS).
    pub(crate) const fn members(self) -> [Member; 3] {
        [
            Member {
                kind: ResourceKind::Rag,
                demand: self.stt,
            },
            Member {
                kind: ResourceKind::Llm,
                demand: self.llm,
            },
            Member {
                kind: ResourceKind::Rag,
                demand: self.tts,
            },
        ]
    }

    /// Bytes the whole profile holds (VRAM + RAM estimates).
    pub(crate) const fn held_bytes(self) -> u64 {
        self.stt
            .vram_bytes
            .saturating_add(self.stt.ram_bytes)
            .saturating_add(self.llm.vram_bytes)
            .saturating_add(self.llm.ram_bytes)
            .saturating_add(self.tts.vram_bytes)
            .saturating_add(self.tts.ram_bytes)
    }
}

/// Why a voice turn was refused: never-fitting demand (503, named), bounded
/// contention (429), or the caller cancelled its own queued turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdmissionRefusal {
    /// The demand can never fit any capacity window.
    NeverFits {
        /// The member whose own demand is oversized, when exactly one is.
        member: Option<&'static str>,
        /// The binding capacity dimension.
        what: &'static str,
    },
    /// Capacity is committed right now and the bounded wait is up.
    Contention {
        /// When the earliest queue slot frees.
        retry_after: Duration,
    },
    /// The stream closed while the turn was queued.
    Cancelled,
}

impl AdmissionRefusal {
    /// HTTP status: 503 / 429 / 499.
    pub(crate) const fn status(self) -> u16 {
        match self {
            Self::NeverFits { .. } => 503,
            Self::Contention { .. } => 429,
            Self::Cancelled => 499,
        }
    }

    /// Wire reason code.
    pub(crate) const fn reason(self) -> &'static str {
        match self {
            Self::NeverFits { .. } => "voice_demand_never_fits",
            Self::Contention { .. } => "voice_admission_busy",
            Self::Cancelled => "voice_turn_cancelled",
        }
    }

    /// Human-readable detail naming the dimension or the bound.
    pub(crate) fn message(self) -> String {
        match self {
            Self::NeverFits {
                member: Some(member),
                what,
            } => format!(
                "voice {member} demand exceeds the configured ledger capacity ({what}); no queue can ever grant it"
            ),
            Self::NeverFits { member: None, what } => format!(
                "joint voice demand exceeds the configured ledger capacity ({what}); no queue can ever grant it"
            ),
            Self::Contention { retry_after } => format!(
                "voice admission busy: gave up waiting after {}s",
                retry_after.as_secs()
            ),
            Self::Cancelled => "voice turn closed while queued".to_owned(),
        }
    }

    /// `Retry-After` hint for the bounded 429.
    pub(crate) const fn retry_after(self) -> Option<Duration> {
        match self {
            Self::Contention { retry_after } => Some(retry_after),
            Self::NeverFits { .. } | Self::Cancelled => None,
        }
    }
}

/// One live voice hold as `/v1/memory` reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VoiceHoldEntry {
    /// Registry id of the hold.
    pub id: u64,
    /// Held admission kinds, in admission order.
    pub kinds: Vec<&'static str>,
    /// Summed byte estimates held.
    pub bytes: u64,
    /// Idle window in seconds.
    pub idle_hold_secs: u64,
    /// When the turn was admitted.
    pub admitted_at: Instant,
}

static HOLDS: LazyLock<Mutex<Vec<VoiceHoldEntry>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static NEXT_HOLD_ID: AtomicU64 = AtomicU64::new(1);

/// Live voice holds for the memory readout, oldest first.
pub(crate) fn voice_holds() -> Vec<VoiceHold> {
    HOLDS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .map(|entry| VoiceHold {
            id: entry.id,
            kinds: entry.kinds.iter().map(|kind| (*kind).to_owned()).collect(),
            bytes: entry.bytes,
            idle_hold_secs: entry.idle_hold_secs,
            held_secs: entry.admitted_at.elapsed().as_secs(),
        })
        .collect()
}

/// An admitted voice turn: the joint lease plus the idle-hold policy.
/// Dropping it releases every member lease and its memory-readout row.
#[derive(Debug)]
pub(crate) struct VoiceLease<'a> {
    held: MultiLease<'a>,
    kinds: Vec<ResourceKind>,
    idle_hold: Duration,
    hold_id: u64,
}

impl VoiceLease<'_> {
    /// The idle window this turn may stay silent before releasing.
    pub(crate) const fn idle_hold(&self) -> Duration {
        self.idle_hold
    }

    /// Whether the turn went idle at `last_activity` for longer than the
    /// hold window (the caller releases on `true`).
    pub(crate) fn idle_expired(&self, last_activity: Instant) -> bool {
        last_activity.elapsed() >= self.idle_hold
    }

    /// Held admission kinds, in admission order.
    pub(crate) fn held_kinds(&self) -> Vec<ResourceKind> {
        self.kinds.clone()
    }

    /// Free the whole demand now, consuming the lease.
    // ponytail: consuming `self` is the API; `self` stays for the Drop guard.
    #[allow(clippy::unused_self)]
    pub(crate) fn release(self) {}
}

impl Drop for VoiceLease<'_> {
    fn drop(&mut self) {
        HOLDS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|entry| entry.id != self.hold_id);
    }
}

/// Admit one voice turn: the whole triple before the first frame, or a
/// named refusal. `cancelled` is the stream's own closed flag, checked
/// while the turn waits in the bounded queues.
pub(crate) fn acquire_voice<'a>(
    ledger: &'a Ledger,
    profile: VoiceProfile,
    cancelled: &AtomicBool,
) -> Result<VoiceLease<'a>, AdmissionRefusal> {
    let members = profile.members();
    let held = match ledger.try_acquire_joint(&members) {
        Ok(held) => held,
        Err(JointError::Oversized { member, what }) => {
            return Err(AdmissionRefusal::NeverFits {
                member: member.map(ResourceKind::label),
                what,
            });
        }
        Err(JointError::Busy) => {
            return match wait_in_queue(ledger, &members, profile.queue_wait, cancelled) {
                Ok(held) => Ok(VoiceLease::new(held, profile)),
                Err(QueuedRefusal::NeverFits { member, what }) => {
                    Err(AdmissionRefusal::NeverFits { member, what })
                }
                Err(QueuedRefusal::Contention { retry_after }) => {
                    Err(AdmissionRefusal::Contention { retry_after })
                }
                Err(QueuedRefusal::Cancelled) => Err(AdmissionRefusal::Cancelled),
            };
        }
    };
    Ok(VoiceLease::new(held, profile))
}

enum QueuedRefusal {
    NeverFits {
        member: Option<&'static str>,
        what: &'static str,
    },
    Contention {
        retry_after: Duration,
    },
    Cancelled,
}

/// The bounded-queue path: one ticket per member, polled until every member
/// is granted. A ticket dropped on any return path is cancelled and can
/// never acquire later; leases granted before a failure drop with `held`.
fn wait_in_queue<'a>(
    ledger: &'a Ledger,
    members: &[Member],
    queue_wait: Duration,
    cancelled: &AtomicBool,
) -> Result<MultiLease<'a>, QueuedRefusal> {
    // One bounded queue slot per turn and per kind: STT and TTS share the
    // Rag bucket, so enqueueing one ticket per member would fill its cap-1
    // queue and refuse the turn before the wait even starts.
    let mut grouped: Vec<Member> = Vec::with_capacity(members.len());
    for member in members {
        if let Some(existing) = grouped.iter_mut().find(|m| m.kind == member.kind) {
            existing.demand = Demand {
                gpu_slots: existing
                    .demand
                    .gpu_slots
                    .saturating_add(member.demand.gpu_slots),
                vram_bytes: existing
                    .demand
                    .vram_bytes
                    .saturating_add(member.demand.vram_bytes),
                ram_bytes: existing
                    .demand
                    .ram_bytes
                    .saturating_add(member.demand.ram_bytes),
                cpu_threads: existing
                    .demand
                    .cpu_threads
                    .saturating_add(member.demand.cpu_threads),
            };
        } else {
            grouped.push(*member);
        }
    }
    let members = grouped.as_slice();
    let mut tickets = Vec::with_capacity(members.len());
    for member in members {
        match ledger.enqueue_with_demand(member.kind, member.demand) {
            Ok(ticket) => tickets.push(Some(ticket)),
            Err(EnqueueError::Oversized { what }) => {
                return Err(QueuedRefusal::NeverFits {
                    member: Some(member.kind.label()),
                    what,
                });
            }
            Err(EnqueueError::QueueFull { retry_after }) => {
                return Err(QueuedRefusal::Contention { retry_after });
            }
        }
    }
    let started = Instant::now();
    let mut held = Vec::with_capacity(members.len());
    loop {
        for slot in &mut tickets {
            let Some(ticket) = slot.as_ref() else {
                continue;
            };
            match ticket.poll() {
                PollOutcome::Granted(lease) => {
                    held.push(lease);
                    *slot = None;
                }
                PollOutcome::Waiting => {}
                PollOutcome::Expired | PollOutcome::Cancelled => {
                    return Err(QueuedRefusal::Contention {
                        retry_after: queue_wait,
                    });
                }
            }
        }
        if held.len() == members.len() {
            return Ok(ledger.join_leases(held));
        }
        if cancelled.load(Ordering::Acquire) {
            return Err(QueuedRefusal::Cancelled);
        }
        if started.elapsed() >= queue_wait {
            return Err(QueuedRefusal::Contention {
                retry_after: queue_wait,
            });
        }
        std::thread::sleep(POLL);
    }
}

impl<'a> VoiceLease<'a> {
    fn new(held: MultiLease<'a>, profile: VoiceProfile) -> Self {
        let hold_id = NEXT_HOLD_ID.fetch_add(1, Ordering::Relaxed);
        let kinds = profile.members().map(|member| member.kind);
        let entry = VoiceHoldEntry {
            id: hold_id,
            kinds: kinds.iter().map(|kind| kind.label()).collect(),
            bytes: profile.held_bytes(),
            idle_hold_secs: profile.idle_hold.as_secs(),
            admitted_at: Instant::now(),
        };
        HOLDS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(entry);
        Self {
            held,
            kinds: kinds.to_vec(),
            idle_hold: profile.idle_hold,
            hold_id,
        }
    }
}
