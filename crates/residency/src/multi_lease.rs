//! Joint multi-kind admission: one all-or-nothing decision over several
//! `(kind, demand)` members, so a voice turn (STT + LLM + TTS) acquires its
//! whole demand before the first audio frame and never discovers a missing
//! slot mid-turn.
//!
//! The fast path ([`Ledger::try_acquire_joint`]) checks and commits every
//! member under ONE lock: either all are granted or none is. The queued
//! path is composed from the per-kind [`Ticket`](super::Ticket) primitives
//! by the caller and joined with [`Ledger::join_leases`]. A [`MultiLease`]
//! drops each member lease exactly once — on every exit path.

use std::fmt;
use std::time::Duration;

use super::{Demand, Lease, Ledger, ResourceKind, lock};

/// One member of a joint demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    /// Admission kind the demand is booked under.
    pub kind: ResourceKind,
    /// What this member holds for the whole joint lease.
    pub demand: Demand,
}

/// Why a joint fast path refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointError {
    /// Capacity is committed to other jobs right now; queue or retry.
    Busy,
    /// The demand can never fit: `member` names the member whose own
    /// demand alone exceeds a capacity dimension, `None` when only the
    /// summed demand does; `what` names the binding dimension.
    Oversized {
        /// The member that can never fit (its own demand is oversized).
        member: Option<ResourceKind>,
        /// The binding capacity dimension ("gpu slots", "vram budget", …).
        what: &'static str,
    },
}

impl fmt::Display for JointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => write!(f, "resource demand is committed to other jobs right now"),
            Self::Oversized { member: None, what } => write!(
                f,
                "joint resource demand exceeds the configured ledger capacity ({what}); \
                 no queue can ever grant it"
            ),
            Self::Oversized {
                member: Some(kind),
                what,
            } => write!(
                f,
                "{kind} resource demand exceeds the configured ledger capacity ({what}); \
                 no queue can ever grant it"
            ),
        }
    }
}

impl std::error::Error for JointError {}

/// Proof of a joint reservation: one lease per member. Dropping (or
/// [`MultiLease::release`]) frees exactly the demand every member committed.
#[derive(Debug)]
pub struct MultiLease<'a> {
    leases: Vec<Lease<'a>>,
}

impl MultiLease<'_> {
    /// The member kinds, in request order.
    #[must_use]
    pub fn kinds(&self) -> Vec<ResourceKind> {
        self.leases.iter().map(Lease::kind).collect()
    }

    /// The summed demand held by every member.
    #[must_use]
    pub fn held(&self) -> Demand {
        self.leases
            .iter()
            .fold(Demand::default(), |sum, lease| sum.plus(lease.demand()))
    }

    /// Free every member reservation NOW, consuming the joint lease.
    pub fn release(self) {}
}

impl Lease<'_> {
    /// The demand this lease holds (read-only probe for joint readouts).
    #[must_use]
    pub fn demand(&self) -> Demand {
        self.demand
    }
}

impl Demand {
    /// Component-wise demand sum.
    fn plus(self, other: Demand) -> Demand {
        Demand {
            gpu_slots: self.gpu_slots.saturating_add(other.gpu_slots),
            vram_bytes: self.vram_bytes.saturating_add(other.vram_bytes),
            ram_bytes: self.ram_bytes.saturating_add(other.ram_bytes),
            cpu_threads: self.cpu_threads.saturating_add(other.cpu_threads),
        }
    }
}

impl Ledger {
    /// Reserve EVERY member now, or nothing: [`JointError::Oversized`] when
    /// a member or the summed demand can never fit (a 503 upstream —
    /// queueing cannot help), [`JointError::Busy`] when the capacity is
    /// committed to other jobs right now (the caller may queue).
    ///
    /// An empty member list is refused as `Oversized`: nothing to hold is
    /// not an admission.
    pub fn try_acquire_joint(&self, members: &[Member]) -> Result<MultiLease<'_>, JointError> {
        let mut inner = lock(&self.inner);
        if members.is_empty() {
            return Err(JointError::Oversized {
                member: None,
                what: "no members",
            });
        }
        let total = members
            .iter()
            .fold(Demand::default(), |sum, member| sum.plus(member.demand));
        for member in members {
            if inner.config.capacities.oversized(member.demand) {
                inner.counters.rejections_capacity[member.kind.slot()] += 1;
                return Err(JointError::Oversized {
                    member: Some(member.kind),
                    what: Self::oversized_what(&inner.config, member.demand),
                });
            }
        }
        if inner.config.capacities.oversized(total) {
            let slot = members[0].kind.slot();
            inner.counters.rejections_capacity[slot] += 1;
            return Err(JointError::Oversized {
                member: None,
                what: Self::oversized_what(&inner.config, total),
            });
        }
        if members
            .iter()
            .any(|member| Self::exclusive_conflict(&inner, member.kind))
            || inner.config.capacities.exhausted(&inner.committed, total)
        {
            let slot = members[0].kind.slot();
            inner.counters.rejections_busy[slot] += 1;
            return Err(JointError::Busy);
        }
        // Joint GPU members must be accounted per device. Device-aware joint
        // admission does not exist yet, so on a multi-device inventory refuse
        // rather than let a later `pick_device` double-book a device.
        let joint_gpu = members.iter().any(|member| member.demand.gpu_slots > 0);
        if joint_gpu && inner.devices.len() > 1 {
            inner.counters.rejections_busy[members[0].kind.slot()] += 1;
            return Err(JointError::Busy);
        }
        let single_device = (inner.devices.len() == 1).then_some(0);
        let leases = members
            .iter()
            .map(|member| {
                let device = if member.demand.gpu_slots > 0 {
                    single_device
                } else {
                    None
                };
                Self::grant(self, &mut inner, member.kind, member.demand, device)
            })
            .collect();
        Ok(MultiLease { leases })
    }

    /// Join already-granted leases (the queued path) into one joint lease so
    /// they release together. Every lease must come from THIS ledger.
    pub fn join_leases<'a>(&'a self, leases: Vec<Lease<'a>>) -> MultiLease<'a> {
        for lease in &leases {
            debug_assert!(std::ptr::eq(lease.ledger, self));
        }
        MultiLease { leases }
    }

    /// The queue TTL configured for `kind` (a joint waiter's bound is the
    /// tightest member TTL; `Duration::ZERO` = never expires).
    #[must_use]
    pub fn queue_ttl(&self, kind: ResourceKind) -> Duration {
        lock(&self.inner).config.kinds[kind.slot()].ttl
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AcquireError, Committed, DeviceSlot, LedgerConfig};
    use super::*;

    fn members() -> [Member; 3] {
        [
            Member {
                kind: ResourceKind::Rag,
                demand: Demand::default(),
            },
            Member {
                kind: ResourceKind::Llm,
                demand: Demand::for_kind(ResourceKind::Llm),
            },
            Member {
                kind: ResourceKind::Rag,
                demand: Demand::default(),
            },
        ]
    }

    #[test]
    fn joint_grant_holds_every_member_and_releases_all_on_drop() {
        let ledger = Ledger::new();
        let joint = ledger.try_acquire_joint(&members()).expect("slot free");
        assert_eq!(
            joint.kinds(),
            vec![ResourceKind::Rag, ResourceKind::Llm, ResourceKind::Rag]
        );
        assert_eq!(joint.held(), Demand::for_kind(ResourceKind::Llm));
        let snapshot = ledger.resource_snapshot();
        assert_eq!(snapshot.committed.gpu_slots, 1);
        assert_eq!(ledger.stats(ResourceKind::Rag).running, 2);
        assert_eq!(ledger.stats(ResourceKind::Llm).running, 1);
        drop(joint);
        let snapshot = ledger.resource_snapshot();
        assert_eq!(snapshot.committed, Committed::default());
        assert_eq!(ledger.stats(ResourceKind::Llm).hold_count, 1);
        assert_eq!(ledger.stats(ResourceKind::Rag).hold_count, 2);
    }

    #[test]
    fn joint_busy_and_oversized_commit_nothing() {
        let ledger = Ledger::new();
        let other = ledger.try_acquire(ResourceKind::Sd).expect("slot free");
        assert_eq!(
            ledger.try_acquire_joint(&members()).err(),
            Some(JointError::Busy)
        );
        assert_eq!(ledger.stats(ResourceKind::Rag).running, 0);
        drop(other);

        let oversized = [Member {
            kind: ResourceKind::Embed,
            demand: Demand {
                gpu_slots: 2,
                ..Demand::default()
            },
        }];
        assert_eq!(
            ledger.try_acquire_joint(&oversized).err(),
            Some(JointError::Oversized {
                member: Some(ResourceKind::Embed),
                what: "gpu slots"
            })
        );
        assert_eq!(
            ledger.try_acquire_joint(&[]).err(),
            Some(JointError::Oversized {
                member: None,
                what: "no members"
            })
        );
        assert_eq!(ledger.resource_snapshot().committed.gpu_slots, 0);
    }

    #[test]
    fn joint_gpu_grant_never_double_books_a_device() {
        let gpu = [Member {
            kind: ResourceKind::Llm,
            demand: Demand {
                gpu_slots: 1,
                ..Demand::default()
            },
        }];
        // Multi-device inventory: joint GPU admission is not device-aware,
        // so it refuses rather than let a later pick double-book a device.
        let ledger = Ledger::with_devices(
            LedgerConfig::new(),
            vec![DeviceSlot::single(0), DeviceSlot::single(1)],
        );
        assert_eq!(ledger.try_acquire_joint(&gpu).err(), Some(JointError::Busy));
        assert!(
            ledger
                .devices()
                .iter()
                .all(|slot| slot.committed_gpu_slots == 0 && slot.running_leases == 0)
        );

        // Single-device inventory: the joint grant pins device 0, and no
        // second acquire can take that slot until the joint lease drops.
        let single = Ledger::with_devices(LedgerConfig::new(), vec![DeviceSlot::single(0)]);
        let joint = single.try_acquire_joint(&gpu).expect("slot free");
        assert_eq!(
            single.try_acquire(ResourceKind::Sd).err(),
            Some(AcquireError::Busy)
        );
        let occupied = single.devices();
        assert_eq!(occupied[0].committed_gpu_slots, 1);
        assert_eq!(occupied[0].running_leases, 1);
        drop(joint);
        assert_eq!(single.devices()[0].committed_gpu_slots, 0);
    }
}
