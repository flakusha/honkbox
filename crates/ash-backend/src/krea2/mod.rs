//! Disconnected synthetic Krea 2 Turbo proof for the shared Ash `DiT` substrate.
//!
//! No `mod krea2` declaration exists in `lib.rs`: nothing here is wired into
//! a route, DTO, device lease, checkpoint loader or availability flag.

pub mod admission;
pub mod block;
pub mod turbo;
