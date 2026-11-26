use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use salvo::http::HeaderValue;

use super::{
    MAX_ATTEMPT_BUDGET, MESH_SCOPE_HEADER, MeshError, MeshUpstream, PRIVATE_PATH_PREFIX,
    PRIVATE_SCOPE_MARKER,
};

/// Request scope — a closed two-value vocabulary. Private is sticky: any
/// private marker forces it, and nothing widens it back to public.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeshScope {
    Public,
    Private,
}

/// Closed outcome vocabulary for reroute metrics. The label is the only
/// value that reaches a metric — never a name, URL, path, model or token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MeshMetricKind {
    Selected,
    Retry,
    Cooldown,
    Rejected,
    PrivateBlocked,
    Exhausted,
}

impl MeshMetricKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::Retry => "retry",
            Self::Cooldown => "cooldown",
            Self::Rejected => "rejected",
            Self::PrivateBlocked => "private_blocked",
            Self::Exhausted => "exhausted",
        }
    }
}

/// The complete label set, fixed at compile time (six bounded series).
pub(crate) const MESH_METRIC_KINDS: [&str; 6] = [
    "selected",
    "retry",
    "cooldown",
    "rejected",
    "private_blocked",
    "exhausted",
];
static MESH_METRIC_COUNTS: [AtomicU64; MESH_METRIC_KINDS.len()] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Record one bounded `kind` outcome. No dynamic label can reach this grid.
pub(crate) fn record_mesh_metric(kind: MeshMetricKind) {
    MESH_METRIC_COUNTS[kind as usize].fetch_add(1, Ordering::Relaxed);
}

/// Counter readout for the metric contract tests.
pub(crate) fn mesh_metric_count(kind: MeshMetricKind) -> u64 {
    MESH_METRIC_COUNTS[kind as usize].load(Ordering::Relaxed)
}

/// Validated, fully resolved inputs to provider selection. Pure data: no
/// headers, client or clock cross this boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RerouteHints {
    pub scope: MeshScope,
    pub group: Option<String>,
    pub targets: Vec<String>,
    pub exclude: Vec<String>,
}

/// `@private` / `private:` tag detection on a name segment. Byte-prefix
/// comparison avoids a lowercase allocation and rejects non-ASCII mimics.
fn private_tag(part: &str) -> bool {
    part.as_bytes()
        .get(..PRIVATE_SCOPE_MARKER.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(PRIVATE_SCOPE_MARKER.as_bytes()))
}

/// A model id `group@private` is a private-scope marker.
pub(crate) fn model_is_private(model: &str) -> bool {
    model.split('@').skip(1).any(private_tag)
}

/// Model group is the part before `@` (`chat@private` -> `chat`).
pub(crate) fn model_group(model: &str) -> &str {
    model
        .split_once('@')
        .map_or(model, |(group, _)| group)
        .trim()
}

/// Upstreams are tagged private by a `@private*` name segment, a `private:`
/// name prefix, or a `/private/v1` base path. No config changes needed: the
/// operator's existing label is the scope declaration.
pub(crate) fn upstream_is_private(upstream: &MeshUpstream) -> bool {
    upstream.name.split('@').skip(1).any(private_tag)
        || upstream.name.split(':').next().is_some_and(private_tag)
        || upstream.base_url.path().starts_with(PRIVATE_PATH_PREFIX)
}

/// Upstream group is the part of its name before `@`.
pub(crate) fn upstream_group(upstream: &MeshUpstream) -> &str {
    upstream
        .name
        .split_once('@')
        .map_or(upstream.name.as_str(), |(group, _)| group)
}

/// Resolve scope from the explicit header, the request path and the model.
/// Any private marker wins; an unknown header value is a named 400, never a
/// silent public default.
pub(crate) fn parse_scope(
    value: Option<&HeaderValue>,
    path: &str,
    model: Option<&str>,
) -> Result<MeshScope, MeshError> {
    let header_scope = match value {
        None => MeshScope::Public,
        Some(value) => match value.to_str().ok().map(str::trim) {
            Some(raw) if raw.eq_ignore_ascii_case(PRIVATE_SCOPE_MARKER) => MeshScope::Private,
            Some(raw) if raw.eq_ignore_ascii_case("public") => MeshScope::Public,
            _ => return Err(MeshError::InvalidHeader(MESH_SCOPE_HEADER)),
        },
    };
    if header_scope == MeshScope::Private
        || path.starts_with(PRIVATE_PATH_PREFIX)
        || model.is_some_and(model_is_private)
    {
        Ok(MeshScope::Private)
    } else {
        Ok(MeshScope::Public)
    }
}

/// Parse a comma-separated provider-name header. Strict syntax: no empty
/// entries, whitespace, path separators or oversized labels. The RAW value is
/// never echoed into the named error (it could carry a token).
pub(crate) fn parse_name_list(
    value: Option<&HeaderValue>,
    header: &'static str,
) -> Result<Vec<String>, MeshError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let invalid = || MeshError::InvalidHeader(header);
    let raw = value.to_str().map_err(|_| invalid())?;
    if raw.trim().is_empty() {
        return Err(invalid());
    }
    let mut names = Vec::new();
    for part in raw.split(',') {
        let name = part.trim();
        if name.is_empty()
            || name.len() > 128
            || name.chars().any(char::is_whitespace)
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@' | b':'))
        {
            return Err(invalid());
        }
        names.push(name.to_owned());
    }
    Ok(names)
}

/// Per-provider failure cooldown. Keys are configured upstream names only,
/// so the map is bounded by config size; every method is deterministic given
/// an injected `Instant` (no hidden clock in the policy helpers).
#[derive(Debug, Default)]
pub(crate) struct Cooldowns {
    until: Mutex<HashMap<String, Instant>>,
}

/// A pathological config value must not pin a provider for days.
const MAX_COOLDOWN: Duration = Duration::from_secs(3600);

impl Cooldowns {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn is_cooling(&self, name: &str, now: Instant) -> bool {
        self.until
            .lock()
            .ok()
            .and_then(|until| until.get(name).copied())
            .is_some_and(|until| until > now)
    }

    pub(crate) fn record_failure(&self, name: &str, ttl: Duration, now: Instant) {
        if let Ok(mut until) = self.until.lock() {
            let until_at = now.checked_add(ttl.min(MAX_COOLDOWN)).unwrap_or(now);
            until.insert(name.to_owned(), until_at);
        }
    }

    pub(crate) fn clear(&self, name: &str) {
        if let Ok(mut until) = self.until.lock() {
            until.remove(name);
        }
    }
}

/// Pure provider selection. Given the hints, a cooling predicate and a clock
/// snapshot it returns at most `budget` upstreams in fallback order, or a
/// named error. No network, no side effects. Pinned targets are never
/// widened: a cooling pin fails closed instead of silently rerouting.
pub(crate) fn select_upstreams<'a>(
    upstreams: &'a [MeshUpstream],
    hints: &RerouteHints,
    cooling: impl Fn(&str) -> bool,
    budget: usize,
) -> Result<Vec<&'a MeshUpstream>, MeshError> {
    let budget = budget.clamp(1, MAX_ATTEMPT_BUDGET);
    for name in hints.targets.iter().chain(hints.exclude.iter()) {
        if !upstreams.iter().any(|u| &u.name == name) {
            return Err(MeshError::TargetConflict(name.clone()));
        }
    }
    if hints
        .targets
        .iter()
        .enumerate()
        .any(|(index, name)| hints.targets[..index].contains(name))
    {
        let name = hints
            .targets
            .last()
            .expect("duplicate implies entries")
            .clone();
        return Err(MeshError::TargetConflict(name));
    }
    if let Some(name) = hints
        .targets
        .iter()
        .find(|name| hints.exclude.contains(*name))
    {
        return Err(MeshError::TargetConflict(name.clone()));
    }

    let pinned = !hints.targets.is_empty();
    // A private request may never be pinned to a public provider: fail closed
    // instead of letting a caller-supplied target widen the scope.
    if pinned
        && hints.scope == MeshScope::Private
        && hints.targets.iter().any(|name| {
            upstreams
                .iter()
                .find(|upstream| &upstream.name == name)
                .is_none_or(|upstream| !upstream_is_private(upstream))
        })
    {
        return Err(MeshError::PrivateScopeBlocked);
    }
    let mut candidates: Vec<&MeshUpstream> = if pinned {
        if hints.targets.iter().any(|name| cooling(name)) {
            return Err(MeshError::TargetUnavailable);
        }
        hints
            .targets
            .iter()
            .filter_map(|name| upstreams.iter().find(|u| &u.name == name))
            .collect()
    } else {
        upstreams
            .iter()
            .filter(|u| !hints.exclude.contains(&u.name))
            // Scope is a strict partition: private requests see private
            // providers only, public requests see public ones only.
            .filter(|u| upstream_is_private(u) == (hints.scope == MeshScope::Private))
            .filter(|u| !cooling(&u.name))
            .collect()
    };
    if candidates.is_empty() {
        return Err(if hints.scope == MeshScope::Private {
            MeshError::PrivateScopeBlocked
        } else {
            MeshError::NoUpstream
        });
    }
    if !pinned && let Some(group) = hints.group.as_deref() {
        // Stable sort: matching model group first, config order within
        // a group. This is the documented fallback order.
        candidates.sort_by_key(|u| std::cmp::Reverse(upstream_group(u) == group));
    }
    candidates.truncate(budget);
    Ok(candidates)
}
