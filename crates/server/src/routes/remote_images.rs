#![allow(
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::format_push_string
)]
//! Opt-in remote image URLs for vision chat (`[vision] remote_image_urls`).
//!
//! Default off: without the flag the chat gates keep rejecting non-`data:`
//! URLs and this module is never reached. When on, an `http(s)` image URL
//! whose host matches `remote_image_allowlist` is fetched with a pinned
//! address, a 10 MiB body cap, a 10 s per-hop timeout, and
//! `image/png|jpeg|webp`-only MIME — at most 8 remote images per message
//! and 40 MiB
//! aggregate bytes per request (`VISION_MAX_REMOTE_IMAGES_PER_MESSAGE` /
//! `VISION_MAX_REMOTE_BYTES_PER_REQUEST`) — then re-wrapped as a `data:`
//! URI so
//! the existing decoder (`chat_prep::decode_image_url`) stays the single
//! parser. The journal then hashes turns that embed the fetched bytes, so
//! the bytes land in the job sidecar record without any journal change.
//!
//! Fetch rule (fail-closed): a hop is authorized iff the URL host matches
//! an allowlist entry (exact hostname, or the resolved IP inside an
//! IP/CIDR entry); the address is resolved and pinned per hop, and every
//! redirect re-authorizes from scratch. A DNS name resolving into a
//! loopback/private/link-local/CGNAT/documentation/cloud-metadata range is
//! still denied unless a covering IP/CIDR entry explicitly allows that
//! range — the rebinding guard — while IP-literal hosts are authorized by
//! their covering entry alone (this is how the loopback test server and an
//! operator's internal image host are allowlisted).

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use honkbox_api_types::{ChatContent, ChatMessage, ContentPart};
use salvo::http::StatusCode;

use crate::config::{
    REMOTE_IMAGE_MAX_BYTES, REMOTE_IMAGE_MAX_REDIRECTS, REMOTE_IMAGE_MIME_TYPES,
    REMOTE_IMAGE_TIMEOUT_SECS, VISION_MAX_REMOTE_BYTES_PER_REQUEST,
    VISION_MAX_REMOTE_IMAGES_PER_MESSAGE, VisionConfig,
};

/// Rejection of one remote image: the HTTP status the route answers, the
/// named `code` the `OpenAI` envelope carries, and the message. Names:
/// `image_url_host_not_allowed`, `image_url_too_large`, `image_url_timeout`
/// (ticket trio) plus `image_url_fetch_failed` (non-2xx, DNS, redirect
/// overflow), `image_url_too_many` (a message carrying more than
/// `VISION_MAX_REMOTE_IMAGES_PER_MESSAGE` remote images) and
/// `image_url_unsupported` (non-`http(s)` scheme, bad MIME, or a
/// `Content-Encoding` that would bypass the size check).
#[derive(Debug)]
pub struct FetchError {
    /// Route status (`400`/`413`/`504`/`502`).
    pub status: StatusCode,
    /// Named error code (`image_url_*`).
    pub code: &'static str,
    /// Human message naming the URL and the cause.
    pub message: String,
}

fn denied(status: StatusCode, code: &'static str, message: String) -> FetchError {
    FetchError {
        status,
        code,
        message,
    }
}

/// One allowlist entry: an exact hostname, or an IP network.
#[derive(Debug, Clone, PartialEq, Eq)]
enum AllowEntry {
    /// Lowercased exact hostname (`example.com`, trailing dot stripped).
    Host(String),
    /// IP network; IPv4 as `u32`, IPv6 as `u128`.
    Net(IpNet),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IpNet {
    V4 { net: u32, mask: u32 },
    V6 { net: u128, mask: u128 },
}

impl IpNet {
    fn covers(self, ip: &IpAddr) -> bool {
        match (self, ip) {
            (IpNet::V4 { net, mask }, IpAddr::V4(addr)) => u32::from(*addr) & mask == net,
            (IpNet::V6 { net, mask }, IpAddr::V6(addr)) => u128::from(*addr) & mask == net,
            _ => false,
        }
    }
}

/// Parse one allowlist entry: `a.b.c.d/p` or `addr/p` CIDR, a bare IP
/// (full-length network), else an exact hostname. Unparsable entries never
/// match (fail-closed); the caller warns about them.
fn parse_entry(entry: &str) -> Option<AllowEntry> {
    let entry = entry.trim();
    if entry.is_empty() {
        return None;
    }
    if let Some((addr, prefix)) = entry.split_once('/') {
        let prefix: u8 = prefix.trim().parse().ok()?;
        let addr: IpAddr = addr.trim().parse().ok()?;
        return match addr {
            IpAddr::V4(ip) if prefix <= 32 => {
                let mask = if prefix == 0 {
                    0
                } else {
                    u32::MAX << (32 - prefix)
                };
                Some(AllowEntry::Net(IpNet::V4 {
                    net: u32::from(ip) & mask,
                    mask,
                }))
            }
            IpAddr::V6(ip) if prefix <= 128 => {
                let mask = if prefix == 0 {
                    0
                } else {
                    u128::MAX << (128 - prefix)
                };
                Some(AllowEntry::Net(IpNet::V6 {
                    net: u128::from(ip) & mask,
                    mask,
                }))
            }
            _ => None,
        };
    }
    if let Ok(ip) = entry.parse::<IpAddr>() {
        return match ip {
            IpAddr::V4(addr) => Some(AllowEntry::Net(IpNet::V4 {
                net: u32::from(addr),
                mask: u32::MAX,
            })),
            IpAddr::V6(addr) => Some(AllowEntry::Net(IpNet::V6 {
                net: u128::from(addr),
                mask: u128::MAX,
            })),
        };
    }
    Some(AllowEntry::Host(entry.trim_end_matches('.').to_lowercase()))
}

/// Denied IPv4 ranges: loopback, private, link-local (covers the cloud
/// metadata address), CGNAT, current-network, documentation, multicast+.
/// Denied IPv6 ranges: loopback, unspecified, link-local, unique-local,
/// documentation, IPv4-mapped (checked after canonicalization), multicast.
const DENY_V4: [([u8; 4], u8); 13] = [
    ([127, 0, 0, 0], 8),
    ([10, 0, 0, 0], 8),
    ([172, 16, 0, 0], 12),
    ([192, 168, 0, 0], 16),
    ([169, 254, 0, 0], 16),
    ([100, 64, 0, 0], 10),
    ([0, 0, 0, 0], 8),
    ([192, 0, 2, 0], 24),
    ([198, 51, 100, 0], 24),
    ([203, 0, 113, 0], 24),
    ([224, 0, 0, 0], 4),
    ([240, 0, 0, 0], 4),
    ([192, 88, 99, 0], 24),
];

const DENY_V6: [([u16; 8], u8); 7] = [
    ([0, 0, 0, 0, 0, 0, 0, 1], 128),
    ([0, 0, 0, 0, 0, 0, 0, 0], 128),
    ([0xfe80, 0, 0, 0, 0, 0, 0, 0], 10),
    ([0xfc00, 0, 0, 0, 0, 0, 0, 0], 7),
    ([0x2001, 0xdb8, 0, 0, 0, 0, 0, 0], 32),
    ([0xff00, 0, 0, 0, 0, 0, 0, 0], 8),
    ([0, 0, 0, 0, 0, 0xffff, 0, 0], 96),
];

/// `true` when a resolved address lands in a denied range (the rebinding
/// guard's set). The caller canonicalizes first (`::ffff:1.2.3.4` → IPv4).
fn ip_denied(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(addr) => {
            let bits = u32::from(*addr);
            DENY_V4.iter().any(|(octets, prefix)| {
                let net = u32::from_be_bytes(*octets);
                let mask = if *prefix == 0 {
                    0
                } else {
                    u32::MAX << (32 - prefix)
                };
                bits & mask == net & mask
            })
        }
        IpAddr::V6(addr) => {
            let bits = u128::from(*addr);
            DENY_V6.iter().any(|(groups, prefix)| {
                let net = groups
                    .iter()
                    .fold(0u128, |acc, group| (acc << 16) | u128::from(*group));
                let mask = if *prefix == 0 {
                    0
                } else {
                    u128::MAX << (128 - prefix)
                };
                bits & mask == net & mask
            })
        }
    }
}

/// Authorize one hop. `resolved` is the pinned address (`None` before DNS):
/// hostname entries match on the host alone, IP/CIDR entries need the
/// address. The rebinding guard denies a DNS name whose address lands in a
/// denied range unless a covering IP/CIDR entry explicitly allows it;
/// IP-literal hosts are authorized by their covering entry alone.
fn host_allowed(host: &str, resolved: Option<IpAddr>, entries: &[AllowEntry]) -> bool {
    let normalized = host.trim_end_matches('.').to_lowercase();
    let net_covers = |ip: &IpAddr| {
        entries.iter().any(|entry| match entry {
            AllowEntry::Net(net) => net.covers(ip),
            AllowEntry::Host(_) => false,
        })
    };
    let name_match = entries.iter().any(|entry| match entry {
        AllowEntry::Host(name) => *name == normalized,
        AllowEntry::Net(_) => false,
    });
    // Before DNS there is no address yet; an IP-literal host is authorized
    // by its covering entry alone.
    let literal_match =
        resolved.is_none() && host.parse::<IpAddr>().is_ok_and(|ip| net_covers(&ip));
    let net_match = resolved.is_some_and(|ip| net_covers(&ip));
    if !(name_match || literal_match || net_match) {
        return false;
    }
    // Rebinding guard: a name resolving into a denied range is refused
    // unless a covering IP/CIDR entry explicitly allows that range.
    if resolved.is_some_and(|ip| ip_denied(&ip)) && !net_match {
        return false;
    }
    true
}

/// Fetch every `http(s)` image URL in `messages`, re-wrapping each body as
/// a `data:` URI (verified MIME + base64). Messages without remote URLs
/// pass through unchanged. The flag off means "nothing to fetch" — the
/// chat gates own the rejection in that case.
pub async fn fetch_remote_images(
    config: &VisionConfig,
    messages: &[ChatMessage],
) -> Result<Vec<ChatMessage>, FetchError> {
    if !config.remote_image_urls {
        return Ok(messages.to_vec());
    }
    let mut entries = Vec::with_capacity(config.remote_image_allowlist.len());
    let mut invalid = 0;
    for raw in &config.remote_image_allowlist {
        match parse_entry(raw) {
            Some(entry) => entries.push(entry),
            None => invalid += 1,
        }
    }
    if invalid > 0 {
        tracing::warn!(
            invalid,
            "vision.remote_image_allowlist ignores invalid entries (fail-closed)"
        );
    }
    // Aggregate budget: every fetched body draws from one per-request pool.
    let mut budget_left = VISION_MAX_REMOTE_BYTES_PER_REQUEST;
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let Some(parts) = message.content.ordered_parts() else {
            out.push(message.clone());
            continue;
        };
        // Count cap per message, before fetching anything for it: history
        // messages may carry remote images in total, but no single message
        // may exceed `VISION_MAX_REMOTE_IMAGES_PER_MESSAGE`.
        let remote_count = parts
            .iter()
            .filter(|part| {
                matches!(part, ContentPart::ImageUrl { image_url } if is_remote(&image_url.url))
            })
            .count();
        if remote_count > VISION_MAX_REMOTE_IMAGES_PER_MESSAGE {
            return Err(denied(
                StatusCode::BAD_REQUEST,
                "image_url_too_many",
                format!(
                    "image_url_too_many: {remote_count} remote images in one message exceed the \
                     {VISION_MAX_REMOTE_IMAGES_PER_MESSAGE}-image per-message limit"
                ),
            ));
        }
        if remote_count == 0 {
            out.push(message.clone());
            continue;
        }
        let mut rewritten = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                ContentPart::ImageUrl { image_url } if is_remote(&image_url.url) => {
                    let uri = fetch_one(&image_url.url, &entries, &mut budget_left).await?;
                    rewritten.push(ContentPart::ImageUrl {
                        image_url: honkbox_api_types::ImageUrl { url: uri },
                    });
                }
                other => rewritten.push(other.clone()),
            }
        }
        let mut message = message.clone();
        message.content = ChatContent::from_parts(rewritten);
        out.push(message);
    }
    Ok(out)
}

/// `true` for the URLs this module fetches (the gate pre-filters the rest).
fn is_remote(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// Fetch step for the chat routes: messages without images pass through
/// untouched (no copy beyond the move); otherwise allowlisted `http(s)`
/// URLs become `data:` URIs. Route-shaped errors for the `?` operator.
pub async fn fetch_chat_images(
    config: &VisionConfig,
    messages: Vec<ChatMessage>,
) -> Result<Vec<ChatMessage>, (StatusCode, String)> {
    if !messages.iter().any(|message| message.content.has_image) {
        return Ok(messages);
    }
    fetch_remote_images(config, &messages)
        .await
        .map_err(|err| (err.status, err.message))
}

/// Fetch one URL into a `data:` URI, following at most
/// `REMOTE_IMAGE_MAX_REDIRECTS` hops with fresh authorization + pin each.
/// `budget` is the request-wide aggregate byte pool this body draws from.
async fn fetch_one(
    url: &str,
    entries: &[AllowEntry],
    budget: &mut u64,
) -> Result<String, FetchError> {
    let mut current = url.to_owned();
    for _ in 0..=REMOTE_IMAGE_MAX_REDIRECTS {
        match fetch_hop(&current, entries).await? {
            (final_url, Hop::Body(response)) => {
                return read_body(&final_url, response, budget).await;
            }
            (_, Hop::Redirect(target)) => current = target,
        }
    }
    Err(denied(
        StatusCode::BAD_GATEWAY,
        "image_url_fetch_failed",
        format!("image_url_fetch_failed: {url:?} exceeds {REMOTE_IMAGE_MAX_REDIRECTS} redirects"),
    ))
}

/// One hop's outcome: consume this response body, or follow the target with
/// a fresh hop (re-authorize + re-pin from scratch).
enum Hop {
    Body(reqwest::Response),
    Redirect(String),
}

/// Authorize, resolve + pin, and fetch one hop. Redirects are returned, not
/// followed, so the loop re-authorizes every hop (the rebinding guard).
async fn fetch_hop(current: &str, entries: &[AllowEntry]) -> Result<(String, Hop), FetchError> {
    let parsed = reqwest::Url::parse(current).map_err(|err| {
        denied(
            StatusCode::BAD_REQUEST,
            "image_url_host_not_allowed",
            format!("image_url_host_not_allowed: {current:?} does not parse: {err}"),
        )
    })?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err(denied(
            StatusCode::BAD_REQUEST,
            "image_url_unsupported",
            format!(
                "image_url_unsupported: {:?} is not http(s) (remote fetching serves http(s) only)",
                current
            ),
        ));
    }
    if !parsed.username().is_empty() {
        return Err(denied(
            StatusCode::BAD_REQUEST,
            "image_url_host_not_allowed",
            format!("image_url_host_not_allowed: {current:?} carries credentials (never sent)"),
        ));
    }
    let host = parsed.host_str().ok_or_else(|| {
        denied(
            StatusCode::BAD_REQUEST,
            "image_url_host_not_allowed",
            format!("image_url_host_not_allowed: {current:?} has no host"),
        )
    })?;
    // Pre-DNS refusal: no entry can possibly authorize this host, so no
    // packet is ever sent (a private/unroutable host fails here, fast).
    if !host_allowed(host, None, entries) {
        return Err(not_allowlisted(current));
    }
    let port = parsed.port_or_known_default().ok_or_else(|| {
        denied(
            StatusCode::BAD_GATEWAY,
            "image_url_fetch_failed",
            format!("image_url_fetch_failed: {current:?} has no usable port"),
        )
    })?;
    // Resolve and pin: one address per hop, so DNS cannot change
    // mid-fetch (rebinding closed by construction).
    let mut pinned: Option<SocketAddr> = None;
    if host.parse::<IpAddr>().is_err() {
        let mut addrs = tokio::net::lookup_host((host, port)).await.map_err(|err| {
            denied(
                StatusCode::BAD_GATEWAY,
                "image_url_fetch_failed",
                format!("image_url_fetch_failed: {current:?} does not resolve: {err}"),
            )
        })?;
        pinned = addrs.next();
    }
    let resolved = pinned.map(|addr| addr.ip().to_canonical());
    if !host_allowed(host, resolved, entries) {
        return Err(not_allowlisted(current));
    }
    let timeout = Duration::from_secs(REMOTE_IMAGE_TIMEOUT_SECS);
    let mut builder = reqwest::Client::builder()
        .connect_timeout(timeout)
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy();
    if let (Some(addr), false) = (pinned, host.parse::<IpAddr>().is_ok()) {
        builder = builder.resolve(host, addr);
    }
    let client = builder.build().map_err(|err| {
        denied(
            StatusCode::BAD_GATEWAY,
            "image_url_fetch_failed",
            format!("image_url_fetch_failed: cannot build fetch client: {err}"),
        )
    })?;
    let response = client
        .get(current)
        .send()
        .await
        .map_err(|err| classify_send_error(current, err))?;
    let status = response.status();
    if status.is_redirection() {
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .ok_or_else(|| {
                denied(
                    StatusCode::BAD_GATEWAY,
                    "image_url_fetch_failed",
                    format!("image_url_fetch_failed: {current:?} redirects without a location"),
                )
            })?;
        let location = location.to_str().map_err(|_| {
            denied(
                StatusCode::BAD_GATEWAY,
                "image_url_fetch_failed",
                format!("image_url_fetch_failed: {current:?} redirects to a non-ASCII location"),
            )
        })?;
        let target = parsed.join(location).map_err(|err| {
            denied(
                StatusCode::BAD_GATEWAY,
                "image_url_fetch_failed",
                format!("image_url_fetch_failed: {current:?} has an unusable redirect: {err}"),
            )
        })?;
        return Ok((current.to_owned(), Hop::Redirect(target.to_string())));
    }
    if !status.is_success() {
        return Err(denied(
            StatusCode::BAD_GATEWAY,
            "image_url_fetch_failed",
            format!("image_url_fetch_failed: {current:?} answered {status}"),
        ));
    }
    Ok((current.to_owned(), Hop::Body(response)))
}

/// Shared refusal for a host no allowlist entry authorizes.
fn not_allowlisted(current: &str) -> FetchError {
    denied(
        StatusCode::BAD_REQUEST,
        "image_url_host_not_allowed",
        format!(
            "image_url_host_not_allowed: {current:?} matches no vision.remote_image_allowlist entry"
        ),
    )
}

/// Shared refusal for a fetch that would push the request past the
/// `VISION_MAX_REMOTE_BYTES_PER_REQUEST` aggregate cap.
fn aggregate_too_large(url: &str, budget: u64) -> FetchError {
    denied(
        StatusCode::PAYLOAD_TOO_LARGE,
        "image_url_too_large",
        format!(
            "image_url_too_large: {url:?} would exceed the \
             {VISION_MAX_REMOTE_BYTES_PER_REQUEST}-byte aggregate cap per request \
             ({budget} bytes left)"
        ),
    )
}

/// Map a `reqwest` send error: timeouts are the named 504, the rest is a
/// 502 carrying the cause.
fn classify_send_error(url: &str, err: reqwest::Error) -> FetchError {
    if err.is_timeout() {
        return denied(
            StatusCode::GATEWAY_TIMEOUT,
            "image_url_timeout",
            format!("image_url_timeout: {url:?} exceeded {REMOTE_IMAGE_TIMEOUT_SECS}s"),
        );
    }
    denied(
        StatusCode::BAD_GATEWAY,
        "image_url_fetch_failed",
        format!("image_url_fetch_failed: {url:?}: {err}"),
    )
}

/// Check MIME + encoding, then stream the body under the 10 MiB per-image
/// cap and the request-wide aggregate budget (`budget`, decremented by the
/// bytes actually read; the `Content-Length` header is advisory only — a
/// lying server still hits the caps while streaming).
async fn read_body(
    url: &str,
    mut response: reqwest::Response,
    budget: &mut u64,
) -> Result<String, FetchError> {
    if let Some(encoding) = response.headers().get(reqwest::header::CONTENT_ENCODING) {
        let encoding = encoding.as_bytes();
        if !encoding.eq_ignore_ascii_case(b"identity") {
            return Err(denied(
                StatusCode::BAD_REQUEST,
                "image_url_unsupported",
                format!(
                    "image_url_unsupported: {url:?} uses content-encoding {encoding:?} (encoded bodies bypass the size check)"
                ),
            ));
        }
    }
    let mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map_or_default(|value| value.split(';').next().unwrap_or("").trim().to_lowercase());
    if !REMOTE_IMAGE_MIME_TYPES.contains(&mime.as_str()) {
        return Err(denied(
            StatusCode::BAD_REQUEST,
            "image_url_unsupported",
            format!(
                "image_url_unsupported: {url:?} serves {mime:?} (accepted: {})",
                REMOTE_IMAGE_MIME_TYPES.join(", ")
            ),
        ));
    }
    if response
        .content_length()
        .is_some_and(|len| len > REMOTE_IMAGE_MAX_BYTES)
    {
        return Err(denied(
            StatusCode::PAYLOAD_TOO_LARGE,
            "image_url_too_large",
            format!(
                "image_url_too_large: {url:?} declares a body over {REMOTE_IMAGE_MAX_BYTES} bytes"
            ),
        ));
    }
    // Aggregate cap: a declared body the remaining per-request budget
    // cannot hold is rejected before a byte is read.
    if response.content_length().is_some_and(|len| len > *budget) {
        return Err(aggregate_too_large(url, *budget));
    }
    let mut body = Vec::new();
    let mut read: u64 = 0;
    loop {
        match response.chunk().await {
            Err(err) => return Err(classify_send_error(url, err)),
            Ok(None) => break,
            Ok(Some(chunk)) => {
                read = read.saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
                if read > REMOTE_IMAGE_MAX_BYTES {
                    return Err(denied(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "image_url_too_large",
                        format!(
                            "image_url_too_large: {url:?} streams past {REMOTE_IMAGE_MAX_BYTES} bytes"
                        ),
                    ));
                }
                if read > *budget {
                    return Err(aggregate_too_large(url, *budget));
                }
                body.extend_from_slice(&chunk);
            }
        }
    }
    *budget -= read;
    use base64::Engine as _;
    let encoded = base64::engine::general_purpose::STANDARD.encode(&body);
    Ok(format!("data:{mime};base64,{encoded}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use honkbox_api_types::{ChatRole, ImageUrl};
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn enabled(entries: &[&str]) -> VisionConfig {
        VisionConfig {
            remote_image_urls: true,
            remote_image_allowlist: entries.iter().map(ToString::to_string).collect(),
        }
    }

    fn image_message(url: &str) -> ChatMessage {
        ChatMessage {
            role: ChatRole::User,
            content: ChatContent::from_parts(vec![
                ContentPart::Text {
                    text: "see ".to_owned(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: url.to_owned(),
                    },
                },
            ]),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Loopback fake image server: one connection, one canned response.
    /// The handle is joined only when the test expects a connection (deny
    /// tests drop it: no packet is ever sent, so nobody arrives).
    fn serve_once(response: Vec<u8>) -> (SocketAddr, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("loopback addr");
        let handle = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(&response);
            }
        });
        (addr, handle)
    }

    fn response(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut head = format!("HTTP/1.1 {status}\r\n");
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("connection: close\r\n\r\n");
        let mut out = head.into_bytes();
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn allowlist_parses_hosts_and_cidrs() {
        let entries: Vec<AllowEntry> = ["Example.COM.", "10.0.0.0/8", "127.0.0.1", "::1/128"]
            .iter()
            .map(|raw| parse_entry(raw).expect("parses"))
            .collect();
        assert!(matches!(entries[0], AllowEntry::Host(_)));
        assert!(matches!(entries[1], AllowEntry::Net(_)));
        assert!(parse_entry("not a host name!").is_some());
        assert!(parse_entry("10.0.0.0/33").is_none());
        assert!(parse_entry("").is_none());
    }

    #[test]
    fn denied_ranges_cover_the_ssrf_set() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "fc00::1",
        ] {
            assert!(ip_denied(&ip.parse().expect("ip")), "{ip} denied");
        }
        for ip in [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "2001:4860:4860::8888",
        ] {
            assert!(!ip_denied(&ip.parse().expect("ip")), "{ip} allowed");
        }
    }

    #[tokio::test]
    async fn allowlisted_loopback_fetch_rewraps_bytes() {
        let (addr, handle) = serve_once(response(
            "200 OK",
            &[("content-type", "image/png"), ("content-length", "5")],
            b"PNG07",
        ));
        let url = format!("http://{addr}/img.png");
        let out = fetch_remote_images(&enabled(&["127.0.0.1"]), &[image_message(&url)])
            .await
            .expect("allowlisted fetch serves");
        handle.join().expect("server done");
        let images = &out[0].content.images;
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].text_offset, "see ".len());
        assert_eq!(out[0].content.text.as_deref(), Some("see "));
        let uri = &images[0].url;
        assert!(uri.starts_with("data:image/png;base64,"), "{uri}");
        use base64::Engine as _;
        let raw = uri.split(',').nth(1).expect("payload");
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(raw)
                .expect("decodes"),
            b"PNG07"
        );
    }

    #[tokio::test]
    async fn private_host_is_denied_before_connect() {
        let err = fetch_remote_images(
            &enabled(&["127.0.0.1"]),
            &[image_message("http://10.255.255.1/img.png")],
        )
        .await
        .expect_err("private host denied");
        assert_eq!(err.code, "image_url_host_not_allowed");
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn oversized_body_is_rejected_on_declared_length() {
        let declared = (REMOTE_IMAGE_MAX_BYTES + 1).to_string();
        let (addr, _handle) = serve_once(response(
            "200 OK",
            &[
                ("content-type", "image/png"),
                ("content-length", declared.as_str()),
            ],
            b"",
        ));
        let err = fetch_remote_images(
            &enabled(&["127.0.0.1"]),
            &[image_message(&format!("http://{addr}/big.png"))],
        )
        .await
        .expect_err("oversized body denied");
        assert_eq!(err.code, "image_url_too_large");
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn lying_length_still_hits_the_stream_cap() {
        let big = vec![0u8; 11 * 1024 * 1024];
        let (addr, handle) = serve_once(response("200 OK", &[("content-type", "image/png")], &big));
        let err = fetch_remote_images(
            &enabled(&["127.0.0.1"]),
            &[image_message(&format!("http://{addr}/lie.png"))],
        )
        .await
        .expect_err("streaming cap enforced");
        handle.join().expect("server done");
        assert_eq!(err.code, "image_url_too_large");
    }

    #[tokio::test]
    async fn bad_mime_is_unsupported() {
        let (addr, handle) = serve_once(response(
            "200 OK",
            &[("content-type", "text/html"), ("content-length", "2")],
            b"hi",
        ));
        let err = fetch_remote_images(
            &enabled(&["127.0.0.1"]),
            &[image_message(&format!("http://{addr}/page"))],
        )
        .await
        .expect_err("html denied");
        handle.join().expect("server done");
        assert_eq!(err.code, "image_url_unsupported");
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn redirect_to_denied_host_is_denied() {
        let (addr, handle) = serve_once(response(
            "302 Found",
            &[("location", "http://10.0.0.1/img.png")],
            b"",
        ));
        let err = fetch_remote_images(
            &enabled(&["127.0.0.1"]),
            &[image_message(&format!("http://{addr}/hop"))],
        )
        .await
        .expect_err("redirect target denied");
        handle.join().expect("server done");
        assert_eq!(err.code, "image_url_host_not_allowed");
    }

    /// Timeout path (opt-in, never CI): the server stalls past the 10 s
    /// per-hop budget; the error must be the named 504, not a 502.
    #[tokio::test]
    #[ignore = "stalls past the 10 s fetch budget by design"]
    async fn stalled_server_times_out_by_name() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("loopback addr");
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                std::thread::sleep(Duration::from_secs(REMOTE_IMAGE_TIMEOUT_SECS + 10));
            }
        });
        let err = fetch_remote_images(
            &enabled(&["127.0.0.1"]),
            &[image_message(&format!("http://{addr}/stall"))],
        )
        .await
        .expect_err("stall times out");
        assert_eq!(err.code, "image_url_timeout");
        assert_eq!(err.status, StatusCode::GATEWAY_TIMEOUT);
    }
}
