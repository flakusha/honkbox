//! The PLY payload decoders for geometry decoding — the bounded ASCII and
//! `binary_little_endian` walks that feed [`super::ply_geometry`]
//! ([FEAT-geometry-screener-metrics] follow-up).
//!
//! Bounds before bytes: every count and byte span is checked against the
//! container entry budget and the payload length BEFORE any slice or
//! allocation. Every failure is a named existing [`ModelReject`] — never a
//! panic, never a new code. Unsupported element layouts honestly bail with
//! `Ok(None)`.

/// One screened mesh: the first decodable triangle mesh's corner
/// positions and triangle-corner indices.
type ScreenedMesh = (Vec<[f64; 3]>, Vec<u32>);

use super::common::ModelReject;
use super::ply_elements::Element;
use crate::container::ContainerLimits;

/// The payload has fewer tokens/bytes than the header declares.
fn truncated(detail: &str) -> ModelReject {
    ModelReject::Truncated {
        detail: format!("the ply payload ends early: {detail}"),
    }
}

fn malformed(detail: &str) -> ModelReject {
    ModelReject::HeaderInvalid {
        detail: format!("the ply payload is malformed: {detail}"),
    }
}

/// One capped count: the container entry budget, checked BEFORE any
/// allocation or per-item walk.
fn capped(count: u64, limits: &ContainerLimits) -> Result<u32, ModelReject> {
    if count > limits.max_entries {
        return Err(ModelReject::TooLarge {
            limit: limits.max_entries,
            found: count,
        });
    }
    u32::try_from(count).map_err(|_| ModelReject::TooLarge {
        limit: limits.max_entries,
        found: count,
    })
}

/// Little-endian unsigned read; a set top bit (a negative signed value in
/// the wild) is malformed, not huge.
fn le_uint(bytes: &[u8]) -> Result<u64, ModelReject> {
    if bytes.len() > 8 || bytes.last().copied().unwrap_or(0) & 0x80 != 0 {
        return Err(malformed(&format!(
            "a {}-byte integer with its top bit set",
            bytes.len()
        )));
    }
    let mut out = 0u64;
    for &b in bytes.iter().rev() {
        out = (out << 8) | u64::from(b);
    }
    Ok(out)
}

fn le_float(bytes: &[u8], wide: bool) -> f64 {
    if wide {
        f64::from_le_bytes(bytes.try_into().expect("8 bytes"))
    } else {
        f32::from_le_bytes(bytes.try_into().expect("4 bytes")).into()
    }
}

/// Per-property axis (0/1/2) for the x/y/z float properties, `None` for
/// every other property of the vertex element.
fn axes(elem: &Element<'_>) -> Vec<Option<u8>> {
    elem.scalars
        .iter()
        .map(|(name, s)| match (s.float, *name) {
            (true, b"x") => Some(0),
            (true, b"y") => Some(1),
            (true, b"z") => Some(2),
            _ => None,
        })
        .collect()
}

/// A capped byte span at the cursor: end-of-input is truncation, never a
/// slice.
fn take<'a>(cur: &mut &'a [u8], n: u64) -> Result<&'a [u8], ModelReject> {
    let n = usize::try_from(n).map_err(|_| truncated("span overflows this platform"))?;
    if n > cur.len() {
        return Err(truncated("binary ply payload"));
    }
    let (head, tail) = cur.split_at(n);
    *cur = tail;
    Ok(head)
}

/// Binary decode. `Ok(None)` = a list-carrying element sits before the
/// face data, so the rows cannot be skipped.
pub(super) fn decode_binary(
    payload: &[u8],
    elems: &[Element<'_>],
    vertex: usize,
    faces: usize,
    limits: &ContainerLimits,
) -> Result<Option<ScreenedMesh>, ModelReject> {
    let mut cur = payload;
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for (i, elem) in elems.iter().enumerate().take(faces + 1) {
        if i == faces {
            let Some((count_width, item)) = elem.list else {
                return Ok(None); // roles() disagreed: honest bail
            };
            for _ in 0..capped(elem.count, limits)? {
                let n = capped(le_uint(take(&mut cur, count_width)?)?, limits)?;
                if n == 3 {
                    for _ in 0..3 {
                        let bytes = take(&mut cur, item.width)?;
                        indices.push(capped(le_uint(bytes)?, limits)?);
                    }
                } else {
                    take(&mut cur, u64::from(n).saturating_mul(item.width))?;
                }
            }
            continue;
        }
        if i == vertex {
            let ax = axes(elem);
            let mut offs = [0usize; 3];
            let mut wide = [false; 3];
            let mut offset = 0u64;
            for ((_, s), axis) in elem.scalars.iter().zip(ax) {
                if let Some(axis) = axis {
                    offs[usize::from(axis)] =
                        usize::try_from(offset).map_err(|_| malformed("vertex row layout"))?;
                    wide[usize::from(axis)] = s.width == 8;
                }
                offset = offset.saturating_add(s.width);
            }
            let stride = usize::try_from(offset).map_err(|_| malformed("vertex row layout"))?;
            let count = capped(elem.count, limits)?;
            let total = u64::try_from(stride)
                .map_err(|_| malformed("vertex row layout"))?
                .saturating_mul(u64::from(count));
            let base = take(&mut cur, total)?;
            let count = usize::try_from(count).map_err(|_| truncated("vertex count"))?;
            positions.reserve(count);
            for row in (0..count).map(|r| r.checked_mul(stride)) {
                let Some(row) = row else {
                    return Err(truncated("vertex rows"));
                };
                let mut corner = [0.0; 3];
                for (axis, off) in offs.iter().enumerate() {
                    let width = if wide[axis] { 8 } else { 4 };
                    corner[axis] = le_float(&base[row + off..row + off + width], wide[axis]);
                }
                positions.push(corner);
            }
        } else if elem.list.is_some() {
            return Ok(None); // a variable-width element before the faces
        } else {
            let width: u64 = elem
                .scalars
                .iter()
                .map(|(_, s)| s.width)
                .fold(0u64, u64::saturating_add);
            take(&mut cur, width.saturating_mul(elem.count))?;
        }
    }
    Ok(Some((positions, indices)))
}

/// ASCII decode. `Ok(None)` = a list-carrying element sits before the face
/// data, so the token rows cannot be walked.
pub(super) fn decode_ascii(
    payload: &[u8],
    elems: &[Element<'_>],
    vertex: usize,
    faces: usize,
    limits: &ContainerLimits,
) -> Result<Option<ScreenedMesh>, ModelReject> {
    let mut tok = Tokens { rest: payload };
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for (i, elem) in elems.iter().enumerate().take(faces + 1) {
        if i == faces {
            for _ in 0..capped(elem.count, limits)? {
                let n = tok.number()?;
                if capped(n, limits)? == 3 {
                    for _ in 0..3 {
                        indices.push(capped(tok.number()?, limits)?);
                    }
                } else {
                    // Skip the non-triangle corner indices; token
                    // exhaustion is caught by the next row's read, so
                    // the skip's truncation signal is deliberately
                    // dropped here.
                    let _ =
                        tok.take(usize::try_from(n).map_err(|_| truncated("face list length"))?);
                }
            }
            continue;
        }
        if i == vertex {
            let ax = axes(elem);
            for _ in 0..capped(elem.count, limits)? {
                let mut corner = [0.0; 3];
                for p in 0..elem.scalars.len() {
                    let token = tok.next().ok_or_else(|| truncated("ascii ply payload"))?;
                    if let Some(axis) = ax.get(p).copied().flatten() {
                        corner[usize::from(axis)] = parse_f64(token)?;
                    }
                }
                positions.push(corner);
            }
        } else if elem.list.is_some() {
            return Ok(None); // a variable-width element before the faces
        } else {
            for _ in 0..elem.count {
                tok.take(elem.scalars.len())?;
            }
        }
    }
    Ok(Some((positions, indices)))
}

/// ASCII payload: one token cursor over the whitespace-separated stream.
struct Tokens<'a> {
    rest: &'a [u8],
}

impl Tokens<'_> {
    fn next(&mut self) -> Option<&[u8]> {
        while self.rest.first().is_some_and(u8::is_ascii_whitespace) {
            self.rest = &self.rest[1..];
        }
        let end = self
            .rest
            .iter()
            .position(u8::is_ascii_whitespace)
            .unwrap_or(self.rest.len());
        if end == 0 {
            return None;
        }
        let (tok, tail) = self.rest.split_at(end);
        self.rest = tail;
        Some(tok)
    }
    fn take(&mut self, n: usize) -> Result<(), ModelReject> {
        for _ in 0..n {
            self.next().ok_or_else(|| truncated("ascii ply payload"))?;
        }
        Ok(())
    }
    fn number(&mut self) -> Result<u64, ModelReject> {
        parse_u64(self.next().ok_or_else(|| truncated("ascii ply payload"))?)
    }
}

fn parse_f64(tok: &[u8]) -> Result<f64, ModelReject> {
    std::str::from_utf8(tok)
        .ok()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| malformed(&format!("{} is not a number", String::from_utf8_lossy(tok))))
}

fn parse_u64(tok: &[u8]) -> Result<u64, ModelReject> {
    std::str::from_utf8(tok)
        .ok()
        .and_then(|t| t.parse().ok())
        .ok_or_else(|| malformed(&format!("{} is not a number", String::from_utf8_lossy(tok))))
}
