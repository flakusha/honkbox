//! The PLY header element scan for geometry decoding — the NAMES and types
//! the width-only gate record (`ply.rs::PlyElement`) does not carry, plus
//! the vertex/face role match ([FEAT-geometry-screener-metrics] follow-up).
//!
//! Runs AFTER the gate proved the header grammar, so any surprise here is
//! an honest `None` (a decode attempt, not a second admission verdict).

/// One PLY scalar type: byte width and whether it is floating point.
#[derive(Debug, Clone, Copy)]
pub(super) struct Scalar {
    pub(super) width: u64,
    pub(super) float: bool,
}

/// One header element with its property layout (names included).
pub(super) struct Element<'a> {
    /// Declared element count.
    pub(super) count: u64,
    /// Fixed scalar properties, in declaration order.
    pub(super) scalars: Vec<(&'a [u8], Scalar)>,
    /// A list property: the count-field width and the item scalar.
    pub(super) list: Option<(u64, Scalar)>,
}

pub(super) fn scalar_ty(name: &[u8]) -> Option<Scalar> {
    let (width, float) = match name {
        b"float" | b"float32" => (4, true),
        b"double" | b"float64" => (8, true),
        b"char" | b"int8" | b"uchar" | b"uint8" => (1, false),
        b"short" | b"int16" | b"ushort" | b"uint16" => (2, false),
        b"int" | b"uint" | b"int32" | b"uint32" => (4, false),
        b"int64" | b"uint64" => (8, false),
        _ => return None,
    };
    Some(Scalar { width, float })
}

/// Walk the header once: the payload offset, whether the encoding is
/// ascii, and every element's layout.
pub(super) fn header_layout(bytes: &[u8]) -> Option<(usize, bool, Vec<Element<'_>>)> {
    let mut ascii = None;
    let mut elems: Vec<Element<'_>> = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let end = pos + bytes[pos..].iter().position(|&b| b == b'\n')? + 1;
        let line = strip_cr(&bytes[pos..end - 1]);
        pos = end;
        if line == b"end_header" {
            return Some((pos, ascii?, elems));
        }
        let tokens: Vec<&[u8]> = line
            .split(|&b| b == b' ' || b == b'\t')
            .filter(|t| !t.is_empty())
            .collect();
        match tokens.first().copied()? {
            b"format" => ascii = Some(tokens.get(1).copied()? == b"ascii"),
            b"element" => elems.push(Element {
                count: std::str::from_utf8(tokens.get(2).copied()?)
                    .ok()?
                    .parse()
                    .ok()?,
                scalars: Vec::new(),
                list: None,
            }),
            b"property" => {
                let elem = elems.last_mut()?;
                match tokens.get(1).copied()? {
                    b"list" => {
                        let [_, _, cw, it, _] = tokens.as_slice() else {
                            return None;
                        };
                        elem.list = Some((scalar_ty(cw)?.width, scalar_ty(it)?));
                    }
                    ty if tokens.len() == 3 => {
                        elem.scalars.push((tokens[2], scalar_ty(ty)?));
                    }
                    _ => return None,
                }
            }
            _ => {}
        }
    }
    None
}

fn strip_cr(line: &[u8]) -> &[u8] {
    if line.last() == Some(&b'\r') {
        &line[..line.len() - 1]
    } else {
        line
    }
}

/// The vertex element (x/y/z float scalars, no list) and the face element
/// (one integer-typed list, no scalars), by index. `None` = no decodable
/// mesh layout.
pub(super) fn roles(elems: &[Element<'_>]) -> Option<(usize, usize)> {
    let vertex = elems.iter().position(|e| {
        e.list.is_none()
            && ["x", "y", "z"].iter().all(|axis| {
                e.scalars
                    .iter()
                    .any(|(n, s)| s.float && *n == axis.as_bytes())
            })
    })?;
    let faces = elems.iter().position(|e| {
        matches!(e.list, Some((_, Scalar { float: false, .. }))) && e.scalars.is_empty()
    })?;
    Some((vertex, faces))
}
