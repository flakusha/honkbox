//! The PLY gate: a pure-byte header parse — `format` line, element/property
//! grammar, declared-count budgets, and (for binary payloads) the
//! declared-vs-present size crosscheck.

use crate::formats::FormatInfo;

use super::common::{ModelReject, PLY_HEADER_MAX, PLY_MAX_ELEMENTS};

/// The PLY encoding declared by the header (big-endian is rejected at
/// parse time, so it never reaches the size checks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyEncoding {
    /// Text payload; no size crosscheck is derivable.
    Ascii,
    /// Binary payload, little-endian rows; size crosscheck applies.
    BinaryLittleEndian,
}

/// One PLY element declaration (header only — no payload is parsed).
#[derive(Debug)]
struct PlyElement {
    /// Declared element count.
    count: u64,
    /// Exact per-record payload width in bytes; `None` when a list
    /// property makes the row variable-width.
    fixed_width: Option<u64>,
    /// Minimum per-record payload width (fixed properties plus each
    /// list's count field).
    min_width: u64,
}

/// The PLY gate: header grammar, declared-count budgets, and (for binary
/// payloads) the declared-vs-present size crosscheck.
pub(super) fn validate_ply(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<Option<u32>, ModelReject> {
    let header_end = ply_header_end(bytes)?;
    let (encoding, elements) = parse_ply_header(&bytes[..header_end], row)?;

    // Declared sizes vs file size — exact where the header pins the row
    // width, minimum-only when list properties make rows variable, and
    // (honestly) absent for ASCII, whose payload length is not derivable
    // from the header.
    if encoding == PlyEncoding::BinaryLittleEndian {
        let mut exact = Some(0u64);
        let mut min = 0u64;
        for element in &elements {
            let count = element.count;
            if let Some(width) = element.fixed_width {
                exact = exact.map(|e| e.saturating_add(width.saturating_mul(count)));
                min = min.saturating_add(width.saturating_mul(count));
            } else {
                exact = None;
                min = min.saturating_add(element.min_width.saturating_mul(count));
            }
        }
        let present = u64::try_from(bytes.len() - header_end).unwrap_or(u64::MAX);
        if let Some(expected) = exact {
            if present < expected {
                return Err(ModelReject::Truncated {
                    detail: format!(
                        "the ply declares {expected} payload bytes but only {present} follow the header"
                    ),
                });
            }
            if present > expected {
                return Err(ModelReject::HeaderInvalid {
                    detail: format!(
                        "the ply declares {expected} payload bytes but {present} follow the header"
                    ),
                });
            }
        } else if present < min {
            return Err(ModelReject::Truncated {
                detail: format!(
                    "the ply declares elements needing at least {min} payload bytes but only {present} follow the header"
                ),
            });
        }
    }
    Ok(Some(1))
}

/// Find the end of the PLY header (the `end_header` line). A header that
/// runs past [`PLY_HEADER_MAX`] is a bound rejection; a file that ends
/// before the header completes is truncated.
fn ply_header_end(bytes: &[u8]) -> Result<usize, ModelReject> {
    if bytes.len() > PLY_HEADER_MAX {
        // Only the header prefix is examined; a file larger than the bound
        // whose first 64 KiB hold no `end_header` is rejected on the bound.
        if let Some(end) = ply_header_end_within(&bytes[..PLY_HEADER_MAX]) {
            return Ok(end);
        }
        return Err(ModelReject::HeaderInvalid {
            detail: format!(
                "the ply header exceeds the {} KiB bound",
                PLY_HEADER_MAX / 1024
            ),
        });
    }
    ply_header_end_within(bytes).ok_or_else(|| ModelReject::Truncated {
        detail: "the ply header never completes (no end_header within the bytes present)"
            .to_owned(),
    })
}

/// Line-scan for `end_header` within `bytes`; returns the offset just
/// past the terminating newline (CRLF tolerated).
fn ply_header_end_within(bytes: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let end = pos + bytes[pos..].iter().position(|&b| b == b'\n')? + 1;
        let mut line_end = end - 1; // drop the LF
        if line_end > pos && bytes[line_end - 1] == b'\r' {
            line_end -= 1; // drop the CR of a CRLF
        }
        if &bytes[pos..line_end] == b"end_header" {
            return Some(end);
        }
        pos = end;
    }
    None
}

/// Parse the PLY header grammar: `format` line, `element`/`property`
/// declarations, `comment`/`obj_info` skips, `end_header` terminator.
/// Unknown directives are REJECTED (naming the directive): the gate is a
/// structural allowlist, not a best-effort reader.
#[allow(clippy::too_many_lines)] // one linear header pass: grammar, budgets, counts
fn parse_ply_header(
    header: &[u8],
    row: &'static FormatInfo,
) -> Result<(PlyEncoding, Vec<PlyElement>), ModelReject> {
    let mut encoding: Option<PlyEncoding> = None;
    let mut elements: Vec<PlyElement> = Vec::new();
    let mut declared_total: u64 = 0;
    let mut seen_end_header = false;

    for line in header.split(|&b| b == b'\n') {
        let line = strip_cr(line);
        if line.is_empty() {
            continue;
        }
        if line == b"end_header" {
            seen_end_header = true;
            break;
        }
        // Tokens separate on spaces AND tabs (both are legal PLY header
        // whitespace; a tab-separated header must not over-reject).
        let tokens: Vec<&[u8]> = line
            .split(|&b| b == b' ' || b == b'\t')
            .filter(|t| !t.is_empty())
            .collect();
        match tokens[0] {
            b"ply" if elements.is_empty() && encoding.is_none() && tokens.len() == 1 => {}
            b"format" => {
                if encoding.is_some() || tokens.len() != 3 {
                    return Err(ModelReject::HeaderInvalid {
                        detail: "malformed ply format line".to_owned(),
                    });
                }
                if tokens[2] != b"1.0" {
                    return Err(ModelReject::HeaderInvalid {
                        detail: format!(
                            "unsupported ply format version {}",
                            String::from_utf8_lossy(tokens[2])
                        ),
                    });
                }
                encoding = Some(match tokens[1] {
                    b"ascii" => PlyEncoding::Ascii,
                    b"binary_little_endian" => PlyEncoding::BinaryLittleEndian,
                    b"binary_big_endian" => {
                        return Err(ModelReject::HeaderInvalid {
                            detail: "binary_big_endian ply is not accepted (only ascii and \
                                     binary_little_endian)"
                                .to_owned(),
                        });
                    }
                    other => {
                        return Err(ModelReject::HeaderInvalid {
                            detail: format!(
                                "unknown ply encoding {}",
                                String::from_utf8_lossy(other)
                            ),
                        });
                    }
                });
            }
            b"element" => {
                if tokens.len() != 3 {
                    return Err(ModelReject::HeaderInvalid {
                        detail: "malformed ply element line".to_owned(),
                    });
                }
                let count = std::str::from_utf8(tokens[2])
                    .ok()
                    .and_then(|c| c.parse::<u64>().ok())
                    .ok_or_else(|| ModelReject::HeaderInvalid {
                        detail: format!(
                            "element {} declares a malformed count",
                            String::from_utf8_lossy(tokens[1])
                        ),
                    })?;
                declared_total = declared_total.saturating_add(count);
                if let Some(limit) = row.budget.entries
                    && declared_total > limit
                {
                    return Err(ModelReject::TooLarge {
                        limit,
                        found: declared_total,
                    });
                }
                if elements.len() >= PLY_MAX_ELEMENTS {
                    return Err(ModelReject::HeaderInvalid {
                        detail: format!("the ply declares more than {PLY_MAX_ELEMENTS} elements"),
                    });
                }
                elements.push(PlyElement {
                    count,
                    fixed_width: Some(0),
                    min_width: 0,
                });
            }
            b"property" => {
                let Some(element) = elements.last_mut() else {
                    return Err(ModelReject::HeaderInvalid {
                        detail: "a ply property precedes any element".to_owned(),
                    });
                };
                match tokens.get(1).copied() {
                    // `property list <count_type> <item_type> <name>`: the
                    // row becomes variable-width; its MINIMUM carries the
                    // count field's width.
                    Some(b"list") => {
                        let [_prop, _list, count_type, _item_type, _name] = tokens.as_slice()
                        else {
                            return Err(ModelReject::HeaderInvalid {
                                detail: "malformed ply list property line".to_owned(),
                            });
                        };
                        let count_width = ply_scalar_width(count_type).ok_or_else(|| {
                            ModelReject::HeaderInvalid {
                                detail: format!(
                                    "unknown ply list count type {}",
                                    String::from_utf8_lossy(count_type)
                                ),
                            }
                        })?;
                        element.fixed_width = None;
                        element.min_width = element.min_width.saturating_add(count_width);
                    }
                    // `property <type> <name>`: a fixed-width scalar.
                    Some(type_name) if tokens.len() == 3 => {
                        let width = ply_scalar_width(type_name).ok_or_else(|| {
                            ModelReject::HeaderInvalid {
                                detail: format!(
                                    "unknown ply property type {}",
                                    String::from_utf8_lossy(type_name)
                                ),
                            }
                        })?;
                        if let Some(fixed) = element.fixed_width {
                            element.fixed_width = Some(fixed.saturating_add(width));
                        }
                        element.min_width = element.min_width.saturating_add(width);
                    }
                    _ => {
                        return Err(ModelReject::HeaderInvalid {
                            detail: "malformed ply property line".to_owned(),
                        });
                    }
                }
            }
            b"comment" | b"obj_info" => {}
            other => {
                return Err(ModelReject::HeaderInvalid {
                    detail: format!(
                        "unrecognized ply header directive {}",
                        String::from_utf8_lossy(other)
                    ),
                });
            }
        }
    }

    if !seen_end_header {
        return Err(ModelReject::HeaderInvalid {
            detail: "the ply header lacks an end_header line".to_owned(),
        });
    }
    let Some(encoding) = encoding else {
        return Err(ModelReject::HeaderInvalid {
            detail: "the ply header lacks a format line".to_owned(),
        });
    };
    if elements.is_empty() {
        return Err(ModelReject::HeaderInvalid {
            detail: "the ply declares no elements".to_owned(),
        });
    }
    Ok((encoding, elements))
}

/// Strip a trailing CR (CRLF headers are in the wild).
fn strip_cr(line: &[u8]) -> &[u8] {
    match line {
        [rest @ .., b'\r'] => rest,
        _ => line,
    }
}

/// PLY scalar type widths (the spec's fixed-width scalar set; list count
/// types come from the same table).
fn ply_scalar_width(name: &[u8]) -> Option<u64> {
    match name {
        b"char" | b"int8" | b"uchar" | b"uint8" => Some(1),
        b"short" | b"int16" | b"ushort" | b"uint16" => Some(2),
        b"int" | b"uint" | b"int32" | b"uint32" | b"float" | b"float32" => Some(4),
        b"double" | b"float64" => Some(8),
        _ => None,
    }
}
