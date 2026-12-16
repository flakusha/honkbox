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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::model_row_for_extension;

    /// The registry's static `ply` row (its budgets feed the gate).
    fn row() -> &'static FormatInfo {
        model_row_for_extension("ply").expect("ply is a registered format")
    }

    /// The exact reject message of a failing validation, or a panic.
    fn detail(result: Result<Option<u32>, ModelReject>) -> String {
        match result {
            Err(reject) => reject.detail(),
            Ok(version) => panic!("expected a reject, got Ok({version:?})"),
        }
    }

    #[test]
    fn valid_ascii_ply_is_accepted_without_a_size_crosscheck() {
        let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1.0\n";
        assert_eq!(validate_ply(bytes, row()), Ok(Some(1)));
    }

    #[test]
    fn crlf_headers_are_tolerated() {
        let bytes = b"ply\r\nformat ascii 1.0\r\nelement vertex 1\r\nproperty float x\r\n\
end_header\r\n1.0\r\n";
        assert_eq!(validate_ply(bytes, row()), Ok(Some(1)));
    }

    #[test]
    fn header_that_never_completes_is_truncated() {
        let err = validate_ply(b"ply\nformat ascii 1.0\n", row())
            .expect_err("no end_header within the bytes");
        assert_eq!(err.code(), "model_truncated");
        assert!(
            err.detail().contains("never completes (no end_header"),
            "{err}"
        );
    }

    #[test]
    fn header_past_the_bound_is_rejected_on_the_bound() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"ply\nformat ascii 1.0\n");
        // Past 64 KiB, no end_header anywhere.
        bytes.resize(PLY_HEADER_MAX + 1, b'x');
        let err = validate_ply(&bytes, row()).expect_err("header exceeds the bound");
        assert_eq!(err.code(), "model_header_invalid");
        assert!(
            err.detail()
                .contains(&format!("exceeds the {} KiB bound", PLY_HEADER_MAX / 1024)),
            "{err}"
        );
    }

    #[test]
    fn malformed_format_line_is_named() {
        let bytes = b"ply\nformat ascii\nend_header\n";
        let err = validate_ply(bytes, row()).expect_err("format line has two tokens");
        assert_eq!(err.code(), "model_header_invalid");
        assert!(err.detail().contains("malformed ply format line"), "{err}");
    }

    #[test]
    fn duplicate_format_line_is_malformed() {
        let bytes = b"ply\nformat ascii 1.0\nformat ascii 1.0\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("second format line")
                .detail()
                .contains("malformed ply format line"),
        );
    }

    #[test]
    fn wrong_format_version_is_named() {
        let bytes = b"ply\nformat ascii 2.0\nelement vertex 1\nproperty float x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("version 2.0")
                .detail()
                .contains("unsupported ply format version 2.0"),
        );
    }

    #[test]
    fn big_endian_ply_is_refused_by_name() {
        let bytes =
            b"ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty float x\nend_header\n";
        let err = validate_ply(bytes, row()).expect_err("big endian refused");
        assert!(
            err.detail()
                .contains("binary_big_endian ply is not accepted"),
            "{err}"
        );
    }

    #[test]
    fn unknown_encoding_is_named() {
        let bytes = b"ply\nformat compressed 1.0\nelement vertex 1\nproperty float x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("unknown encoding")
                .detail()
                .contains("unknown ply encoding compressed"),
        );
    }

    #[test]
    fn malformed_element_line_is_named() {
        let bytes = b"ply\nformat ascii 1.0\nelement vertex\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("element line has two tokens")
                .detail()
                .contains("malformed ply element line"),
        );
    }

    #[test]
    fn malformed_element_count_is_named() {
        let bytes = b"ply\nformat ascii 1.0\nelement vertex abc\nproperty float x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("count is not a number")
                .detail()
                .contains("element vertex declares a malformed count"),
        );
    }

    #[test]
    fn declared_count_over_the_budget_is_too_large() {
        let bytes =
            b"ply\nformat ascii 1.0\nelement vertex 16777217\nproperty float x\nend_header\n";
        assert_eq!(
            validate_ply(bytes, row()),
            Err(ModelReject::TooLarge {
                limit: 16_777_216,
                found: 16_777_217,
            })
        );
    }

    #[test]
    fn more_than_the_element_bound_is_rejected() {
        let mut bytes = Vec::from(&b"ply\nformat ascii 1.0\n"[..]);
        for index in 0..=PLY_MAX_ELEMENTS {
            bytes.extend_from_slice(format!("element e{index} 1\n").as_bytes());
        }
        bytes.extend_from_slice(b"property float x\nend_header\n");
        let err = validate_ply(&bytes, row()).expect_err("1025 elements exceed the bound");
        assert!(
            err.detail()
                .contains(&format!("more than {PLY_MAX_ELEMENTS} elements"))
        );
    }

    #[test]
    fn property_before_any_element_is_rejected() {
        let bytes = b"ply\nformat ascii 1.0\nproperty float x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("property precedes element")
                .detail()
                .contains("a ply property precedes any element"),
        );
    }

    #[test]
    fn unknown_property_type_is_named() {
        let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty floatx x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("unknown type")
                .detail()
                .contains("unknown ply property type floatx"),
        );
    }

    #[test]
    fn malformed_property_line_is_named() {
        let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("property has two tokens")
                .detail()
                .contains("malformed ply property line"),
        );
    }

    #[test]
    fn malformed_list_property_line_is_named() {
        let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty list uchar\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("list line misses types")
                .detail()
                .contains("malformed ply list property line"),
        );
    }

    #[test]
    fn unknown_list_count_type_is_named() {
        let bytes =
            b"ply\nformat ascii 1.0\nelement vertex 1\nproperty list intx int v\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("unknown count type")
                .detail()
                .contains("unknown ply list count type intx"),
        );
    }

    #[test]
    fn unknown_directive_is_named() {
        let bytes =
            b"ply\nformat ascii 1.0\nbogus thing\nelement vertex 1\nproperty float x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("unknown directive")
                .detail()
                .contains("unrecognized ply header directive bogus"),
        );
    }

    #[test]
    fn missing_format_line_is_named() {
        let bytes = b"ply\nelement vertex 1\nproperty float x\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("no format line")
                .detail()
                .contains("the ply header lacks a format line"),
        );
    }

    #[test]
    fn zero_elements_are_rejected() {
        let bytes = b"ply\nformat ascii 1.0\nend_header\n";
        assert!(
            validate_ply(bytes, row())
                .expect_err("no elements")
                .detail()
                .contains("the ply declares no elements"),
        );
    }

    #[test]
    fn comment_and_obj_info_lines_are_skipped() {
        let bytes = b"ply\ncomment hello\nformat ascii 1.0\nobj_info note\n\
element vertex 1\nproperty float x\nend_header\n1.0\n";
        assert_eq!(validate_ply(bytes, row()), Ok(Some(1)));
    }

    #[test]
    fn binary_payload_shorter_than_declared_is_truncated() {
        let header = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n\
property float x\nend_header\n";
        let mut bytes = Vec::from(&header[..]);
        bytes.extend_from_slice(&[0u8; 3]);
        let err = validate_ply(&bytes, row()).expect_err("3 of 4 declared bytes");
        assert_eq!(err.code(), "model_truncated");
        assert!(
            err.detail()
                .contains("declares 4 payload bytes but only 3 follow the header"),
            "{err}"
        );
    }

    #[test]
    fn binary_payload_longer_than_declared_is_header_invalid() {
        let header = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n\
property float x\nend_header\n";
        let mut bytes = Vec::from(&header[..]);
        bytes.extend_from_slice(&[0u8; 5]);
        let err = validate_ply(&bytes, row()).expect_err("5 of 4 declared bytes");
        assert_eq!(err.code(), "model_header_invalid");
        assert!(
            err.detail()
                .contains("declares 4 payload bytes but 5 follow the header"),
            "{err}"
        );
    }

    #[test]
    fn exact_binary_payload_is_accepted() {
        let header = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n\
property float x\nend_header\n";
        let mut bytes = Vec::from(&header[..]);
        bytes.extend_from_slice(&[0u8; 4]);
        assert_eq!(validate_ply(&bytes, row()), Ok(Some(1)));
    }

    #[test]
    fn variable_width_rows_enforce_the_minimum_declared_bytes() {
        // `property list uchar float v`: min width is the 1-byte count
        // field; 2 rows therefore need at least 2 payload bytes.
        let header = b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n\
property list uchar float v\nend_header\n";
        let mut bytes = Vec::from(&header[..]);
        bytes.push(0u8);
        let err = validate_ply(&bytes, row()).expect_err("1 of 2 minimum bytes");
        assert_eq!(err.code(), "model_truncated");
        assert!(
            err.detail()
                .contains("needing at least 2 payload bytes but only 1 follow"),
            "{err}"
        );
    }
}
