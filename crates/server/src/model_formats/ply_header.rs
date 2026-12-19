//! The PLY header grammar: the encoding set, the scalar type table,
//! the element/property declarations, and the linear header parse with
//! its declared-count budgets. The payload walks live in the siblings
//! (`ply` holds the gate, `ply_reader` the decode, `ply_writer` the
//! canonical serializer).

#![allow(dead_code)]

use super::common::{ModelReject, PLY_MAX_ELEMENTS};
use crate::formats::FormatInfo;

/// The PLY encoding declared by the header (big-endian is rejected at
/// parse time, so it never reaches the decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlyEncoding {
    /// Text payload; token-based decode.
    Ascii,
    /// Binary payload, little-endian rows; exact size crosscheck applies.
    BinaryLittleEndian,
}

/// One PLY scalar type: machine interpretation plus byte width. Both
/// spellings (`char`, `int8`, …) parse to the same variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlyType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Float32,
    Float64,
}

impl PlyType {
    /// Parse a header type spelling; `None` is an unknown type.
    pub(crate) fn parse(name: &[u8]) -> Option<Self> {
        match name {
            b"char" | b"int8" => Some(Self::Int8),
            b"uchar" | b"uint8" => Some(Self::UInt8),
            b"short" | b"int16" => Some(Self::Int16),
            b"ushort" | b"uint16" => Some(Self::UInt16),
            b"int" | b"int32" => Some(Self::Int32),
            b"uint" | b"uint32" => Some(Self::UInt32),
            b"float" | b"float32" => Some(Self::Float32),
            b"double" | b"float64" => Some(Self::Float64),
            _ => None,
        }
    }

    /// Fixed byte width on disk (little-endian in this gate).
    pub(crate) fn width(self) -> u64 {
        match self {
            Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self, Self::Float32 | Self::Float64)
    }

    pub(crate) fn is_signed(self) -> bool {
        matches!(self, Self::Int8 | Self::Int16 | Self::Int32)
    }

    /// The canonical spelling the writer emits.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Int8 => "int8",
            Self::UInt8 => "uint8",
            Self::Int16 => "int16",
            Self::UInt16 => "uint16",
            Self::Int32 => "int32",
            Self::UInt32 => "uint32",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }
}

/// One declared property: a fixed scalar, or a list whose payload is a
/// count field plus that many items.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlyPropType {
    Scalar(PlyType),
    List { count: PlyType, item: PlyType },
}

/// One declared property, with its header name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlyProperty {
    pub(crate) name: Vec<u8>,
    pub(crate) ty: PlyPropType,
}

/// One PLY element declaration: name, declared count, the properties in
/// order, and the derived row widths the size crosscheck uses.
#[derive(Debug)]
pub(crate) struct PlyElement {
    pub(crate) name: Vec<u8>,
    /// Declared element count.
    pub(crate) count: u64,
    /// Exact per-record payload width in bytes; `None` when a list
    /// property makes the row variable-width.
    pub(crate) fixed_width: Option<u64>,
    /// Minimum per-record payload width (fixed properties plus each
    /// list's count field).
    pub(crate) min_width: u64,
    pub(crate) properties: Vec<PlyProperty>,
}

/// Parse the PLY header grammar: `format` line, `element`/`property`
/// declarations, `comment`/`obj_info` skips, `end_header` terminator.
/// Unknown directives are REJECTED (naming the directive): the gate is a
/// structural allowlist, not a best-effort reader.
#[allow(clippy::too_many_lines)] // one linear header pass: grammar, budgets, counts
pub(crate) fn parse_ply_header(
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
                    name: tokens[1].to_vec(),
                    count,
                    fixed_width: Some(0),
                    min_width: 0,
                    properties: Vec::new(),
                });
            }
            b"property" => {
                let Some(element) = elements.last_mut() else {
                    return Err(ModelReject::HeaderInvalid {
                        detail: "a ply property precedes any element".to_owned(),
                    });
                };
                let ty = match tokens.get(1).copied() {
                    // `property list <count_type> <item_type> <name>`: the
                    // row becomes variable-width; its MINIMUM carries the
                    // count field's width.
                    Some(b"list") => {
                        let [_prop, _list, count_type, item_type, _name] = tokens.as_slice() else {
                            return Err(ModelReject::HeaderInvalid {
                                detail: "malformed ply list property line".to_owned(),
                            });
                        };
                        let count = PlyType::parse(count_type).ok_or_else(|| {
                            ModelReject::HeaderInvalid {
                                detail: format!(
                                    "unknown ply list count type {}",
                                    String::from_utf8_lossy(count_type)
                                ),
                            }
                        })?;
                        let item = PlyType::parse(item_type).ok_or_else(|| {
                            ModelReject::HeaderInvalid {
                                detail: format!(
                                    "unknown ply property type {}",
                                    String::from_utf8_lossy(item_type)
                                ),
                            }
                        })?;
                        if count.is_float() {
                            return Err(ModelReject::HeaderInvalid {
                                detail: format!(
                                    "ply list count type {} is not an integer",
                                    count.name()
                                ),
                            });
                        }
                        element.fixed_width = None;
                        element.min_width = element.min_width.saturating_add(count.width());
                        PlyPropType::List { count, item }
                    }
                    // `property <type> <name>`: a fixed-width scalar.
                    Some(type_name) if tokens.len() == 3 => {
                        let scalar = PlyType::parse(type_name).ok_or_else(|| {
                            ModelReject::HeaderInvalid {
                                detail: format!(
                                    "unknown ply property type {}",
                                    String::from_utf8_lossy(type_name)
                                ),
                            }
                        })?;
                        if let Some(fixed) = element.fixed_width {
                            element.fixed_width = Some(fixed.saturating_add(scalar.width()));
                        }
                        element.min_width = element.min_width.saturating_add(scalar.width());
                        PlyPropType::Scalar(scalar)
                    }
                    _ => {
                        return Err(ModelReject::HeaderInvalid {
                            detail: "malformed ply property line".to_owned(),
                        });
                    }
                };
                // Property name is the LAST token (list lines carry five,
                // scalar lines three; the grammar above shape-checked).
                element.properties.push(PlyProperty {
                    name: (*tokens.last().expect("grammar checked")).to_vec(),
                    ty,
                });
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
