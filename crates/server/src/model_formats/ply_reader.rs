//! The bounded PLY payload decode: element/list payloads are walked with
//! every width checked against the bytes (or tokens) present BEFORE any
//! row is allocated — a truncated record, an over-declared list length,
//! or a malformed ASCII value is a named [`ModelReject`], never a panic
//! and never an allocation past the header-declared sizes.

#![allow(dead_code)]

use super::common::ModelReject;
use super::ply_header::{PlyElement, PlyEncoding, PlyPropType, PlyType};

/// One decoded PLY value (the scalar set widened to its lossless host).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PlyValue {
    Int(i64),
    UInt(u64),
    Float(f64),
}

/// The decoded rows of one element, plus the schema they belong to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlyElementData {
    pub(crate) name: Vec<u8>,
    /// The declared properties, in header order. A list property's row
    /// slot holds the count followed by that many items.
    pub(crate) properties: Vec<super::ply_header::PlyProperty>,
    pub(crate) rows: Vec<Vec<PlyValue>>,
}

/// The decoded payload of a PLY file.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlyData {
    pub(crate) encoding: PlyEncoding,
    pub(crate) elements: Vec<PlyElementData>,
}

/// Decode the payload after `header_end` against the parsed header.
/// Binary rows are read little-endian; ASCII rows are whitespace-token
/// streams. Every width/length is bounds-checked before allocation.
pub(crate) fn decode_ply(
    bytes: &[u8],
    header_end: usize,
    encoding: PlyEncoding,
    elements: &[PlyElement],
) -> Result<PlyData, ModelReject> {
    match encoding {
        PlyEncoding::BinaryLittleEndian => decode_binary(&bytes[header_end..], elements),
        PlyEncoding::Ascii => decode_ascii(&bytes[header_end..], elements),
    }
}

/// Binary little-endian walk. Per element, the minimum declared bytes
/// are checked against what remains BEFORE the row vector is allocated.
fn decode_binary(payload: &[u8], elements: &[PlyElement]) -> Result<PlyData, ModelReject> {
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(elements.len());
    for element in elements {
        let min = element.min_width.saturating_mul(element.count);
        let remaining = payload.len() - cursor;
        if u64::try_from(remaining).unwrap_or(u64::MAX) < min {
            return Err(ModelReject::Truncated {
                detail: format!(
                    "the ply element {} needs at least {min} payload bytes but only \
                     {remaining} remain",
                    String::from_utf8_lossy(&element.name)
                ),
            });
        }
        let count = usize::try_from(element.count).map_err(|_| ModelReject::TooLarge {
            limit: u64::from(u32::MAX),
            found: element.count,
        })?;
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = Vec::with_capacity(element.properties.len());
            for property in &element.properties {
                match &property.ty {
                    PlyPropType::Scalar(ty) => row.push(read_scalar(payload, &mut cursor, *ty)?),
                    PlyPropType::List { count: ct, item } => {
                        let n = read_list_count(payload, &mut cursor, *ct)?;
                        // Bounds BEFORE allocation: each item occupies at
                        // least its on-disk width, so a count whose bytes
                        // cannot fit is an over-declared list.
                        let need = n.saturating_mul(item.width());
                        let remaining = u64::try_from(payload.len() - cursor).unwrap_or(u64::MAX);
                        if remaining < need {
                            return Err(ModelReject::TooLarge {
                                limit: remaining,
                                found: need,
                            });
                        }
                        row.push(PlyValue::UInt(n));
                        for _ in 0..n {
                            row.push(read_scalar(payload, &mut cursor, *item)?);
                        }
                    }
                }
            }
            rows.push(row);
        }
        out.push(PlyElementData {
            name: element.name.clone(),
            properties: element.properties.clone(),
            rows,
        });
    }
    Ok(PlyData {
        encoding: PlyEncoding::BinaryLittleEndian,
        elements: out,
    })
}

/// ASCII walk over a whitespace-token cursor. Every ASCII token spans at
/// least one byte, so remaining-token counts bound every list length.
fn decode_ascii(payload: &[u8], elements: &[PlyElement]) -> Result<PlyData, ModelReject> {
    let tokens: Vec<&[u8]> = payload
        .split(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        .filter(|t| !t.is_empty())
        .collect();
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(elements.len());
    for element in elements {
        let count = usize::try_from(element.count).map_err(|_| ModelReject::TooLarge {
            limit: u64::from(u32::MAX),
            found: element.count,
        })?;
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = Vec::with_capacity(element.properties.len());
            for property in &element.properties {
                match &property.ty {
                    PlyPropType::Scalar(ty) => {
                        row.push(read_ascii_scalar(
                            &tokens,
                            &mut cursor,
                            *ty,
                            &property.name,
                        )?);
                    }
                    PlyPropType::List { item, .. } => {
                        let n = read_ascii_count(&tokens, &mut cursor, &property.name)?;
                        let remaining = u64::try_from(tokens.len() - cursor).unwrap_or(u64::MAX);
                        // The count token itself is consumed; each of the
                        // n item tokens needs at least one token slot.
                        if remaining < n {
                            return Err(ModelReject::TooLarge {
                                limit: remaining,
                                found: n,
                            });
                        }
                        row.push(PlyValue::UInt(n));
                        for _ in 0..n {
                            row.push(read_ascii_scalar(
                                &tokens,
                                &mut cursor,
                                *item,
                                &property.name,
                            )?);
                        }
                    }
                }
            }
            rows.push(row);
        }
        out.push(PlyElementData {
            name: element.name.clone(),
            properties: element.properties.clone(),
            rows,
        });
    }
    if cursor != tokens.len() {
        return Err(ModelReject::HeaderInvalid {
            detail: format!(
                "the ascii ply payload holds {} token(s) beyond the declared elements",
                tokens.len() - cursor
            ),
        });
    }
    Ok(PlyData {
        encoding: PlyEncoding::Ascii,
        elements: out,
    })
}

fn next_token<'a>(
    tokens: &[&'a [u8]],
    cursor: &mut usize,
    what: &str,
) -> Result<&'a [u8], ModelReject> {
    tokens
        .get(*cursor)
        .copied()
        .ok_or_else(|| ModelReject::Truncated {
            detail: format!("the ascii ply payload ends before the next {what}"),
        })
        .inspect(|_| *cursor += 1)
}

fn read_ascii_scalar(
    tokens: &[&[u8]],
    cursor: &mut usize,
    ty: PlyType,
    name: &[u8],
) -> Result<PlyValue, ModelReject> {
    let token = next_token(tokens, cursor, "value")?;
    let value = if ty.is_float() {
        std::str::from_utf8(token)
            .ok()
            .and_then(|t| t.parse::<f64>().ok())
            .map(PlyValue::Float)
    } else if ty.is_signed() {
        std::str::from_utf8(token)
            .ok()
            .and_then(|t| t.parse::<i64>().ok())
            .map(PlyValue::Int)
    } else {
        std::str::from_utf8(token)
            .ok()
            .and_then(|t| t.parse::<u64>().ok())
            .map(PlyValue::UInt)
    };
    value.ok_or_else(|| ModelReject::HeaderInvalid {
        detail: format!(
            "the ascii ply property {} holds a malformed {} value {}",
            String::from_utf8_lossy(name),
            ty.name(),
            String::from_utf8_lossy(token)
        ),
    })
}

fn read_ascii_count(tokens: &[&[u8]], cursor: &mut usize, name: &[u8]) -> Result<u64, ModelReject> {
    let token = next_token(tokens, cursor, "list count")?;
    let text = std::str::from_utf8(token)
        .ok()
        .and_then(|t| t.parse::<u64>().ok());
    // A signed count spelling cannot be negative; u64 parse fails first.
    text.ok_or_else(|| ModelReject::HeaderInvalid {
        detail: format!(
            "the ascii ply property {} holds a malformed list count {}",
            String::from_utf8_lossy(name),
            String::from_utf8_lossy(token)
        ),
    })
}

/// Read one scalar at `cursor`, advancing it; EOF is a named truncation.
fn read_scalar(payload: &[u8], cursor: &mut usize, ty: PlyType) -> Result<PlyValue, ModelReject> {
    let width = usize::try_from(ty.width()).expect("scalar widths fit usize");
    let end = cursor
        .checked_add(width)
        .ok_or_else(|| ModelReject::Truncated {
            detail: "the ply payload ends mid-record".to_owned(),
        })?;
    if end > payload.len() {
        return Err(ModelReject::Truncated {
            detail: "the ply payload ends mid-record".to_owned(),
        });
    }
    let raw = &payload[*cursor..end];
    *cursor = end;
    let value = match ty {
        PlyType::Float32 => PlyValue::Float(f64::from(f32::from_le_bytes(
            raw.try_into().expect("width checked"),
        ))),
        PlyType::Float64 => {
            PlyValue::Float(f64::from_le_bytes(raw.try_into().expect("width checked")))
        }
        ty if ty.is_float() => unreachable!("float arms above"),
        ty => {
            let mut wide = [0u8; 8];
            wide[..width].copy_from_slice(raw);
            let magnitude = u64::from_le_bytes(wide);
            if ty.is_signed() {
                // Sign-extend from the on-disk width.
                let shift = u32::try_from(64 - 8 * width).expect("widths below 64");
                PlyValue::Int((i64::from_le_bytes(wide) << shift) >> shift)
            } else {
                PlyValue::UInt(magnitude)
            }
        }
    };
    Ok(value)
}

/// Read a list count field; a negative count is a named invalid.
fn read_list_count(payload: &[u8], cursor: &mut usize, ty: PlyType) -> Result<u64, ModelReject> {
    if ty.is_signed() {
        match read_scalar(payload, cursor, ty)? {
            PlyValue::Int(n) if n >= 0 => Ok(u64::try_from(n).expect("non-negative i64")),
            PlyValue::Int(n) => Err(ModelReject::HeaderInvalid {
                detail: format!("the ply declares a negative list count ({n})"),
            }),
            _ => unreachable!("signed integer scalar reads Int"),
        }
    } else {
        match read_scalar(payload, cursor, ty)? {
            PlyValue::UInt(n) => Ok(n),
            _ => unreachable!("unsigned integer scalar reads UInt"),
        }
    }
}
