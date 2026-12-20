//! The canonical PLY writer: serializes a decoded [`PlyData`] back to
//! bytes with a canonical `binary_little_endian` header (the input's
//! original encoding is NOT preserved — ASCII inputs round-trip through
//! the canonical binary form). Types are emitted in the canonical
//! `int8…float64` spellings; list counts as `uint32`.

#![allow(dead_code)]

use std::io::Write as _;

use super::ply_header::{PlyPropType, PlyType};
use super::ply_reader::{PlyData, PlyElementData, PlyValue};

/// The canonical list-count type: any decoded count fits its 4 bytes
/// (decode bounds each list by the payload size, itself registry-budgeted).
const CANONICAL_LIST_COUNT: PlyType = PlyType::UInt32;

/// Serialize `data` to canonical little-endian binary PLY bytes.
pub(crate) fn write_ply(data: &PlyData) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = writeln!(out, "ply");
    let _ = writeln!(out, "format binary_little_endian 1.0");
    for element in &data.elements {
        let _ = writeln!(
            out,
            "element {} {}",
            String::from_utf8_lossy(&element.name),
            element.rows.len()
        );
        for property in &element.properties {
            match &property.ty {
                PlyPropType::Scalar(ty) => {
                    let _ = writeln!(
                        out,
                        "property {} {}",
                        ty.name(),
                        String::from_utf8_lossy(&property.name)
                    );
                }
                PlyPropType::List { item, .. } => {
                    let _ = writeln!(
                        out,
                        "property list {} {} {}",
                        CANONICAL_LIST_COUNT.name(),
                        item.name(),
                        String::from_utf8_lossy(&property.name)
                    );
                }
            }
        }
    }
    let _ = writeln!(out, "end_header");
    for element in &data.elements {
        write_element(&mut out, element);
    }
    out
}

/// Append one element's little-endian payload rows.
fn write_element(out: &mut Vec<u8>, element: &PlyElementData) {
    for row in &element.rows {
        let mut slot = 0usize;
        for property in &element.properties {
            match &property.ty {
                PlyPropType::Scalar(ty) => {
                    write_value(out, *ty, row[slot]);
                    slot += 1;
                }
                PlyPropType::List { item, .. } => {
                    let PlyValue::UInt(count) = row[slot] else {
                        unreachable!("decode stores list counts as UInt");
                    };
                    let count = u32::try_from(count).expect("bounded list count");
                    out.extend_from_slice(&count.to_le_bytes());
                    slot += 1;
                    for index in 0..usize::from(count) {
                        write_value(out, *item, row[slot + index]);
                    }
                    slot += usize::from(count);
                }
            }
        }
    }
}

/// Append one scalar in the given on-disk type (little-endian).
#[allow(clippy::cast_possible_trunc)] // f64 -> f32 IS the declared on-disk type
fn write_value(out: &mut Vec<u8>, ty: PlyType, value: PlyValue) {
    match value {
        PlyValue::Float(f) => match ty {
            PlyType::Float32 => out.extend_from_slice(&(f as f32).to_le_bytes()),
            PlyType::Float64 => out.extend_from_slice(&f.to_le_bytes()),
            _ => unreachable!("a float value always decodes for a float property"),
        },
        PlyValue::UInt(u) => {
            let mut bytes = [0u8; 8];
            let width = usize::try_from(ty.width()).expect("scalar widths fit usize");
            bytes[..width].copy_from_slice(&u.to_le_bytes()[..width]);
            out.extend_from_slice(&bytes[..width]);
        }
        PlyValue::Int(i) => {
            let mut bytes = [0u8; 8];
            let width = usize::try_from(ty.width()).expect("scalar widths fit usize");
            bytes[..width].copy_from_slice(&i.to_le_bytes()[..width]);
            out.extend_from_slice(&bytes[..width]);
        }
    }
}
