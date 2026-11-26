//! Bounded `OpenSCAD` discovery and binary-STL validation.
//!
//! `OpenSCAD` stays an operator-provisioned process boundary. Discovery runs
//! only `--version`; it never links, installs, or executes a SCAD recipe.

use std::fmt;
use std::path::Path;
use std::time::Duration;

use crate::{Capability, ToolId, Unavailable, run_tool, status_from_probe};

/// Version of honkbox's closed `OpenSCAD` prop recipe.
pub const RECIPE_VERSION: &str = "openscad-prop-v1";

/// Largest absolute vertex coordinate accepted on any axis, in millimetres.
pub const MAX_COORDINATE_MM: f64 = 10_000.0;

/// Probe `OpenSCAD` with its version flag only.
pub fn probe(binary: &Path, timeout: Duration) -> Result<String, Unavailable> {
    let stdout = run_tool(binary, &["--version"], timeout)?;
    parse_version(&stdout).ok_or_else(|| {
        Unavailable::ProbeFailed(format!(
            "{}: no OpenSCAD version in probe output",
            binary.display()
        ))
    })
}

/// Parse the numeric version from `OpenSCAD version <version>` output.
pub fn parse_version(output: &str) -> Option<String> {
    output.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("OpenSCAD ")?;
        let rest = rest.strip_prefix("version ").unwrap_or(rest).trim();
        let token = rest.split_whitespace().next()?;
        let numeric = token.chars().next().is_some_and(|c| c.is_ascii_digit())
            && token.chars().all(|c| c.is_ascii_digit() || c == '.')
            && token.split('.').all(|part| !part.is_empty());
        numeric.then(|| token.to_owned())
    })
}

/// Map a version probe into the registry's capability status.
pub(crate) fn status(binary: &Path, timeout: Duration) -> crate::Status {
    status_from_probe(
        ToolId::OpenScad,
        probe(binary, timeout).map(|version| (version, vec![Capability::ParametricMesh])),
    )
}

/// Geometry measured from a validated binary STL.
#[derive(Debug, Clone, PartialEq)]
pub struct StlStats {
    /// Number of triangles in the mesh.
    pub triangles: u32,
    /// Per-axis minimum vertex coordinate, in millimetres.
    pub min_mm: [f64; 3],
    /// Per-axis maximum vertex coordinate, in millimetres.
    pub max_mm: [f64; 3],
}

/// Why an `OpenSCAD` artifact failed validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenScadError {
    /// No artifact bytes were supplied.
    Empty,
    /// The artifact exceeds the caller's byte ceiling.
    TooLarge {
        /// Actual byte length.
        actual: u64,
        /// Configured byte ceiling.
        max: u64,
    },
    /// The header or declared triangle records do not have an exact length.
    LengthMismatch {
        /// Exact byte length required by the header.
        expected: u64,
        /// Actual byte length.
        actual: u64,
    },
    /// The STL declares no triangles.
    EmptyMesh,
    /// The triangle count exceeds the caller's ceiling.
    TooManyTriangles {
        /// Declared triangle count.
        actual: u32,
        /// Configured triangle ceiling.
        max: u32,
    },
    /// A vertex contains NaN or infinity (zero-based triangle index).
    NonFiniteVertex {
        /// Zero-based triangle index.
        triangle: u32,
    },
    /// A vertex exceeds [`MAX_COORDINATE_MM`] (zero-based triangle index).
    CoordinateOutOfBounds {
        /// Zero-based triangle index.
        triangle: u32,
    },
}

impl fmt::Display for OpenScadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("empty STL artifact"),
            Self::TooLarge { actual, max } => {
                write!(f, "STL is {actual} bytes; maximum is {max}")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "binary STL length is {actual}; expected {expected}")
            }
            Self::EmptyMesh => f.write_str("binary STL contains no triangles"),
            Self::TooManyTriangles { actual, max } => {
                write!(f, "STL has {actual} triangles; maximum is {max}")
            }
            Self::NonFiniteVertex { triangle } => {
                write!(f, "STL triangle {triangle} has a non-finite vertex")
            }
            Self::CoordinateOutOfBounds { triangle } => write!(
                f,
                "STL triangle {triangle} exceeds the {MAX_COORDINATE_MM:.0} mm coordinate bound"
            ),
        }
    }
}

impl std::error::Error for OpenScadError {}

/// Validate an exact, non-empty binary STL and measure its vertex bounds.
pub fn validate_binary_stl(
    bytes: &[u8],
    max_bytes: u64,
    max_triangles: u32,
) -> Result<StlStats, OpenScadError> {
    if bytes.is_empty() {
        return Err(OpenScadError::Empty);
    }
    let actual = bytes.len() as u64;
    if actual > max_bytes {
        return Err(OpenScadError::TooLarge {
            actual,
            max: max_bytes,
        });
    }
    if bytes.len() < 84 {
        return Err(OpenScadError::LengthMismatch {
            expected: 84,
            actual,
        });
    }
    let triangles = u32::from_le_bytes(bytes[80..84].try_into().expect("four-byte count"));
    if triangles == 0 {
        return Err(OpenScadError::EmptyMesh);
    }
    if triangles > max_triangles {
        return Err(OpenScadError::TooManyTriangles {
            actual: triangles,
            max: max_triangles,
        });
    }
    let expected = 84 + u64::from(triangles) * 50;
    if actual != expected {
        return Err(OpenScadError::LengthMismatch { expected, actual });
    }

    let mut min_mm = [f64::INFINITY; 3];
    let mut max_mm = [f64::NEG_INFINITY; 3];
    for (triangle, record) in (0..triangles).zip(bytes[84..].as_chunks::<50>().0.iter()) {
        for vertex in 0..3 {
            let offset = vertex * 12;
            for axis in 0..3 {
                let start = offset + axis * 4;
                let value = f32::from_le_bytes(
                    record[start..start + 4]
                        .try_into()
                        .expect("four-byte coordinate"),
                );
                if !value.is_finite() {
                    return Err(OpenScadError::NonFiniteVertex { triangle });
                }
                let value = f64::from(value);
                if value.abs() > MAX_COORDINATE_MM {
                    return Err(OpenScadError::CoordinateOutOfBounds { triangle });
                }
                min_mm[axis] = min_mm[axis].min(value);
                max_mm[axis] = max_mm[axis].max(value);
            }
        }
    }
    Ok(StlStats {
        triangles,
        min_mm,
        max_mm,
    })
}

#[cfg(test)]
#[path = "openscad/tests.rs"]
mod tests;
