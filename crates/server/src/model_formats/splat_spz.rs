//! The splat and SPZ gates: the headerless 32-byte-record splat contract
//! and the SPZ reader (the v4 plaintext NGSP header; the legacy gzip
//! envelope is accepted opaquely at the old gate's minimum length, not
//! decoded).
//!
//! The reader reports the point count, the spherical-harmonic degree and
//! the coordinate system as FIELDS on the verdict — never as new reject
//! codes: the accept/reject set stays exactly the header-only gate's.

use crate::formats::FormatInfo;

use super::common::{
    ModelReject, SPLAT_RECORD_BYTES, SPZ_COORD_EXT_TYPE, SPZ_FLAG_HAS_EXTENSIONS,
    SPZ_GZIP_MIN_BYTES, SPZ_HEADER_BYTES, SPZ_MAX_POINTS, SPZ_MAX_RATIO, SPZ_MIN_BYTES_PER_POINT,
    SPZ_VERSION, SplatFacts,
};

/// The splat gate. The format is headerless by spec (verified against the
/// antimatter15/PlayCanvas layout): a fixed 32-byte record dump, so the
/// whole structural contract is a nonempty stride multiple within the
/// registry budgets. Record content is NOT verifiable without a full
/// parse; none happens here (documented honesty, not an oversight).
pub(super) fn validate_splat(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<(Option<u32>, SplatFacts), ModelReject> {
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if size == 0 {
        return Err(ModelReject::HeaderInvalid {
            detail: "the splat container holds no records".to_owned(),
        });
    }
    if size % SPLAT_RECORD_BYTES != 0 {
        return Err(ModelReject::HeaderInvalid {
            detail: format!(
                "the splat size {size} is not a multiple of the {SPLAT_RECORD_BYTES}-byte record stride"
            ),
        });
    }
    let count = size / SPLAT_RECORD_BYTES;
    if let Some(limit) = row.budget.entries
        && count > limit
    {
        return Err(ModelReject::TooLarge {
            limit,
            found: count,
        });
    }
    // The record count IS the point count: the container is a headerless
    // record dump, so the stride says how many gaussians it holds.
    let facts = SplatFacts {
        point_count: u32::try_from(count).ok(),
        ..SplatFacts::default()
    };
    Ok((None, facts))
}

/// The SPZ reader. v4 plaintext NGSP header (verified against the
/// reference implementation): magic, version, and the reference's own
/// point-count bound. Legacy v1–v3 files are gzip-wrapped with the header
/// INSIDE the compressed stream: like the old header-only gate, this
/// accepts an opaque gzip envelope of at least `SPZ_GZIP_MIN_BYTES` bytes
/// and rejects a shorter one as truncated — no decode, no header peek,
/// no sidecar, because the `nianticlabs/spz` licence is unresolved.
///
/// The admission verdict is unchanged from the header-only gate this
/// replaces: the v4 facts are reported as FIELDS, never as new reject
/// codes, and the gzip envelope reports no version and no facts.
pub(super) fn validate_spz(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<(Option<u32>, SplatFacts), ModelReject> {
    if bytes.len() >= 4 && &bytes[0..4] == b"NGSP" {
        if bytes.len() < SPZ_HEADER_BYTES {
            return Err(ModelReject::Truncated {
                detail: format!("the {SPZ_HEADER_BYTES}-byte spz header is truncated"),
            });
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 header bytes"));
        if version != SPZ_VERSION {
            return Err(ModelReject::HeaderInvalid {
                detail: format!(
                    "unsupported spz version {version} (the export gate validates NGSP v{SPZ_VERSION})"
                ),
            });
        }
        let num_points = u64::from(u32::from_le_bytes(
            bytes[8..12].try_into().expect("4 header bytes"),
        ));
        if num_points == 0 {
            return Err(ModelReject::HeaderInvalid {
                detail: "the spz header declares zero points".to_owned(),
            });
        }
        if num_points > SPZ_MAX_POINTS {
            return Err(ModelReject::HeaderInvalid {
                detail: format!(
                    "the spz header claims {num_points} points, above the {SPZ_MAX_POINTS}-point container bound"
                ),
            });
        }
        // The reference's own bound: a file of `size` bytes cannot
        // honestly claim more points than `(size × 1024) / 9`.
        let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let bound = size.saturating_mul(SPZ_MAX_RATIO) / SPZ_MIN_BYTES_PER_POINT;
        if num_points > bound {
            return Err(ModelReject::HeaderInvalid {
                detail: format!(
                    "the spz header claims {num_points} points but {size} bytes admit at most {bound}"
                ),
            });
        }
        if let Some(limit) = row.budget.entries
            && num_points > limit
        {
            return Err(ModelReject::TooLarge {
                limit,
                found: num_points,
            });
        }
        let (system, family) = coordinate_system(bytes);
        let facts = SplatFacts {
            point_count: u32::try_from(num_points).ok(),
            sh_degree: Some(bytes[12]),
            coordinate_system: Some(system),
            coordinate_family: Some(family),
        };
        Ok((Some(version), facts))
    } else if bytes.len() >= 3 && bytes[0] == 0x1f && bytes[1] == 0x8b && bytes[2] == 0x08 {
        // Legacy v1–v3: the header lives inside the gzip stream. Match
        // the old header-only gate exactly: accept the envelope opaquely
        // once it is long enough, reporting no version and no facts. No
        // decode (the nianticlabs/spz licence is unresolved).
        if bytes.len() < SPZ_GZIP_MIN_BYTES {
            return Err(ModelReject::Truncated {
                detail: "the gzip envelope is truncated (a gzip stream carries at least a \
                         10-byte header and an 8-byte trailer)"
                    .to_owned(),
            });
        }
        Ok((None, SplatFacts::default()))
    } else {
        Err(ModelReject::HeaderInvalid {
            detail: "the bytes are not an spz container (no NGSP header, no gzip envelope)"
                .to_owned(),
        })
    }
}

/// The 16 named coordinate systems of the reference implementation, in
/// enum order, with the family each belongs to: the standard family
/// letters the axis directions (X = left/right, Y = up/down, Z =
/// back/front), the rotated family permutes Y and Z.
const COORDINATE_SYSTEMS: [(&str, &str); 16] = [
    ("ldb", "standard"),
    ("rdb", "standard"),
    ("lub", "standard"),
    ("rub", "standard"),
    ("ldf", "standard"),
    ("rdf", "standard"),
    ("luf", "standard"),
    ("ruf", "standard"),
    ("lfd", "rotated"),
    ("rfd", "rotated"),
    ("lfu", "rotated"),
    ("rfu", "rotated"),
    ("lbd", "rotated"),
    ("rbd", "rotated"),
    ("lbu", "rotated"),
    ("rbu", "rotated"),
];

/// The coordinate system a v4 container stores its data in, and the family
/// that system belongs to.
///
/// The Adobe coordinate-system extension (`0xADBE0003`) in the plaintext
/// extension zone names the system; without it the reference's default
/// (RUB, the standard family) applies. A zone that does not parse falls
/// back to the default rather than rejecting the container.
fn coordinate_system(bytes: &[u8]) -> (&'static str, &'static str) {
    match v4_coordinate_extension(bytes) {
        Some(value) => value
            .checked_sub(1)
            .and_then(|index| COORDINATE_SYSTEMS.get(index as usize))
            .copied()
            .unwrap_or(("rub", "standard")),
        None => ("rub", "standard"),
    }
}

/// The coordinate-system value of the Adobe extension record, when the v4
/// extension zone carries one.
///
/// The v4 zone lives between the 32-byte header and the table of contents
/// (`tocByteOffset`); its records are `type`, `length`, payload.
fn v4_coordinate_extension(bytes: &[u8]) -> Option<u32> {
    // Without the extension flag the zone between the header and the table
    // of contents carries no extension records: never parse it as if it did.
    if bytes[14] & SPZ_FLAG_HAS_EXTENSIONS == 0 {
        return None;
    }
    let toc = u32::from_le_bytes(bytes[16..20].try_into().expect("4 header bytes")) as usize;
    if toc <= SPZ_HEADER_BYTES || toc > bytes.len() {
        return None;
    }
    let zone = &bytes[SPZ_HEADER_BYTES..toc];
    let mut offset = 0usize;
    while offset + 8 <= zone.len() {
        let ext_type = u32::from_le_bytes(zone[offset..offset + 4].try_into().expect("4 bytes"));
        let length =
            u32::from_le_bytes(zone[offset + 4..offset + 8].try_into().expect("4 bytes")) as usize;
        let start = offset + 8;
        let end = start.checked_add(length)?;
        if end > zone.len() {
            return None;
        }
        if ext_type == SPZ_COORD_EXT_TYPE && length == 4 {
            return Some(u32::from_le_bytes(
                zone[start..end].try_into().expect("4 bytes"),
            ));
        }
        offset = end;
    }
    None
}
