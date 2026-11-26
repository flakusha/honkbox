//! The splat and SPZ gates: the headerless 32-byte-record splat contract
//! and the SPZ v4 plaintext NGSP header (plus the legacy gzip envelope).

use crate::formats::FormatInfo;

use super::common::{
    ModelReject, SPLAT_RECORD_BYTES, SPZ_GZIP_MIN_BYTES, SPZ_HEADER_BYTES, SPZ_MAX_POINTS,
    SPZ_MAX_RATIO, SPZ_MIN_BYTES_PER_POINT, SPZ_VERSION,
};

/// The splat gate. The format is headerless by spec (verified against the
/// antimatter15/PlayCanvas layout): a fixed 32-byte record dump, so the
/// whole structural contract is a nonempty stride multiple within the
/// registry budgets. Record content is NOT verifiable without a full
/// parse; none happens here (documented honesty, not an oversight).
pub(super) fn validate_splat(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<Option<u32>, ModelReject> {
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
    Ok(None)
}

/// The SPZ gate. v4 plaintext NGSP header (verified against the reference
/// implementation): magic, version, and the reference's own point-count
/// bound. Legacy v1–3 files are gzip-wrapped with the header INSIDE the
/// compressed stream — validation stops at the envelope, honestly.
pub(super) fn validate_spz(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<Option<u32>, ModelReject> {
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
        Ok(Some(version))
    } else if bytes.len() >= 3 && bytes[0] == 0x1f && bytes[1] == 0x8b && bytes[2] == 0x08 {
        // Legacy v1–3: the 16-byte header lives inside the gzip stream, so
        // in-process structural validation ends here. The inner header is
        // validated by the loader when it decompresses; this gate does not
        // decompress (no in-process splat handling, per ticket).
        if bytes.len() < SPZ_GZIP_MIN_BYTES {
            return Err(ModelReject::Truncated {
                detail: "the gzip envelope is truncated (a gzip stream carries at least a \
                         10-byte header and an 8-byte trailer)"
                    .to_owned(),
            });
        }
        Ok(None)
    } else {
        Err(ModelReject::HeaderInvalid {
            detail: "the bytes are not an spz container (no NGSP header, no gzip envelope)"
                .to_owned(),
        })
    }
}
