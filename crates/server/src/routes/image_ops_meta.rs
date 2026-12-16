//! The metadata policy of `POST /v1/image-ops`
//! (TASK-img-meta-preserve-forward): strip by default, one explicit opt-in.
//!
//! Every in-process op is `decode → transform → encode`, and the encoder is
//! handed pixels and nothing else, so EXIF, XMP and IPTC can never travel
//! with an output. That is deliberate, not accidental: the orientation,
//! dimensions and embedded thumbnail of an EXIF block describe the SOURCE,
//! while honkbox's outputs arrive already rotated upright, resized or
//! cropped — forwarding the block would mis-state the derivative and
//! re-embed the untransformed original, thumbnail and GPS IFD included.
//!
//! The one thing pixels cannot carry themselves is colour: the ICC profile.
//! It stays behind by default and travels only on the explicit
//! `preserve_color_profile` opt-in, and only when it is an RGB profile (a
//! CMYK or grayscale profile would misdescribe the RGBA output). Matting is
//! outside the policy: the cutout is the sidecar's own PNG.

use honkbox_sd_core::{DEFAULT_JPEG_QUALITY, EncodedImagePair, GeneratedImage, SdError};

use super::image_ops_dedup::sha256_hex;
use super::image_ops_exec::AdmittedOpInput;
use super::image_ops_limits::image_decode_limits;

/// The policy every image op applies to source metadata, as the `ops.json`
/// sidecar records it (`metadata_policy`).
pub(super) const METADATA_POLICY: &str = "strip";

/// How one unit's pixels leave the pipeline.
#[derive(Debug, Clone, Copy)]
pub(super) struct OutputSpec {
    /// Output container.
    pub(super) format: honkbox_sd_core::OutputFormat,
    /// JPEG quality (`None` = the encoder default).
    pub(super) jpeg_quality: Option<u8>,
    /// The explicit opt-in: carry an input's RGB ICC profile into its output.
    pub(super) preserve_color_profile: bool,
    /// Explicit SVG rasterization resolution (`None` = natural viewport).
    pub(super) resolution: Option<honkbox_api_types::ImageOpResolution>,
}

impl OutputSpec {
    /// The strip-by-default spec, for every caller that is not the
    /// image-ops route itself.
    pub(super) const fn strip(
        format: honkbox_sd_core::OutputFormat,
        jpeg_quality: Option<u8>,
    ) -> Self {
        Self {
            format,
            jpeg_quality,
            preserve_color_profile: false,
            resolution: None,
        }
    }
}

/// What became of one input's colour profile.
#[derive(Debug)]
pub(super) enum ColorProfile {
    /// Opted in, RGB, and embedded in the output (and the JPEG master).
    Preserved(Vec<u8>),
    /// The input carried a profile and it stayed behind: the default, or a
    /// non-RGB profile even under the opt-in.
    Stripped,
    /// The input carried no profile.
    Absent,
}

impl ColorProfile {
    /// Read the admitted input's profile and apply the policy. The profile
    /// comes from the container header (a second bounded header parse, no
    /// decode). EXR, SVG and ORA inputs flatten to plain pixels and have
    /// none; a container whose profile cannot be read counts as carrying
    /// none rather than failing an otherwise decodable input.
    pub(super) fn of(admitted: &AdmittedOpInput, preserve: bool) -> Self {
        let Some(found) = source_profile(admitted) else {
            return Self::Absent;
        };
        if preserve && is_rgb_profile(&found) {
            Self::Preserved(found)
        } else {
            Self::Stripped
        }
    }

    /// The sidecar label (`ops.json` → `inputs[].color_profile`).
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Preserved(_) => "preserved",
            Self::Stripped => "stripped",
            Self::Absent => "none",
        }
    }

    /// SHA-256 of the carried profile; `None` unless this unit preserved one.
    pub(super) fn preserved_sha256(&self) -> Option<String> {
        match self {
            Self::Preserved(profile) => Some(sha256_hex(profile)),
            Self::Stripped | Self::Absent => None,
        }
    }

    /// Encode one unit's pixels under `output`: a preserved profile rides
    /// along, everything else is the metadata-silent default encode.
    pub(super) fn encode(
        &self,
        generated: &GeneratedImage,
        output: OutputSpec,
    ) -> Result<EncodedImagePair, SdError> {
        let carried = match self {
            Self::Preserved(profile) => Some(profile.as_slice()),
            Self::Stripped | Self::Absent => None,
        };
        honkbox_sd_core::encode_image_with_master_profile(
            generated,
            output.format,
            output.jpeg_quality.unwrap_or(DEFAULT_JPEG_QUALITY),
            carried,
        )
    }
}

/// The ICC profile an admitted flat-raster input declares, if any.
fn source_profile(admitted: &AdmittedOpInput) -> Option<Vec<u8>> {
    if admitted.row.name == "exr"
        || matches!(
            admitted.row.kind,
            crate::formats::FormatKind::Svg | crate::formats::FormatKind::Ora
        )
    {
        return None;
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(&admitted.raw));
    reader.limits(image_decode_limits());
    let mut decoder = reader.with_guessed_format().ok()?.into_decoder().ok()?;
    image::ImageDecoder::icc_profile(&mut decoder)
        .ok()
        .flatten()
}

/// `true` for a profile whose header declares the RGB data colour space
/// (offset 16 of the 128-byte header); anything else would misdescribe the
/// RGBA output and is never carried.
fn is_rgb_profile(profile: &[u8]) -> bool {
    profile.len() >= 128 && &profile[16..20] == b"RGB "
}

/// The manifest's batch-level colour record names one profile only when
/// every output embeds the very same one; otherwise it stays `None` and the
/// per-input truth is in `ops.json` (`inputs[].color_profile`).
pub(super) fn uniform_profile_sha256<'a>(
    carried: impl IntoIterator<Item = Option<&'a str>>,
) -> Option<String> {
    let mut carried = carried.into_iter();
    let first = carried.next()?.map(str::to_owned)?;
    carried
        .all(|sha| sha == Some(first.as_str()))
        .then_some(first)
}

#[cfg(test)]
mod tests {
    use super::{is_rgb_profile, uniform_profile_sha256};

    #[test]
    fn only_an_rgb_header_is_carried() {
        let mut profile = [0u8; 128];
        assert!(!is_rgb_profile(&profile), "a header without a colour space");
        profile[16..20].copy_from_slice(b"CMYK");
        assert!(
            !is_rgb_profile(&profile),
            "a CMYK profile describes no RGBA output"
        );
        profile[16..20].copy_from_slice(b"RGB ");
        assert!(is_rgb_profile(&profile));
        assert!(
            !is_rgb_profile(&profile[..127]),
            "a truncated header is no profile"
        );
    }

    #[test]
    fn the_manifest_names_a_profile_only_when_every_output_shares_it() {
        assert_eq!(
            uniform_profile_sha256([Some("aa"), Some("aa")]),
            Some("aa".to_owned())
        );
        assert_eq!(uniform_profile_sha256([Some("aa"), None]), None);
        assert_eq!(uniform_profile_sha256([Some("aa"), Some("bb")]), None);
        assert_eq!(uniform_profile_sha256([None, None]), None);
        let empty: Vec<Option<&str>> = Vec::new();
        assert_eq!(uniform_profile_sha256(empty), None);
    }
}
