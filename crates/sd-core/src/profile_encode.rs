//! Container encoding with an optional ICC colour profile
//! (TASK-img-meta-preserve-forward).
//!
//! [`encode_image_ref`](super::encode_image_ref) and
//! [`encode_image_with_master`](super::encode_image_with_master) in the crate
//! root are the metadata-silent entry points every caller uses; they delegate
//! here with no profile. Only image-ops `preserve_color_profile` opts into a
//! profile, through [`encode_image_with_master_profile`].

use image::ImageEncoder as _;

use super::{DEFAULT_JPEG_QUALITY, EncodedImagePair, GeneratedImage, OutputFormat, SdError};

/// [`encode_image_ref`](super::encode_image_ref) with an ICC colour profile
/// embedded in the container. `None` writes exactly what
/// [`encode_image_ref`](super::encode_image_ref) has always written: pixels
/// and nothing else.
pub fn encode_image_ref_with_profile(
    img: &GeneratedImage,
    format: OutputFormat,
    jpeg_quality: u8,
    icc_profile: Option<&[u8]>,
) -> Result<Vec<u8>, SdError> {
    let expected = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| SdError::Encode("pixel dimensions overflow".to_string()))?;
    if img.rgba.len() != expected {
        return Err(SdError::Encode("bad pixel buffer length".to_string()));
    }
    let mut out = Vec::new();
    match format {
        OutputFormat::Png => {
            let mut encoder = image::codecs::png::PngEncoder::new(&mut out);
            embed_profile(&mut encoder, icc_profile)?;
            encoder
                .write_image(
                    &img.rgba,
                    img.width,
                    img.height,
                    image::ExtendedColorType::Rgba8,
                )
                .map_err(|e| SdError::Encode(e.to_string()))?;
        }
        OutputFormat::Jpeg => {
            let mut rgb = Vec::with_capacity((img.width as usize) * (img.height as usize) * 3);
            for px in img.rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
            }
            let mut enc =
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, jpeg_quality);
            embed_profile(&mut enc, icc_profile)?;
            enc.encode(&rgb, img.width, img.height, image::ExtendedColorType::Rgb8)
                .map_err(|e| SdError::Encode(e.to_string()))?;
        }
        OutputFormat::Webp => {
            let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut out);
            embed_profile(&mut encoder, icc_profile)?;
            encoder
                .encode(
                    &img.rgba,
                    img.width,
                    img.height,
                    image::ExtendedColorType::Rgba8,
                )
                .map_err(|e| SdError::Encode(e.to_string()))?;
        }
    }
    Ok(out)
}

/// Hand an encoder its ICC colour profile; `None` leaves the encoder untouched.
fn embed_profile<E: image::ImageEncoder>(
    encoder: &mut E,
    icc_profile: Option<&[u8]>,
) -> Result<(), SdError> {
    if let Some(profile) = icc_profile {
        image::ImageEncoder::set_icc_profile(encoder, profile.to_vec())
            .map_err(|e| SdError::Encode(format!("cannot embed the colour profile: {e}")))?;
    }
    Ok(())
}

/// [`encode_image_with_master`](super::encode_image_with_master) with an ICC
/// colour profile embedded in the final and, for a JPEG final, in the PNG
/// master too (`None` = neither).
pub fn encode_image_with_master_profile(
    img: &GeneratedImage,
    format: OutputFormat,
    jpeg_quality: u8,
    icc_profile: Option<&[u8]>,
) -> Result<EncodedImagePair, SdError> {
    let final_bytes = encode_image_ref_with_profile(img, format, jpeg_quality, icc_profile)?;
    let master_png = if format == OutputFormat::Jpeg {
        Some(encode_image_ref_with_profile(
            img,
            OutputFormat::Png,
            DEFAULT_JPEG_QUALITY,
            icc_profile,
        )?)
    } else {
        None
    };
    Ok(EncodedImagePair {
        final_bytes,
        master_png,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(width: u32, height: u32) -> GeneratedImage {
        GeneratedImage {
            width,
            height,
            rgba: vec![128; (width as usize) * (height as usize) * 4],
        }
    }

    #[test]
    fn a_bad_pixel_buffer_length_is_rejected() {
        let mut too_short = img(2, 2);
        too_short.rgba.truncate(4 * 4 - 1);
        let error = encode_image_ref_with_profile(
            &too_short,
            OutputFormat::Png,
            DEFAULT_JPEG_QUALITY,
            None,
        )
        .expect_err("a short pixel buffer must be rejected");
        assert!(error.to_string().contains("bad pixel buffer length"));

        let mut too_long = img(2, 2);
        too_long.rgba.push(0);
        assert!(
            encode_image_ref_with_profile(&too_long, OutputFormat::Png, DEFAULT_JPEG_QUALITY, None)
                .is_err()
        );
    }

    #[test]
    fn an_overflowing_dimension_product_is_rejected() {
        let huge = GeneratedImage {
            width: u32::MAX,
            height: u32::MAX,
            rgba: Vec::new(),
        };
        let error =
            encode_image_ref_with_profile(&huge, OutputFormat::Png, DEFAULT_JPEG_QUALITY, None)
                .expect_err("a u32::MAX squared pixel count overflows");
        assert!(error.to_string().contains("pixel dimensions overflow"));
    }

    #[test]
    fn a_profileless_png_writes_no_icc_chunk() {
        let bytes = encode_image_ref_with_profile(
            &img(2, 2),
            OutputFormat::Png,
            DEFAULT_JPEG_QUALITY,
            None,
        )
        .expect("a 2x2 RGBA buffer encodes");
        assert!(bytes.starts_with(&[0x89, b'P', b'N', b'G']));
        assert!(!contains_bytes(&bytes, b"iCCP"));
    }

    #[test]
    fn a_profiled_png_passes_the_profile_bytes_through() {
        // Synthetic payload: the encoder only carries the bytes, so identity
        // content suffices for a tolerant byte check.
        let profile: &[u8] = b"honkbox-test-profile-payload";
        let bytes = encode_image_ref_with_profile(
            &img(2, 2),
            OutputFormat::Png,
            DEFAULT_JPEG_QUALITY,
            Some(profile),
        )
        .expect("a 2x2 RGBA buffer encodes with a profile");
        assert!(contains_bytes(&bytes, b"iCCP"));
    }

    #[test]
    fn master_pair_matches_the_container() {
        let img = img(2, 2);
        // Lossy JPEG: a PNG master is encoded alongside the final.
        let pair =
            encode_image_with_master_profile(&img, OutputFormat::Jpeg, DEFAULT_JPEG_QUALITY, None)
                .expect("a JPEG pair encodes");
        assert!(!pair.final_bytes.is_empty(), "final bytes are present");
        assert!(
            pair.master_png
                .as_ref()
                .is_some_and(|png| png.starts_with(&[0x89, b'P', b'N', b'G']))
        );

        // Lossless PNG/WebP finals preserve the pixels themselves: no master.
        for format in [OutputFormat::Png, OutputFormat::Webp] {
            let pair = encode_image_with_master_profile(&img, format, DEFAULT_JPEG_QUALITY, None)
                .expect("a lossless pair encodes");
            assert_eq!(pair.master_png, None);
        }
    }

    /// Tolerant byte-substring check: PNG chunk names ride uncompressed in
    /// the container, so the ICC chunk signature is visible.
    fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }
}
