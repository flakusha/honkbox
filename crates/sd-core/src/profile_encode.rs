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
