//! The decoded-raster type shared by the vector and layered read paths
//! (TASK-svg-ora-support).
//!
//! A rasterized SVG ([`crate::svg`]) and a flattened ORA ([`crate::ora`])
//! both produce the same RGBA8 buffer, so the image-ops decode seam has
//! exactly ONE shape to consume — and both paths hand it over without a
//! copy: the pixels move into the `image` crate's buffer.

/// A decoded raster image: RGBA8 pixels, row-major, `width * height * 4`
/// bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RasterImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// RGBA8 pixels, row-major, `width * height * 4` bytes.
    pub pixels: Vec<u8>,
}

impl RasterImage {
    /// Consume the raster into an `image::DynamicImage` (RGBA8). No copy:
    /// the pixel buffer moves.
    pub(crate) fn into_dynamic_image(self) -> image::DynamicImage {
        image::DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(self.width, self.height, self.pixels)
                .expect("raster pixels match the raster dimensions"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_dimensions_and_pixels() {
        let image = RasterImage {
            width: 2,
            height: 1,
            pixels: vec![10, 20, 30, 255, 40, 50, 60, 0],
        };
        let dynamic = image.clone().into_dynamic_image();
        assert_eq!((dynamic.width(), dynamic.height()), (2, 1));
        assert_eq!(
            dynamic.as_rgba8().expect("conversion is RGBA8").as_raw(),
            &image.pixels
        );
    }

    #[test]
    #[should_panic(expected = "raster pixels match the raster dimensions")]
    fn short_pixel_buffer_panics() {
        RasterImage {
            width: 2,
            height: 2,
            pixels: vec![0; 2 * 4],
        }
        .into_dynamic_image();
    }
}
