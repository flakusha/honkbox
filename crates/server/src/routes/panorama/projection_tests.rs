use super::*;

/// A 2:1 frame whose columns step left to right, so the wrap jump is large
/// before the blend and zero after it.
fn ramp(width: u32, height: u32) -> GeneratedImage {
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for _ in 0..height {
        for x in 0..width {
            let value = u8::try_from(x * 255 / (width - 1)).unwrap_or(u8::MAX);
            rgba.extend_from_slice(&[value, value, value, 255]);
        }
    }
    GeneratedImage {
        width,
        height,
        rgba,
    }
}

#[test]
fn project_requires_an_exact_equirect_frame() {
    let square = ramp(64, 64);
    assert_eq!(
        project(&square, 8).expect_err("square is not equirect"),
        ProjectionError::NotEquirectAspect {
            width: 64,
            height: 64
        }
    );
    let frame = ramp(64, 32);
    assert_eq!(
        project(&frame, 33).expect_err("band wider than half the frame"),
        ProjectionError::BlendTooWide { blend: 33, max: 32 }
    );
}

#[test]
fn project_closes_the_wrap_seam_without_touching_the_rest() {
    let frame = ramp(256, 128);
    let panorama = project(&frame, 32).expect("valid equirect");
    assert_eq!((panorama.width, panorama.height), (256, 128));
    assert_eq!(panorama.seam_blend_px, 32);
    // A full left-to-right ramp has the maximal wrap jump before the blend
    // and none after it: the last column IS column 0.
    assert_eq!(panorama.seam_delta_before_x100, 25_500);
    assert_eq!(panorama.seam_delta_after_x100, 0);

    let column = |x: usize, row: usize| -> [u8; 4] {
        let at = (row * 256 + x) * 4;
        let mut pixel = [0u8; 4];
        pixel.copy_from_slice(&panorama.rgba[at..at + 4]);
        pixel
    };
    // Columns outside the band are byte-identical to the source.
    for row in [0, 7, 127] {
        for x in [0, 31, 100, 223] {
            let source_at = (row * 256 + x) * 4;
            assert_eq!(column(x, row), frame.rgba[source_at..source_at + 4]);
        }
    }
    assert_eq!(column(255, 5), column(0, 5));
    // Inside the band no column step exceeds one band step of the ramp
    // (255 / 32, plus rounding): the blend adds no new vertical edge.
    let luma = |x: usize| i32::from(column(x, 3)[0]);
    assert!((225..256).all(|x| (luma(x) - luma(x - 1)).abs() <= 10));
}

#[test]
fn project_is_deterministic_and_zero_band_is_a_copy() {
    let frame = ramp(64, 32);
    let untouched = project(&frame, 0).expect("zero band is valid");
    assert_eq!(untouched.rgba, frame.rgba);
    assert_eq!(
        untouched.seam_delta_before_x100,
        untouched.seam_delta_after_x100
    );
    let first = project(&frame, 8).expect("valid equirect");
    let second = project(&frame, 8).expect("valid equirect");
    assert_eq!(first, second);
}

#[test]
fn preview_is_a_whole_number_box_downscale() {
    let frame = ramp(1024, 512);
    let panorama = project(&frame, 64).expect("valid equirect");
    let preview = panorama.preview(256);
    assert_eq!((preview.width, preview.height), (256, 128));
    assert_eq!(preview.rgba.len(), 256 * 128 * 4);
    // The box filter keeps the closed wrap: first and last preview column
    // differ by at most the ramp's first four-pixel step.
    let first = preview.rgba[0];
    let last = preview.rgba[(256 - 1) * 4];
    assert!(i32::from(last) - i32::from(first) <= 1);
    // A preview edge above the source resolution leaves the panorama as is.
    let same = panorama.preview(4096);
    assert_eq!((same.width, same.height), (1024, 512));
    assert_eq!(same.rgba, panorama.rgba);
}
