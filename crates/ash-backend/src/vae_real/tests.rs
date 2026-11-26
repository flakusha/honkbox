use super::*;

#[test]
fn nearest_upsample_doubles_every_pixel() {
    let src = [1.0_f32, 2.0, 3.0, 4.0];
    assert_eq!(
        nearest_upsample(&src, 1, 2, 2),
        vec![
            1., 1., 2., 2., //
            1., 1., 2., 2., //
            3., 3., 4., 4., //
            3., 3., 4., 4., //
        ]
    );
}

#[test]
fn nearest_upsample_keeps_channel_major_order() {
    let src = [1.0_f32, 2.0, 10.0, 20.0];
    assert_eq!(
        nearest_upsample(&src, 2, 1, 2),
        vec![
            1., 1., 2., 2., //
            1., 1., 2., 2., //
            10., 10., 20., 20., //
            10., 10., 20., 20., //
        ]
    );
}

#[test]
fn shortcut_shapes_follow_channel_changes() {
    let (c1, c2, shortcut) = resnet_shapes(512, 512);
    assert_eq!(c1, [512, 512, 3, 3]);
    assert_eq!(c2, [512, 512, 3, 3]);
    assert_eq!(shortcut, None);

    let (c1, c2, shortcut) = resnet_shapes(512, 256);
    assert_eq!(c1, [256, 512, 3, 3]);
    assert_eq!(c2, [256, 256, 3, 3]);
    assert_eq!(shortcut, Some([256, 512, 1, 1]));

    let (c1, c2, shortcut) = resnet_shapes(256, 128);
    assert_eq!(c1, [128, 256, 3, 3]);
    assert_eq!(c2, [128, 128, 3, 3]);
    assert_eq!(shortcut, Some([128, 256, 1, 1]));
}

#[test]
fn latent_plane_must_be_square() {
    assert_eq!(square_side(64 * 64), Some(64));
    assert_eq!(square_side(48 * 64), None);
    assert_eq!(square_side(0), None);
}
