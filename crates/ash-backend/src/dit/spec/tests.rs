use super::*;

fn spec() -> FlowDitSpec {
    FlowDitSpec {
        width: 4,
        heads: 2,
        head_dim: 2,
        ffn_width: 4,
        patch_volume: 2,
        latent_channels: 1,
        axes: PositionAxes::Image {
            height: 1,
            width: 2,
        },
    }
}

#[test]
fn flow_dit_substrate_spec_accepts_image_and_video_geometry() {
    assert!(spec().validate().is_ok());
    let mut video = spec();
    video.patch_volume = 6;
    video.axes = PositionAxes::Video {
        frames: 2,
        height: 1,
        width: 3,
    };
    assert!(video.validate().is_ok());
    assert_eq!(video.tokens().unwrap(), 6);
}

#[test]
fn flow_dit_substrate_spec_rejects_bad_geometry_by_name() {
    let cases = [
        ("width", 0),
        ("head_dim", 3),
        ("ffn_width", 0),
        ("patch_volume", 3),
    ];
    for (field, value) in cases {
        let mut bad = spec();
        match field {
            "width" => bad.width = value,
            "head_dim" => {
                bad.head_dim = value;
                bad.width = value * bad.heads;
            }
            "ffn_width" => bad.ffn_width = value,
            _ => bad.patch_volume = value,
        }
        let error = bad.validate().unwrap_err().to_string();
        assert!(error.contains(field), "{error}");
    }
    let mut bad = spec();
    bad.axes = PositionAxes::Image {
        height: 1,
        width: 1,
    };
    assert!(bad.validate().unwrap_err().to_string().contains("axes"));
}
