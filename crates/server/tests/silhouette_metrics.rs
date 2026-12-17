//! Silhouette validation metrics harness (TASK-silhouette-validation-harness-metrics).
//!
//! The harness MEASURES; it does not judge. These tests assert the four
//! metrics, the declared inputs, the descriptive verdict vocabulary and named
//! rejections only — never a pass/fail verdict and never a threshold.
//!
//! No lib target on this binary crate, so include the module directly, the
//! same way `crates/server/tests/geometry_screener.rs` does.
#[path = "../src/silhouette_metrics.rs"]
mod silhouette_metrics;

use silhouette_metrics::{
    AlignmentMatrix, Camera, CameraView, EstimatedMap, EstimatorPin, Mask, Resolution,
    SilhouetteMetrics, SilhouetteReject, SilhouetteReport, SilhouetteRequest, Verdict, evaluate,
};

const REFERENCE_DIGEST: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const RENDER_DIGEST: &str = "2222222222222222222222222222222222222222222222222222222222222222";

fn camera() -> Camera {
    Camera {
        view: CameraView::Front,
        focal_px: [50.0, 50.0],
        principal_px: [3.0, 3.0],
    }
}

fn parse_fixture(text: &str) -> (Resolution, Vec<bool>) {
    let rows: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let height = rows.len();
    let width = rows.first().map_or(0, |row| row.len());
    let pixels = rows
        .iter()
        .flat_map(|row| row.chars().map(|cell| cell == 'X'))
        .collect();
    (Resolution { width, height }, pixels)
}

fn request<'a>(
    reference: &'a [bool],
    render: &'a [bool],
    resolution: Resolution,
    tau_px: f64,
) -> SilhouetteRequest<'a> {
    SilhouetteRequest {
        camera: Some(camera()),
        reference_mask: Some(Mask {
            resolution,
            pixels: reference,
        }),
        render_mask: Some(Mask {
            resolution,
            pixels: render,
        }),
        working_resolution: resolution,
        tau_px,
        reference_sha256: REFERENCE_DIGEST,
        render_sha256: RENDER_DIGEST,
    }
}

fn assert_incomparable(report: &SilhouetteReport, expected: &[SilhouetteReject]) {
    assert_eq!(report.verdict, Verdict::Incomparable);
    assert_eq!(report.verdict.code(), "incomparable");
    assert!(report.metrics.is_none());
    assert_eq!(report.rejections, expected);
}

#[test]
fn fixture_known_alignment_reports_all_metrics_and_exact_report_fields() {
    let (reference_resolution, reference_pixels) =
        parse_fixture(include_str!("fixtures/silhouette/reference_square.txt"));
    let (render_resolution, render_pixels) =
        parse_fixture(include_str!("fixtures/silhouette/render_scaled_square.txt"));
    assert_eq!(
        reference_resolution,
        Resolution {
            width: 6,
            height: 6
        }
    );
    assert_eq!(render_resolution, reference_resolution);

    let report = evaluate(&request(
        &reference_pixels,
        &render_pixels,
        reference_resolution,
        1.0,
    ));

    // Full struct literal with no `..`: adding a `threshold` (or any other)
    // field to SilhouetteReport breaks this fixture at compile time.
    let expected = SilhouetteReport {
        verdict: Verdict::Consistent,
        metrics: Some(SilhouetteMetrics {
            silhouette_iou: 1.0,
            contour_chamfer_px: 0.0,
            boundary_f_score: 1.0,
            mask_area_ratio: 4.0,
        }),
        tau_px: 1.0,
        working_resolution: Resolution {
            width: 6,
            height: 6,
        },
        alignment: AlignmentMatrix {
            row0: [3.0, 0.0, -2.0],
            row1: [0.0, 3.0, -2.0],
        },
        reference_sha256: REFERENCE_DIGEST.to_owned(),
        render_sha256: RENDER_DIGEST.to_owned(),
        rejections: Vec::new(),
    };
    assert_eq!(report, expected);
    assert_eq!(report.verdict.code(), "consistent");
    assert!((report.tau_px - 1.0).abs() < 1e-12);
}

#[test]
fn outline_difference_is_measured_and_tau_only_feeds_boundary_f_score() {
    let resolution = Resolution {
        width: 4,
        height: 4,
    };
    let reference = vec![true; 16];
    let render = vec![
        true, true, true, true, // row 0
        true, true, true, false, // row 1
        true, true, true, false, // row 2
        true, true, true, true, // row 3
    ];

    let tight = evaluate(&request(&reference, &render, resolution, 0.5));
    assert_eq!(tight.verdict, Verdict::OutlineDiffers);
    assert_eq!(tight.verdict.code(), "outline_differs");
    let metrics = tight.metrics.expect("comparable pair reports metrics");
    assert!((metrics.silhouette_iou - 14.0 / 16.0).abs() < 1e-12);
    assert!((metrics.mask_area_ratio - 14.0 / 16.0).abs() < 1e-12);
    assert!(metrics.contour_chamfer_px > 0.0);
    assert!((metrics.contour_chamfer_px - 2.0 / 12.0).abs() < 1e-12);
    assert!((metrics.boundary_f_score - 10.0 / 12.0).abs() < 1e-12);

    let loose = evaluate(&request(&reference, &render, resolution, 2.0));
    assert_eq!(loose.verdict, Verdict::OutlineDiffers);
    assert_eq!(loose.tau_px, 2.0);
    let loose_metrics = loose.metrics.expect("comparable pair reports metrics");
    assert!((loose_metrics.boundary_f_score - 1.0).abs() < 1e-12);
}

#[test]
fn incomparable_for_missing_camera_missing_reference_and_mismatched_resolution() {
    let resolution = Resolution {
        width: 4,
        height: 4,
    };
    let reference = vec![true; 16];
    let render = vec![true; 16];
    let base = request(&reference, &render, resolution, 1.0);

    // Missing camera.
    let mut missing_camera = base;
    missing_camera.camera = None;
    let report = evaluate(&missing_camera);
    assert_eq!(report.verdict, Verdict::Incomparable);
    assert_eq!(report.verdict.code(), "incomparable");
    assert!(report.metrics.is_none());
    assert_eq!(report.rejections, vec![SilhouetteReject::MissingCamera]);
    assert_eq!(report.tau_px, 1.0);
    assert_eq!(report.working_resolution, resolution);
    assert_eq!(report.reference_sha256, REFERENCE_DIGEST);
    assert_eq!(report.render_sha256, RENDER_DIGEST);

    // Missing reference mask.
    let mut missing_reference = base;
    missing_reference.reference_mask = None;
    let report = evaluate(&missing_reference);
    assert_eq!(report.verdict, Verdict::Incomparable);
    assert!(report.metrics.is_none());
    assert_eq!(
        report.rejections,
        vec![SilhouetteReject::MissingReferenceMask]
    );

    // Mismatched resolution between the reference mask and the working grid.
    let small_resolution = Resolution {
        width: 3,
        height: 3,
    };
    let small = vec![true; 9];
    let mut mismatched = base;
    mismatched.reference_mask = Some(Mask {
        resolution: small_resolution,
        pixels: &small,
    });
    let report = evaluate(&mismatched);
    assert_eq!(report.verdict, Verdict::Incomparable);
    assert!(report.metrics.is_none());
    assert_eq!(
        report.rejections,
        vec![SilhouetteReject::MismatchedResolution]
    );
}

#[test]
fn verdict_vocabulary_is_descriptive_and_never_claims_a_match() {
    let verdicts = [
        Verdict::Consistent,
        Verdict::OutlineDiffers,
        Verdict::Incomparable,
    ];
    let expected = ["consistent", "outline_differs", "incomparable"];
    for (verdict, code) in verdicts.into_iter().zip(expected) {
        assert_eq!(verdict.code(), code);
        assert_eq!(verdict.to_string(), code);
        assert!(!verdict.code().to_ascii_lowercase().contains("match"));
    }
}

#[test]
fn rejection_codes_are_stable_names() {
    let pairs = [
        (SilhouetteReject::MissingCamera, "silhouette_missing_camera"),
        (SilhouetteReject::InvalidCamera, "silhouette_invalid_camera"),
        (
            SilhouetteReject::MissingReferenceMask,
            "silhouette_missing_reference_mask",
        ),
        (
            SilhouetteReject::MissingRenderMask,
            "silhouette_missing_render_mask",
        ),
        (
            SilhouetteReject::MismatchedResolution,
            "silhouette_mismatched_resolution",
        ),
        (
            SilhouetteReject::InvalidResolution,
            "silhouette_invalid_resolution",
        ),
        (
            SilhouetteReject::MaskBufferMismatch,
            "silhouette_mask_buffer_mismatch",
        ),
        (
            SilhouetteReject::DegenerateBboxAxis,
            "silhouette_degenerate_bbox_axis",
        ),
        (
            SilhouetteReject::EmptyReferenceMask,
            "silhouette_empty_reference_mask",
        ),
        (
            SilhouetteReject::EmptyRenderMask,
            "silhouette_empty_render_mask",
        ),
        (
            SilhouetteReject::EmptyAlignedRenderMask,
            "silhouette_empty_aligned_render_mask",
        ),
        (SilhouetteReject::InvalidTau, "silhouette_invalid_tau"),
        (
            SilhouetteReject::MissingInputDigest,
            "silhouette_missing_input_digest",
        ),
        (
            SilhouetteReject::MissingMapSha256,
            "silhouette_missing_map_sha256",
        ),
        (
            SilhouetteReject::MissingEstimatorPin,
            "silhouette_missing_estimator_pin",
        ),
    ];
    for (reject, code) in pairs {
        assert_eq!(reject.code(), code);
        assert_eq!(reject.to_string(), code);
    }
}

#[test]
fn estimated_map_carries_own_sha256_and_estimator_pin() {
    let pin = EstimatorPin::new("depth-anything-v2-small", "rev-abc123").expect("pin");
    assert_eq!(pin.id(), "depth-anything-v2-small");
    assert_eq!(pin.version(), "rev-abc123");
    let map = EstimatedMap::new(REFERENCE_DIGEST, pin.clone()).expect("map");
    assert_eq!(map.sha256(), REFERENCE_DIGEST);
    assert_eq!(map.estimator_pin(), &pin);

    assert_eq!(
        EstimatedMap::new("  ", pin).unwrap_err(),
        SilhouetteReject::MissingMapSha256
    );
    assert_eq!(
        EstimatorPin::new("", "rev").unwrap_err(),
        SilhouetteReject::MissingEstimatorPin
    );
    assert_eq!(
        EstimatorPin::new("id", " ").unwrap_err(),
        SilhouetteReject::MissingEstimatorPin
    );
}

#[test]
fn disjoint_pair_that_loses_aligned_render_is_incomparable() {
    let resolution = Resolution {
        width: 4,
        height: 4,
    };
    let reference = vec![
        true, true, false, false, // row 0
        true, true, false, false, // row 1
        false, false, false, false, // row 2
        false, false, false, false, // row 3
    ];
    let render = vec![
        false, true, false, false, // row 0: (1, 0)
        true, false, false, false, // row 1: (0, 1)
        false, false, false, true, // row 2: (3, 2)
        false, false, true, false, // row 3: (2, 3)
    ];
    let report = evaluate(&request(&reference, &render, resolution, 1.0));
    assert_incomparable(&report, &[SilhouetteReject::EmptyAlignedRenderMask]);
}

#[test]
fn downscaled_single_row_pair_does_not_sample_outside_reference_bbox() {
    let resolution = Resolution {
        width: 10,
        height: 1,
    };
    let mut reference = vec![false; 10];
    reference[1..=8].fill(true);
    let mut render = vec![false; 10];
    render[1..=2].fill(true);
    let report = evaluate(&request(&reference, &render, resolution, 1.0));
    assert_eq!(report.verdict, Verdict::Consistent);
    assert_eq!(report.rejections, Vec::<SilhouetteReject>::new());
    let metrics = report.metrics.expect("comparable pair reports metrics");
    assert!((metrics.silhouette_iou - 1.0).abs() < 1e-12);
    assert!(metrics.contour_chamfer_px.abs() < 1e-12);
    assert!((metrics.boundary_f_score - 1.0).abs() < 1e-12);
    assert!((metrics.mask_area_ratio - 0.25).abs() < 1e-12);
    assert!((report.alignment.row0[0] - 1.0 / 7.0).abs() < 1e-12);
    assert!(report.alignment.row0[1].abs() < 1e-12);
    assert!((report.alignment.row0[2] - 6.0 / 7.0).abs() < 1e-12);
    assert_eq!(report.alignment.row1, [0.0, 1.0, 0.0]);
}

#[test]
fn single_pixel_render_against_full_reference_is_incomparable() {
    let resolution = Resolution {
        width: 4,
        height: 4,
    };
    let reference = vec![true; 16];
    let mut render = vec![false; 16];
    render[0] = true;
    let report = evaluate(&request(&reference, &render, resolution, 1.0));
    assert_incomparable(&report, &[SilhouetteReject::DegenerateBboxAxis]);
}

#[test]
fn asymmetric_contours_pin_precision_recall_direction() {
    let resolution = Resolution {
        width: 6,
        height: 6,
    };
    let reference = vec![true; 36];
    let mut render = vec![true; 36];
    for (x, y) in [(2, 2), (3, 2), (2, 3), (3, 3)] {
        render[y * 6 + x] = false;
    }
    let report = evaluate(&request(&reference, &render, resolution, 0.5));
    assert_eq!(report.verdict, Verdict::OutlineDiffers);
    assert_eq!(report.rejections, Vec::<SilhouetteReject>::new());
    let metrics = report.metrics.expect("comparable pair reports metrics");
    assert!((metrics.silhouette_iou - 32.0 / 36.0).abs() < 1e-12);
    assert!((metrics.mask_area_ratio - 32.0 / 36.0).abs() < 1e-12);
    assert!((metrics.contour_chamfer_px - 1.0 / 7.0).abs() < 1e-12);
    // Asymmetric contours: precision = render→reference = 20/28 = 5/7,
    // recall = reference→render = 20/20 = 1, so F1 = 5/6.
    assert!((metrics.boundary_f_score - 5.0 / 6.0).abs() < 1e-12);

    let loose = evaluate(&request(&reference, &render, resolution, 2.0));
    let loose_metrics = loose.metrics.expect("comparable pair reports metrics");
    assert!((loose_metrics.boundary_f_score - 1.0).abs() < 1e-12);
}

#[test]
#[allow(clippy::too_many_lines)] // one exhaustive hostile-input table
fn hostile_inputs_never_panic_and_name_their_rejections() {
    let resolution = Resolution {
        width: 2,
        height: 2,
    };
    let reference = vec![true, false, false, false];
    let render = vec![true, false, false, false];
    let base = request(&reference, &render, resolution, 1.0);

    // Invalid tau values.
    for tau in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let mut request = base;
        request.tau_px = tau;
        let report = evaluate(&request);
        assert_incomparable(&report, &[SilhouetteReject::InvalidTau]);
    }

    // Non-finite camera intrinsics.
    let mut invalid_camera = base;
    invalid_camera.camera = Some(Camera {
        view: CameraView::Top,
        focal_px: [f64::NAN, 50.0],
        principal_px: [1.0, 1.0],
    });
    let report = evaluate(&invalid_camera);
    assert_incomparable(&report, &[SilhouetteReject::InvalidCamera]);

    // A finite side camera remains comparable.
    let mut side_camera = base;
    side_camera.camera = Some(Camera {
        view: CameraView::Side,
        focal_px: [50.0, 50.0],
        principal_px: [1.0, 1.0],
    });
    let report = evaluate(&side_camera);
    assert_eq!(report.verdict, Verdict::Consistent);
    assert!(report.metrics.is_some());
    assert_eq!(report.rejections, Vec::<SilhouetteReject>::new());

    // Missing digests.
    let mut missing_digest = base;
    missing_digest.reference_sha256 = "";
    let report = evaluate(&missing_digest);
    assert_incomparable(&report, &[SilhouetteReject::MissingInputDigest]);

    // Buffer length mismatch.
    let short = vec![true; 3];
    let mut buffer_mismatch = base;
    buffer_mismatch.reference_mask = Some(Mask {
        resolution,
        pixels: &short,
    });
    let report = evaluate(&buffer_mismatch);
    assert_incomparable(&report, &[SilhouetteReject::MaskBufferMismatch]);

    // Empty masks.
    let empty = vec![false; 4];
    let mut empty_masks = base;
    empty_masks.reference_mask = Some(Mask {
        resolution,
        pixels: &empty,
    });
    empty_masks.render_mask = Some(Mask {
        resolution,
        pixels: &empty,
    });
    let report = evaluate(&empty_masks);
    assert_incomparable(
        &report,
        &[
            SilhouetteReject::EmptyReferenceMask,
            SilhouetteReject::EmptyRenderMask,
        ],
    );

    // Zero-sized resolution and overflow dimensions with empty buffers.
    let zero = Resolution {
        width: 0,
        height: 0,
    };
    let mut zero_request = base;
    zero_request.working_resolution = zero;
    zero_request.reference_mask = Some(Mask {
        resolution: zero,
        pixels: &[],
    });
    zero_request.render_mask = Some(Mask {
        resolution: zero,
        pixels: &[],
    });
    let report = evaluate(&zero_request);
    assert_incomparable(
        &report,
        &[
            SilhouetteReject::EmptyReferenceMask,
            SilhouetteReject::EmptyRenderMask,
            SilhouetteReject::InvalidResolution,
        ],
    );

    let huge = Resolution {
        width: usize::MAX,
        height: 2,
    };
    let mut huge_request = base;
    huge_request.working_resolution = huge;
    huge_request.reference_mask = Some(Mask {
        resolution: huge,
        pixels: &[],
    });
    huge_request.render_mask = Some(Mask {
        resolution: huge,
        pixels: &[],
    });
    let report = evaluate(&huge_request);
    assert_incomparable(
        &report,
        &[
            SilhouetteReject::InvalidResolution,
            SilhouetteReject::MaskBufferMismatch,
        ],
    );

    // Sorting is by stable code name, not enum declaration order:
    // InvalidTau code sorts before MissingCamera even though MissingCamera is
    // declared first.
    let mut missing_camera_and_tau = base;
    missing_camera_and_tau.camera = None;
    missing_camera_and_tau.tau_px = f64::NAN;
    let report = evaluate(&missing_camera_and_tau);
    assert_incomparable(
        &report,
        &[
            SilhouetteReject::InvalidTau,
            SilhouetteReject::MissingCamera,
        ],
    );
}
