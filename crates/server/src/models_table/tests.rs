use super::*;

const ASCII: Mode = Mode {
    ascii: true,
    color: false,
};

fn row(name: &str, kind: &str, size: &str) -> TableRow {
    TableRow {
        name: name.to_owned(),
        kind: kind.to_owned(),
        arch: Some("qwen35".to_owned()),
        quant: Some("Q4_K_M".to_owned()),
        size: size.to_owned(),
        fit: Some("Good".to_owned()),
        backend: None,
        support_state: crate::support::SupportState::UnknownArch,
        support_measured: false,
        path: "/home/flak/models/llm/qwen35.gguf".to_owned(),
    }
}

fn sample_rows() -> Vec<TableRow> {
    vec![
        row("llm:qwen3.5-9b-q4_k_m.gguf", "llm", "5.4GB"),
        row("comfy:checkpoints/sdxl1.0.safetensors", "sd", "6.5GB"),
        row(
            "llm:a-very-long-model-name-that-must-ellipsize-q8_0.gguf",
            "llm",
            "12MB",
        ),
    ]
}

#[test]
fn sign_glyphs_follow_terminal_plan_mapping() {
    use crate::support::SupportState;
    fn styled(state: SupportState, measured: bool) -> TableRow {
        let mut r = row("llm:m.gguf", "llm", "1MB");
        r.support_state = state;
        r.support_measured = measured;
        r
    }
    // ASCII (pipe) mode: plain glyph per state; measured changes nothing.
    for (state, glyph) in [
        (SupportState::Supported, '+'),
        (SupportState::UnsupportedArch, 'x'),
        (SupportState::UnsupportedQuant, 'x'),
        (SupportState::UnsupportedKind, 'x'),
        (SupportState::UnknownArch, '?'),
        (SupportState::UnknownQuant, '?'),
        (SupportState::StubOnly, '~'),
        (SupportState::NotApplicable, '-'),
    ] {
        let out = render_list(&[styled(state, false)], 80, &ASCII, "1MB");
        assert!(
            out.contains(glyph),
            "{state:?} should render {glyph:?}: {out}"
        );
        let measured = render_list(&[styled(state, true)], 80, &ASCII, "1MB");
        assert!(measured.contains(glyph), "measured {state:?}: {measured}");
    }
    // Color mode: proven green, refused red, plausible supported plain.
    let color = Mode {
        ascii: false,
        color: true,
    };
    let proven = render_list(&[styled(SupportState::Supported, true)], 80, &color, "1MB");
    assert!(proven.contains("\x1b[32m✓"));
    let plausible = render_list(&[styled(SupportState::Supported, false)], 80, &color, "1MB");
    assert!(plausible.contains('✓') && !plausible.contains("\x1b[32m"));
    let refused = render_list(
        &[styled(SupportState::UnsupportedArch, false)],
        80,
        &color,
        "1MB",
    );
    assert!(refused.contains("\x1b[31m✗"));
}

#[test]
fn band_boundaries() {
    assert_eq!(band_for(59), Band::Card);
    assert_eq!(band_for(60), Band::Compact);
    assert_eq!(band_for(99), Band::Compact);
    assert_eq!(band_for(100), Band::Full);
    assert_eq!(band_for(159), Band::Full);
    assert_eq!(band_for(160), Band::Wide);
}

#[test]
fn every_line_fits_every_width() {
    let rows = sample_rows();
    for width in [20u16, 40, 59, 60, 80, 99, 100, 120, 159, 160, 200] {
        let out = render_list(&rows, width, &ASCII, "22.0GB");
        for line in out.lines() {
            assert!(
                display_width(line) <= usize::from(width),
                "width {width}: line {:?} is {} columns",
                line,
                display_width(line)
            );
        }
    }
}

#[test]
fn p0_columns_survive_the_narrowest_widths() {
    let rows = sample_rows();
    for width in [20u16, 40, 60] {
        let out = render_list(&rows, width, &ASCII, "22.0GB");
        assert!(out.contains('?'), "width {width}: sign missing");
        assert!(out.contains("5.4GB"), "width {width}: size missing");
        // At width 20 the card head hard-breaks the long name
        // mid-token (assert its first chunk); at 60 compact
        // mid-ellipsizes it (assert the surviving tail fragment).
        let name_part = match width {
            20 => "llm:a-very",
            60 => "8_0.gguf",
            _ => "q8_0.gguf",
        };
        assert!(out.contains(name_part), "width {width}: name missing");
    }
}

#[test]
fn column_drop_order_path_first_kind_below_full() {
    let rows = sample_rows();
    let compact = render_list(&rows, 80, &ASCII, "22.0GB");
    assert!(
        compact.contains("llm"),
        "compact keeps kind as group header"
    );
    assert!(
        !compact.contains("/home/flak"),
        "compact drops the path column"
    );
    let wide = render_list(&rows, 200, &ASCII, "22.0GB");
    assert!(
        wide.contains("/home/flak/models/llm/qwen35.gguf"),
        "wide shows the flex path"
    );
}

#[test]
fn ascii_mode_has_no_escapes_or_unicode_marks() {
    let rows = sample_rows();
    let out = render_list(&rows, 120, &ASCII, "22.0GB");
    assert!(!out.contains('\x1b'));
    assert!(!out.contains('—'));
    assert!(!out.contains('…'));
}

#[test]
fn sanitize_kills_controls_and_escapes() {
    let cleaned = sanitize("a\nb\x1b[31mc\td");
    assert!(!cleaned.chars().any(char::is_control));
    assert!(cleaned.contains(' '));
    assert!(cleaned.contains('?'));
}

#[test]
fn glyph_and_cjk_widths() {
    assert_eq!(display_width("✓✗—…?"), 5);
    assert_eq!(display_width("模型"), 4);
    assert_eq!(display_width("e\u{301}"), 1);
}

fn detail() -> ShowDetail {
    ShowDetail {
        name: "llm:qwen3.5-9b-q4_k_m.gguf".to_owned(),
        support_state: crate::support::SupportState::Supported,
        support_measured: false,
        support_reason: None,
        kind: "llm".to_owned(),
        arch: Some("qwen35".to_owned()),
        quant: Some("Q4_K_M (file_type 15)".to_owned()),
        size: "5.4GB (5800000000 bytes)".to_owned(),
        fit: Some("Good".to_owned()),
        backend: Some("llama.cpp".to_owned()),
        context: Some("262144 (trained)".to_owned()),
        tensors: Some("501".to_owned()),
        geometry: None,
        components: None,
        path: "/home/flak/models/llm/qwen3.5-9b-q4_k_m.gguf".to_owned(),
        checksum: "verified".to_owned(),
        sha256: Some("9f2cabcdef01".to_owned()),
        siblings: Some("qwen3.5-9b-q8_0.gguf (Q8_0, 9.6GB) - same arch".to_owned()),
    }
}

#[test]
fn show_view_fits_and_keeps_p0_at_120_and_80() {
    let detail = detail();
    for width in [120u16, 80] {
        let out = render_show(&detail, width, &ASCII);
        for line in out.lines() {
            assert!(
                display_width(line) <= usize::from(width),
                "width {width}: line {line:?} is {} columns",
                display_width(line)
            );
        }
        for token in [
            "+",
            "llm:qwen3.5-9b-q4_k_m.gguf",
            "5.4GB",
            "qwen35",
            "Q4_K_M",
            "fit@8GiB",
            "llama.cpp",
            "unmeasured",
            "262144",
            "501",
            "q4_k_m.gguf",
            "verified",
            "q8_0.gguf",
        ] {
            assert!(
                out.contains(token),
                "width {width}: missing {token:?}: {out}"
            );
        }
    }
}

#[test]
fn summary_counts_header_footer_and_roots() {
    use crate::support::SupportState;
    fn styled(name: &str, kind: &str, state: SupportState) -> TableRow {
        let mut r = row(name, kind, "1MB");
        r.support_state = state;
        r
    }
    let rows = vec![
        styled("llm:a-1.gguf", "llm", SupportState::Supported),
        styled("llm:b-2.gguf", "llm", SupportState::Supported),
        styled("llm:c-3.gguf", "llm", SupportState::UnsupportedArch),
        styled("comfy:d.safetensors", "sd", SupportState::UnknownArch),
        styled(
            "llm:e-mmproj.gguf",
            "vision-projector",
            SupportState::NotApplicable,
        ),
    ];
    let full = render_list(&rows, 120, &ASCII, "3MB");
    for token in [
        "2 supported",
        "1 unsupported",
        "1 unknown",
        "1 component",
        "3 llm",
        "1 sd",
    ] {
        assert!(
            full.contains(token),
            "120 header/footer missing {token:?}: {full}"
        );
    }
    let compact = render_list(&rows, 80, &ASCII, "3MB");
    assert!(
        compact.contains("2 supported"),
        "80 footer counts: {compact}"
    );
    assert!(
        compact.contains("1 component"),
        "80 footer counts: {compact}"
    );
    let roots = vec![RootInfo {
        label: "llm".to_owned(),
        path: Some("/home/flak/models/llm".to_owned()),
        missing: false,
    }];
    let wide = render_list_with_roots(&rows, 200, &ASCII, "3MB", &roots);
    assert!(
        wide.contains("roots: llm=/home/flak/models/llm"),
        "wide roots: {wide}"
    );
}

#[test]
fn empty_list_renders_roots_by_state() {
    let roots = vec![
        RootInfo {
            label: "llm".to_owned(),
            path: Some("/home/flak/models/llm".to_owned()),
            missing: false,
        },
        RootInfo {
            label: "comfy".to_owned(),
            path: Some("/home/flak/models/comfy".to_owned()),
            missing: true,
        },
        RootInfo {
            label: "stt".to_owned(),
            path: None,
            missing: false,
        },
    ];
    let out = render_list_with_roots(&[], 80, &ASCII, "0B", &roots);
    for token in [
        "0 found",
        "no model files",
        "(empty)",
        "(missing)",
        "(not configured)",
        "hint:",
    ] {
        assert!(out.contains(token), "empty missing {token:?}: {out}");
    }
    for line in out.lines() {
        assert!(display_width(line) <= 80, "empty line too wide: {line:?}");
    }
    // Roots-less callers (legacy render_list) still render the empty state.
    let bare = render_list(&[], 80, &ASCII, "0B");
    assert!(bare.contains("no model files"), "bare empty: {bare}");
}
