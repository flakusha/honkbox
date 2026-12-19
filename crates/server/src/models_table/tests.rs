use super::*;

const ASCII: Mode = Mode { ascii: true, color: false };

fn row(name: &str, kind: &str, size: &str) -> TableRow {
    TableRow {
        name: name.to_owned(),
        kind: kind.to_owned(),
        arch: Some("qwen35".to_owned()),
        quant: Some("Q4_K_M".to_owned()),
        size: size.to_owned(),
        fit: Some("Good".to_owned()),
        backend: None,
        path: "/home/flak/models/llm/qwen35.gguf".to_owned(),
    }
}

fn sample_rows() -> Vec<TableRow> {
    vec![
        row("llm:qwen3.5-9b-q4_k_m.gguf", "llm", "5.4GB"),
        row("comfy:checkpoints/sdxl1.0.safetensors", "sd", "6.5GB"),
        row("llm:a-very-long-model-name-that-must-ellipsize-q8_0.gguf", "llm", "12MB"),
    ]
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
        assert!(out.contains("q8_0.gguf"), "width {width}: name tail missing");
    }
}

#[test]
fn column_drop_order_path_first_kind_below_full() {
    let rows = sample_rows();
    let compact = render_list(&rows, 80, &ASCII, "22.0GB");
    assert!(compact.contains("llm"), "compact keeps kind as group header");
    assert!(!compact.contains("/home/flak"), "compact drops the path column");
    let wide = render_list(&rows, 200, &ASCII, "22.0GB");
    assert!(wide.contains("/home/flak/models/llm/qwen35.gguf"), "wide shows the flex path");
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
