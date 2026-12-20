//! Width-adaptive human table for `honkbox models show` (terminal
//! beautify plan, P0 slice). Std-only rendering plus one `rustix`
//! feature (`termios`) for the winsize ioctl; no new crates.
//!
//! Probe order: `--width` (0 = auto) → `COLUMNS` → winsize(stdout) →
//! 100, clamped to 20..=1000, probed once. Non-TTY, `NO_COLOR`
//! (present with any value), or `TERM=dumb` select the plain ASCII
//! mode (no color); a clean TTY gets unicode glyphs with color on
//! the sign cell only. `--json` never reaches this module.
//!
//! ponytail: `display_width` is a std-only approximation (CJK/wide
//! ranges count 2, combining/control count 0); ZWJ emoji and flags
//! overcount. Promote the already-transitive `unicode-width` only if
//! real libraries misalign.

// size-allow: 890 - one cohesive renderer (width probe, bands,
// card/compact/full/wide/show layouts + summary counts); helpers have no other caller.

use std::io::IsTerminal;

/// One printable row, pre-built by the caller from a catalog entry:
/// display strings only (size already humanized), `None` = unknown
/// honestly (rendered as a dash, never guessed).
pub(crate) struct TableRow {
    /// Full slug (`llm:dir/model.gguf`); the tail after the first `:`
    /// is shown in COMPACT/CARD bands.
    pub name: String,
    /// Classified `ModelKind` wire label (`llm`, `vision-projector`, …).
    pub kind: String,
    /// Canonical arch family when known, else the raw header value.
    pub arch: Option<String>,
    /// Quant/dtype label from the header (`file_type`, never the name).
    pub quant: Option<String>,
    /// `human_size(bytes)` output (≤7 chars by construction).
    pub size: String,
    /// Fit band at the fixed 8 GiB budget (`Good`, `Marginal`, …).
    pub fit: Option<String>,
    /// Serving backend label (joined verdict backends); `None` when no
    /// backend serves this entry.
    pub backend: Option<String>,
    /// Support verdict state driving the sign glyph (terminal plan §2.2).
    pub support_state: crate::support::SupportState,
    /// Evidence-registry backing; always `false` until that registry lands.
    pub support_measured: bool,
    /// Absolute path (WIDE band flex column only).
    pub path: String,
}

/// One configured scan root, for the WIDE roots line and the
/// empty-dir block (terminal plan §4.1/§4.4): `path: None` = kind not
/// configured, `missing` = configured dir absent on disk.
pub(crate) struct RootInfo {
    pub label: String,
    pub path: Option<String>,
    pub missing: bool,
}

/// Single-model detail values (`models show <slug>`, plan §4.2),
/// pre-formatted by the caller; `None` lines are omitted, never guessed.
pub(crate) struct ShowDetail {
    pub name: String,
    pub support_state: crate::support::SupportState,
    pub support_measured: bool,
    pub support_reason: Option<String>,
    pub kind: String,
    pub arch: Option<String>,
    pub quant: Option<String>,
    pub size: String,
    pub fit: Option<String>,
    pub backend: Option<String>,
    pub context: Option<String>,
    pub tensors: Option<String>,
    pub geometry: Option<String>,
    pub components: Option<String>,
    pub path: String,
    pub checksum: String,
    pub sha256: Option<String>,
    pub siblings: Option<String>,
}

/// Wire label for a verdict state (sibling plan §4.1 strings, 1:1).
pub(crate) fn state_label(state: crate::support::SupportState) -> &'static str {
    use crate::support::SupportState;
    match state {
        SupportState::Supported => "supported",
        SupportState::UnsupportedArch => "unsupported_arch",
        SupportState::UnsupportedQuant => "unsupported_quant",
        SupportState::UnsupportedKind => "unsupported_kind",
        SupportState::UnknownArch => "unknown_arch",
        SupportState::UnknownQuant => "unknown_quant",
        SupportState::StubOnly => "stub_only",
        SupportState::NotApplicable => "not_applicable",
    }
}

/// Glyph/color selection: ASCII plain text vs unicode TTY.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mode {
    /// ASCII glyphs and no color (non-TTY, `NO_COLOR`, or `TERM=dumb`).
    pub(crate) ascii: bool,
    /// ANSI color on the sign cell only (clean TTY, unicode mode).
    pub(crate) color: bool,
}

impl Mode {
    fn dash(self) -> &'static str {
        if self.ascii { "-" } else { "—" }
    }
    fn ellipsis(self) -> &'static str {
        if self.ascii { "..." } else { "…" }
    }
    fn dot(self) -> &'static str {
        if self.ascii { "-" } else { "·" }
    }
    /// Plain sign glyph for a row (terminal plan §2.2); `measured` never
    /// changes the glyph, only the paint in [`Self::sign_cell`].
    fn sign_glyph(&self, row: &TableRow) -> &str {
        self.glyph_for(row.support_state)
    }

    /// Plain glyph for a bare state (show-view header).
    fn glyph_for(&self, support_state: crate::support::SupportState) -> &str {
        use crate::support::SupportState;
        match support_state {
            SupportState::Supported => {
                if self.ascii {
                    "+"
                } else {
                    "✓"
                }
            }
            SupportState::UnsupportedArch
            | SupportState::UnsupportedQuant
            | SupportState::UnsupportedKind => {
                if self.ascii {
                    "x"
                } else {
                    "✗"
                }
            }
            SupportState::UnknownArch | SupportState::UnknownQuant => "?",
            SupportState::StubOnly => "~",
            SupportState::NotApplicable => self.dash(),
        }
    }

    /// SGR color code for the sign (`"32"` proven, `"31"` refused, `"2"`
    /// dim), or `""` for plain. Applied only in color mode.
    fn sign_paint(self, row: &TableRow) -> &'static str {
        self.paint_for(row.support_state, row.support_measured)
    }

    fn paint_for(
        self,
        support_state: crate::support::SupportState,
        measured: bool,
    ) -> &'static str {
        use crate::support::SupportState;
        if !self.color {
            return "";
        }
        match support_state {
            SupportState::Supported if measured => "32",
            SupportState::Supported => "",
            SupportState::UnsupportedArch
            | SupportState::UnsupportedQuant
            | SupportState::UnsupportedKind => "31",
            SupportState::UnknownArch
            | SupportState::UnknownQuant
            | SupportState::StubOnly
            | SupportState::NotApplicable => "2",
        }
    }

    /// Support sign cell with paint applied (color mode only).
    fn sign_cell(self, row: &TableRow) -> String {
        let glyph = self.sign_glyph(row);
        let paint = self.sign_paint(row);
        if paint.is_empty() {
            glyph.to_owned()
        } else {
            format!("\x1b[{paint}m{glyph}\x1b[0m")
        }
    }
}

/// Clean TTY → unicode + sign color; anything else → ASCII plain.
pub(crate) fn detect_mode() -> Mode {
    let tty = std::io::stdout().is_terminal();
    let no_color = std::env::var_os("NO_COLOR").is_some();
    let dumb = std::env::var("TERM").is_ok_and(|term| term == "dumb");
    if tty && !no_color && !dumb {
        Mode {
            ascii: false,
            color: true,
        }
    } else {
        Mode {
            ascii: true,
            color: false,
        }
    }
}

/// Effective width: `--width` > `COLUMNS` > winsize(stdout) > 100,
/// clamped to the layout floor/ceiling 20..=1000.
pub(crate) fn probe_width(flag: Option<u16>) -> u16 {
    let probed = flag
        .filter(|width| *width > 0)
        .or_else(|| {
            std::env::var("COLUMNS")
                .ok()
                .and_then(|raw| raw.trim().parse::<u16>().ok())
                .filter(|width| *width > 0)
        })
        .or_else(tty_winsize)
        .unwrap_or(100);
    probed.clamp(20, 1000)
}

#[cfg(unix)]
fn tty_winsize() -> Option<u16> {
    use std::os::fd::AsFd;
    if !std::io::stdout().is_terminal() {
        return None;
    }
    let size = rustix::termios::tcgetwinsize(std::io::stdout().as_fd()).ok()?;
    if size.ws_col == 0 {
        None
    } else {
        Some(size.ws_col)
    }
}

#[cfg(not(unix))]
fn tty_winsize() -> Option<u16> {
    None // ponytail: Windows has no safe winsize door here; COLUMNS/--width cover it.
}

/// Display columns of one char (see module docs for the approximation).
fn char_width(ch: char) -> usize {
    let cp = ch as u32;
    // Our own glyphs are single-column by construction (pinned in tests).
    if matches!(cp, 0x2026 | 0x2014 | 0x2713 | 0x2717) {
        return 1;
    }
    if cp < 0x20
        || (0x7f..=0x9f).contains(&cp)
        || (0x300..=0x36f).contains(&cp)
        || (0x20d0..=0x20f0).contains(&cp)
        || (0xfe00..=0xfe2f).contains(&cp)
        || (0x200b..=0x200f).contains(&cp)
    {
        return 0;
    }
    if (0x3400..=0x4dbf).contains(&cp)
        || (0x4e00..=0x9fff).contains(&cp)
        || (0xac00..=0xd7a3).contains(&cp)
        || (0x3040..=0x30ff).contains(&cp)
        || (0xff00..=0xff60).contains(&cp)
        || (0x1f300..=0x1faff).contains(&cp)
        || (0x2600..=0x26ff).contains(&cp)
        || (0x2_0000..=0x2a6df).contains(&cp)
    {
        return 2;
    }
    1
}

pub(crate) fn display_width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

/// File-derived strings are untrusted: controls/DEL/ESC become `?`,
/// tab becomes one space, so a crafted name cannot inject escapes
/// or fake rows. Only our own SGR wrappers reach the terminal.
pub(crate) fn sanitize(text: &str) -> String {
    text.chars()
        .map(|ch| {
            let cp = ch as u32;
            if ch == '\t' {
                ' '
            } else if cp < 0x20 || (0x7f..=0x9f).contains(&cp) {
                '?'
            } else {
                ch
            }
        })
        .collect()
}

fn prefix_by_width(text: &str, width: usize) -> String {
    let mut used = 0usize;
    let mut out = String::new();
    for ch in text.chars() {
        let w = char_width(ch);
        if used + w > width && !out.is_empty() {
            break;
        }
        out.push(ch);
        used += w;
    }
    out
}

fn suffix_by_width(text: &str, width: usize) -> String {
    let mut used = 0usize;
    let mut tail: Vec<char> = Vec::new();
    for ch in text.chars().rev() {
        let w = char_width(ch);
        if used + w > width && !tail.is_empty() {
            break;
        }
        tail.push(ch);
        used += w;
    }
    tail.iter().rev().collect()
}

/// Middle-ellipsis to `width` columns; second result reports whether
/// anything was cut (drives the footer note).
fn ellipsize_mid(text: &str, width: usize, mode: Mode) -> (String, bool) {
    if display_width(text) <= width {
        return (text.to_owned(), false);
    }
    let mark = mode.ellipsis();
    let avail = width.saturating_sub(display_width(mark));
    let head_w = avail.div_ceil(2);
    let head = prefix_by_width(text, head_w);
    let tail = suffix_by_width(text, avail - display_width(&head));
    (format!("{head}{mark}{tail}"), true)
}

/// End-truncate to `width` columns (fixed small columns: arch/kind/…).
fn truncate_end(text: &str, width: usize, mode: Mode) -> String {
    if display_width(text) <= width {
        return text.to_owned();
    }
    let mark = mode.ellipsis();
    let head = prefix_by_width(text, width.saturating_sub(display_width(mark)));
    format!("{head}{mark}")
}

fn pad_end(text: &str, width: usize) -> String {
    let gap = width.saturating_sub(display_width(text));
    format!("{text}{}", " ".repeat(gap))
}

fn pad_start(text: &str, width: usize) -> String {
    let gap = width.saturating_sub(display_width(text));
    format!("{}{text}", " ".repeat(gap))
}

/// Word-wrap `text` to `width` columns; continuation lines get
/// `cont_prefix`. Words longer than a line hard-break by columns.
fn wrap_text(text: &str, width: usize, first_prefix: &str, cont_prefix: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut cur = first_prefix.to_owned();
    for word in text.split(' ').filter(|word| !word.is_empty()) {
        let mut rest = word;
        loop {
            let sep = usize::from(!cur.is_empty() && !cur.ends_with(' '));
            let avail = width.saturating_sub(display_width(&cur) + sep);
            if display_width(rest) <= avail {
                if sep == 1 {
                    cur.push(' ');
                }
                cur.push_str(rest);
                break;
            }
            if cur.trim().is_empty() {
                let chunk = prefix_by_width(rest, avail.max(1));
                if chunk.is_empty() {
                    break;
                }
                cur.push_str(&chunk);
                let consumed = chunk.len();
                rest = &rest[consumed..];
                if rest.is_empty() {
                    break;
                }
                lines.push(std::mem::take(&mut cur));
                cont_prefix.clone_into(&mut cur);
                continue;
            }
            lines.push(std::mem::take(&mut cur));
            cont_prefix.clone_into(&mut cur);
        }
    }
    if !cur.trim().is_empty() || lines.is_empty() {
        lines.push(cur);
    }
    lines
}

/// Width bands (terminal plan §3.2): CARD <60, COMPACT 60–99,
/// FULL 100–159, WIDE ≥160.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Band {
    /// Below 60: stacked per-model cards.
    Card,
    /// 60-99: grouped rows, path/kind/backend dropped.
    Compact,
    /// 100-159: full column set with flex name.
    Full,
    /// 160+: fixed name, path takes the leftover width.
    Wide,
}

pub(crate) fn band_for(width: u16) -> Band {
    match width {
        0..=59 => Band::Card,
        60..=99 => Band::Compact,
        100..=159 => Band::Full,
        _ => Band::Wide,
    }
}

/// Kind display rank for grouping/sorting (unknown kinds last).
fn kind_rank(kind: &str) -> u8 {
    match kind {
        "llm" => 0,
        "sd" => 1,
        "speculative-decoder" => 2,
        "vision-projector" => 3,
        "embedding" => 4,
        "stt" => 5,
        "tts" => 6,
        "ocr" => 7,
        "lora" => 8,
        "control-lora" => 9,
        "controlnet" => 10,
        "ip-adapter" => 11,
        "text-encoder" => 12,
        "vae" => 13,
        "tae" => 14,
        "upscaler" => 15,
        _ => 16,
    }
}

/// Slug tail after the first `:` (COMPACT/CARD drop the root prefix;
/// the group header / card context carries the kind instead).
fn tail_name(name: &str) -> &str {
    name.split_once(':').map_or(name, |(_, tail)| tail)
}

fn field(value: Option<&str>, mode: Mode) -> String {
    value.map_or_else(|| mode.dash().to_owned(), sanitize)
}

/// Render the full list (header, rows/groups/cards, footer) at
/// `width`. Every line is ≤ `width` display columns; the P0 columns
/// (sign, name, size) are present at every width and never cut.
#[cfg(test)]
pub(crate) fn render_list(rows: &[TableRow], width: u16, mode: Mode, total: &str) -> String {
    render_list_with_roots(rows, width, mode, total, &[])
}

pub(crate) fn render_list_with_roots(
    rows: &[TableRow],
    width: u16,
    mode: Mode,
    total: &str,
    roots: &[RootInfo],
) -> String {
    let width = width.clamp(20, 1000);
    let band = band_for(width);
    let width = usize::from(width);
    let mut sorted: Vec<&TableRow> = rows.iter().collect();
    sorted.sort_by(|a, b| {
        kind_rank(&a.kind)
            .cmp(&kind_rank(&b.kind))
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut ellipsized = false;
    let mut lines: Vec<String> = Vec::new();
    if sorted.is_empty() {
        return render_empty(width, mode, roots);
    }
    let counts = support_counts(&sorted);
    match band {
        Band::Wide | Band::Full => {
            let header = counts_line(sorted.len(), &counts, total, mode);
            let (header, cut) = ellipsize_mid(&header, width, mode);
            ellipsized |= cut;
            lines.push(header);
            if band == Band::Wide && !roots.is_empty() {
                lines.push(ellipsize_mid(&roots_line(roots, mode), width, mode).0);
            }
        }
        Band::Compact | Band::Card => {
            let header = format!("honkbox models {} {} found", mode.dash(), sorted.len());
            let (header, cut) = ellipsize_mid(&header, width, mode);
            ellipsized |= cut;
            lines.push(header);
        }
    }
    match band {
        Band::Card => {
            for row in &sorted {
                lines.extend(card_lines(row, width, mode));
            }
        }
        Band::Compact => {
            let mut start = 0;
            while start < sorted.len() {
                let kind = sorted[start].kind.as_str();
                let mut end = start + 1;
                while end < sorted.len() && sorted[end].kind == kind {
                    end += 1;
                }
                let group = format!("{} {} {}", sanitize(kind), mode.dash(), end - start);
                let (group, cut) = ellipsize_mid(&group, width, mode);
                ellipsized |= cut;
                lines.push(group);
                for row in &sorted[start..end] {
                    lines.push(compact_line(row, width, mode, &mut ellipsized));
                }
                start = end;
            }
        }
        Band::Full => {
            lines.push(full_header(width, false));
            for row in &sorted {
                lines.push(full_line(row, width, mode, &mut ellipsized));
            }
        }
        Band::Wide => {
            lines.push(full_header(width, true));
            for row in &sorted {
                lines.push(wide_line(row, width, mode, &mut ellipsized));
            }
        }
    }
    let footer = footer_line(&sorted, &counts, total, band, mode);
    let (footer, cut) = ellipsize_mid(&footer, width, mode);
    ellipsized |= cut;
    lines.push(footer);
    if ellipsized {
        let note = format!(
            "names ellipsized {} full names: honkbox models show <slug>",
            mode.dash()
        );
        lines.push(ellipsize_mid(&note, width, mode).0);
    }
    lines.join("\n")
}

#[derive(Default)]
struct Counts {
    supported: usize,
    unsupported: usize,
    unknown: usize,
    stub: usize,
    component: usize,
}

fn support_counts(rows: &[&TableRow]) -> Counts {
    use crate::support::SupportState;
    let mut counts = Counts::default();
    for row in rows {
        match row.support_state {
            SupportState::Supported => counts.supported += 1,
            SupportState::UnsupportedArch
            | SupportState::UnsupportedQuant
            | SupportState::UnsupportedKind => counts.unsupported += 1,
            SupportState::UnknownArch | SupportState::UnknownQuant => counts.unknown += 1,
            SupportState::StubOnly => counts.stub += 1,
            SupportState::NotApplicable => counts.component += 1,
        }
    }
    counts
}

/// Nonzero support buckets, plan §4.5 order.
fn count_segments(counts: &Counts) -> Vec<String> {
    let mut segs = Vec::new();
    for (n, label) in [
        (counts.supported, "supported"),
        (counts.unsupported, "unsupported"),
        (counts.unknown, "unknown"),
        (counts.stub, "stub"),
        (counts.component, "component"),
    ] {
        if n > 0 {
            segs.push(format!("{n} {label}"));
        }
    }
    segs
}

/// Per-kind totals in kind-rank order (rows arrive sorted).
fn by_kind_segments(rows: &[&TableRow]) -> Vec<String> {
    let mut segs = Vec::new();
    let mut start = 0;
    while start < rows.len() {
        let mut end = start + 1;
        while end < rows.len() && rows[end].kind == rows[start].kind {
            end += 1;
        }
        segs.push(format!("{} {}", end - start, sanitize(&rows[start].kind)));
        start = end;
    }
    segs
}

fn counts_line(n: usize, counts: &Counts, total: &str, mode: Mode) -> String {
    let mut parts = vec![format!("honkbox models {} {} found", mode.dash(), n)];
    parts.extend(count_segments(counts));
    parts.push(format!("{} total", sanitize(total)));
    parts.join(&format!(" {} ", mode.dot()))
}

fn roots_line(roots: &[RootInfo], mode: Mode) -> String {
    let segs: Vec<String> = roots
        .iter()
        .map(|root| {
            let path = root
                .path
                .as_deref()
                .map_or_else(|| mode.dash().to_owned(), sanitize);
            format!("{}={path}", sanitize(&root.label))
        })
        .collect();
    format!("roots: {}", segs.join(" "))
}

/// Duplicate-quant hint (plan §4.5): same arch + same slug tail with the
/// quant token stripped, at >=2 distinct quants; ambiguous strips omit.
fn duplicate_hint(rows: &[&TableRow]) -> Option<String> {
    let mut groups: Vec<(String, String, Vec<&TableRow>)> = Vec::new();
    for row in rows {
        let (Some(arch), Some(quant)) = (&row.arch, &row.quant) else {
            continue;
        };
        let tail = tail_name(&row.name).to_ascii_lowercase();
        let needle = quant.to_ascii_lowercase();
        let Some(pos) = tail.find(&needle) else {
            continue;
        };
        let before_ok = pos == 0 || matches!(tail.as_bytes()[pos - 1], b'-' | b'_' | b'/');
        let after = pos + needle.len();
        let after_ok =
            after == tail.len() || matches!(tail.as_bytes()[after], b'-' | b'_' | b'.' | b'/');
        if !before_ok || !after_ok {
            continue;
        }
        let mut base = format!("{}{}", &tail[..pos], &tail[after..])
            .trim_matches(|c| c == '-' || c == '_')
            .to_owned();
        for ext in [".gguf", ".safetensors"] {
            if let Some(stripped) = base.strip_suffix(ext).map(str::to_owned) {
                base = stripped;
            }
        }
        if base.is_empty() {
            continue;
        }
        match groups.iter_mut().find(|(a, b, _)| a == arch && b == &base) {
            Some((_, _, members)) => members.push(row),
            None => groups.push((arch.clone(), base, vec![row])),
        }
    }
    for (_, base, members) in &groups {
        let mut quants: Vec<&str> = Vec::new();
        for member in members {
            let quant = member.quant.as_deref().unwrap_or_default();
            if !quants.contains(&quant) {
                quants.push(quant);
            }
        }
        if members.len() >= 2 && quants.len() >= 2 {
            let example = sanitize(tail_name(&members[0].name));
            return Some(format!(
                "quants of {base}: {} (show {example} for detail)",
                quants.join(" ")
            ));
        }
    }
    None
}

fn footer_line(rows: &[&TableRow], counts: &Counts, total: &str, band: Band, mode: Mode) -> String {
    let mut parts = vec![format!("{} models", rows.len()), sanitize(total)];
    match band {
        Band::Card => parts.push("total".to_owned()),
        Band::Compact => parts.extend(count_segments(counts)),
        Band::Full => parts.extend(by_kind_segments(rows)),
        Band::Wide => {
            if let Some(hint) = duplicate_hint(rows) {
                parts.push(sanitize(&hint));
            } else {
                parts.extend(by_kind_segments(rows));
            }
        }
    }
    parts.join(&format!(" {} ", mode.dot()))
}

/// Empty scan (plan §4.4): roots exist vs missing vs not configured,
/// from config dirs the caller already loaded.
fn render_empty(width: usize, mode: Mode, roots: &[RootInfo]) -> String {
    let mut lines = vec![
        ellipsize_mid(
            &format!("honkbox models {} 0 found", mode.dash()),
            width,
            mode,
        )
        .0,
    ];
    lines.push(ellipsize_mid("no model files under configured roots:", width, mode).0);
    for root in roots {
        let (path, suffix) = match &root.path {
            Some(p) if root.missing => (sanitize(p), "(missing)"),
            Some(p) => (sanitize(p), "(empty)"),
            None => (mode.dash().to_owned(), "(not configured)"),
        };
        let line = format!("{} {} {}", pad_end(&sanitize(&root.label), 5), path, suffix);
        lines.extend(wrap_text(&line, width, "  ", "  "));
    }
    lines.extend(wrap_text(
        "hint: drop .gguf/.safetensors files there, or check [models] dirs",
        width,
        "",
        "  ",
    ));
    lines.join("\n")
}

/// Single-model detail view (plan §4.2/§4.3): label:value lines;
/// values wrap (never ellipsize) so no field is cut at any width.
pub(crate) fn render_show(detail: &ShowDetail, width: u16, mode: Mode) -> String {
    let width = usize::from(width.clamp(20, 1000));
    let mut lines: Vec<String> = Vec::new();
    let glyph = mode.glyph_for(detail.support_state);
    let head = format!("{} {}", glyph, sanitize(&detail.name));
    let mut head_lines = wrap_text(&head, width, "", "  ");
    let paint = mode.paint_for(detail.support_state, detail.support_measured);
    if !paint.is_empty()
        && let Some(first) = head_lines.first_mut()
        && let Some(stripped) = first.strip_prefix(glyph)
    {
        *first = format!("\x1b[{paint}m{glyph}\x1b[0m{stripped}");
    }
    lines.extend(head_lines);
    let support = {
        let measured = if detail.support_measured {
            "measured"
        } else {
            "unmeasured"
        };
        let label = state_label(detail.support_state);
        Some(match &detail.support_reason {
            Some(reason) => format!("{label} \u{00b7} {reason} \u{00b7} {measured}"),
            None => format!("{label} \u{00b7} {measured}"),
        })
    };
    let mut fields: Vec<(&str, String)> = vec![
        ("kind", sanitize(&detail.kind)),
        ("arch", field(detail.arch.as_deref(), mode)),
        ("quant", field(detail.quant.as_deref(), mode)),
        ("size", sanitize(&detail.size)),
        ("fit@8GiB", field(detail.fit.as_deref(), mode)),
        ("backend", field(detail.backend.as_deref(), mode)),
        ("support", field(support.as_deref(), mode)),
    ];
    for (label, value) in [
        ("context", &detail.context),
        ("tensors", &detail.tensors),
        ("geometry", &detail.geometry),
        ("components", &detail.components),
    ] {
        if let Some(value) = value {
            fields.push((label, sanitize(value)));
        }
    }
    fields.push(("path", sanitize(&detail.path)));
    fields.push(("checksum", sanitize(&detail.checksum)));
    if let Some(value) = &detail.sha256 {
        fields.push(("sha256", sanitize(value)));
    }
    if let Some(value) = &detail.siblings {
        fields.push(("siblings", sanitize(value)));
    }
    let cont = " ".repeat(13);
    for (label, value) in &fields {
        let prefix = format!("  {}", pad_end(label, 11));
        lines.extend(wrap_text(value, width, &prefix, &cont));
    }
    lines.join("\n")
}

fn compact_line(row: &TableRow, width: usize, mode: Mode, ellipsized: &mut bool) -> String {
    // Fixed: S(1) ARCH(10) QUANT(7) SIZE(8) FIT(9) + 5 seps = 40.
    let name_w = width.saturating_sub(40);
    let (name, cut) = ellipsize_mid(&sanitize(tail_name(&row.name)), name_w, mode);
    *ellipsized |= cut;
    [
        mode.sign_cell(row),
        pad_end(&name, name_w),
        pad_end(
            &truncate_end(&field(row.arch.as_deref(), mode), 10, mode),
            10,
        ),
        pad_end(
            &truncate_end(&field(row.quant.as_deref(), mode), 7, mode),
            7,
        ),
        pad_start(&sanitize(&row.size), 8),
        pad_end(&truncate_end(&field(row.fit.as_deref(), mode), 9, mode), 9),
    ]
    .join(" ")
}

fn full_header(width: usize, wide: bool) -> String {
    let (name_w, backend_w) = if wide {
        (30, 14)
    } else {
        (width.saturating_sub(68), 10)
    };
    let mut cols = vec![
        "S".to_owned(),
        pad_end("NAME", name_w),
        pad_end("KIND", 16),
        pad_end("ARCH", 10),
        pad_end("QUANT", 7),
        pad_start("SIZE", 8),
        pad_end("FIT", 9),
        pad_end("BACKEND", backend_w),
    ];
    if wide {
        cols.push("PATH".to_owned());
    }
    cols.join(" ")
}

fn full_line(row: &TableRow, width: usize, mode: Mode, ellipsized: &mut bool) -> String {
    // Fixed excl. NAME: S(1) KIND(16) ARCH(10) QUANT(7) SIZE(8) FIT(9)
    // BACKEND(10) + 7 seps = 68.
    let name_w = width.saturating_sub(68);
    let (name, cut) = ellipsize_mid(&sanitize(&row.name), name_w, mode);
    *ellipsized |= cut;
    [
        mode.sign_cell(row),
        pad_end(&name, name_w),
        pad_end(&truncate_end(&sanitize(&row.kind), 16, mode), 16),
        pad_end(
            &truncate_end(&field(row.arch.as_deref(), mode), 10, mode),
            10,
        ),
        pad_end(
            &truncate_end(&field(row.quant.as_deref(), mode), 7, mode),
            7,
        ),
        pad_start(&sanitize(&row.size), 8),
        pad_end(&truncate_end(&field(row.fit.as_deref(), mode), 9, mode), 9),
        pad_end(
            &truncate_end(&field(row.backend.as_deref(), mode), 10, mode),
            10,
        ),
    ]
    .join(" ")
}

fn wide_line(row: &TableRow, width: usize, mode: Mode, ellipsized: &mut bool) -> String {
    // NAME fixed 30, BACKEND 14, PATH flexes: fixed total 104.
    let path_w = width.saturating_sub(104);
    let (name, cut) = ellipsize_mid(&sanitize(&row.name), 30, mode);
    *ellipsized |= cut;
    let (path, cut) = ellipsize_mid(&sanitize(&row.path), path_w, mode);
    *ellipsized |= cut;
    [
        mode.sign_cell(row),
        pad_end(&name, 30),
        pad_end(&truncate_end(&sanitize(&row.kind), 16, mode), 16),
        pad_end(
            &truncate_end(&field(row.arch.as_deref(), mode), 10, mode),
            10,
        ),
        pad_end(
            &truncate_end(&field(row.quant.as_deref(), mode), 7, mode),
            7,
        ),
        pad_start(&sanitize(&row.size), 8),
        pad_end(&truncate_end(&field(row.fit.as_deref(), mode), 9, mode), 9),
        pad_end(
            &truncate_end(&field(row.backend.as_deref(), mode), 14, mode),
            14,
        ),
        path,
    ]
    .join(" ")
}

fn card_lines(row: &TableRow, width: usize, mode: Mode) -> Vec<String> {
    let mut out = Vec::new();
    let glyph = mode.sign_glyph(row);
    let head = format!("{glyph} {}", sanitize(&row.name));
    let mut head_lines = wrap_text(&head, width, "", "  ");
    let paint = mode.sign_paint(row);
    if !paint.is_empty()
        && let Some(first) = head_lines.first_mut()
        && let Some(stripped) = first.strip_prefix(glyph)
    {
        *first = format!("\x1b[{paint}m{glyph}\x1b[0m{stripped}");
    }
    out.extend(head_lines);
    let arch_line = format!(
        "arch {} {} quant {}",
        field(row.arch.as_deref(), mode),
        mode.dot(),
        field(row.quant.as_deref(), mode)
    );
    out.extend(wrap_text(&arch_line, width, "  ", "  "));
    let fit = field(row.fit.as_deref(), mode);
    let fit_suffix = if row.fit.is_some() { " @8GiB" } else { "" };
    let size_line = format!(
        "size {} {} fit {}{fit_suffix}",
        sanitize(&row.size),
        mode.dot(),
        fit
    );
    out.extend(wrap_text(&size_line, width, "  ", "  "));
    if let Some(backend) = &row.backend {
        out.extend(wrap_text(
            &format!("backend {}", sanitize(backend)),
            width,
            "  ",
            "  ",
        ));
    }
    out
}

#[cfg(test)]
#[path = "models_table/tests.rs"]
mod tests;
