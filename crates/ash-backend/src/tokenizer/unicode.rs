//! Codepoint classes of the vendored llama.cpp splitter.
//!
//! [`Flags`] is `unicode_cpt_flags` over the generated
//! [`unicode_data`] tables: a codepoint takes the flags of the last range
//! start at or below it, plus the `WHITESPACE` bit from the whitespace set.

use super::unicode_data::{LOWERCASE, RANGES_FLAGS, WHITESPACE};

/// Sentinel the upstream splitter reads past the end of its window.
pub(super) const OUT_OF_RANGE: u32 = u32::MAX;
#[cfg(test)]
const UNDEFINED: u16 = 0x0001;
const NUMBER: u16 = 0x0002;
const LETTER: u16 = 0x0004;
const ACCENT_MARK: u16 = 0x0010;
const WHITESPACE_BIT: u16 = 0x0100;

/// `unicode_cpt_flags` bits that the `qwen35` splitter reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Flags(u16);

impl Flags {
    pub(super) fn of(cpt: u32) -> Self {
        // The table opens at 0 and closes at 0x110000, so every codepoint
        // finds the range that holds it.
        let index = RANGES_FLAGS
            .partition_point(|&(start, _)| start <= cpt)
            .checked_sub(1)
            .expect("the first range starts at zero");
        let range = RANGES_FLAGS[index].1;
        let whitespace = if WHITESPACE.contains(&cpt) {
            WHITESPACE_BIT
        } else {
            0
        };
        Self(range | whitespace)
    }

    pub(super) fn is_number(self) -> bool {
        self.0 & NUMBER != 0
    }

    pub(super) fn is_letter(self) -> bool {
        self.0 & LETTER != 0
    }

    pub(super) fn is_accent_mark(self) -> bool {
        self.0 & ACCENT_MARK != 0
    }

    pub(super) fn is_whitespace(self) -> bool {
        self.0 & WHITESPACE_BIT != 0
    }

    /// `as_uint() != 0`: the codepoint belongs to some Unicode category.
    pub(super) fn is_classified(self) -> bool {
        self.0 != 0
    }
}

/// `unicode_tolower`: the simple lowercase mapping, or the codepoint itself.
pub(super) fn to_lower(cpt: u32) -> u32 {
    LOWERCASE
        .binary_search_by(|&(from, _)| from.cmp(&cpt))
        .map_or(cpt, |index| LOWERCASE[index].1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Environment variable naming the file to rewrite.
    const DUMP_ENV: &str = "ASH_DUMP_UNICODE_TABLES";
    const RANGES_HEADER: &str = "unicode_ranges_flags = {";
    const WHITESPACE_HEADER: &str = "unicode_set_whitespace = {";
    const LOWERCASE_HEADER: &str = "unicode_map_lowercase = {";
    const HEAD: &str = "// DO NOT EDIT MANUALLY.
//! Unicode codepoint tables behind the Qwen3.5 pre-tokenizer.
//!
//! Transcribed from `src/unicode-data.cpp` of the vendored llama.cpp
//! (llama-cpp-sys-4 0.12.0). The `tokenizer::unicode` tests compare this file
//! with that source; rewrite it with
//! `ASH_DUMP_UNICODE_TABLES=crates/ash-backend/src/tokenizer/unicode_data.rs`
//! `cargo test --locked -p honkbox-ash-backend --features ash-llm tokenizer::unicode`,
//! then `cargo fmt --all`.

/// `(first codepoint, flags)` range starts in ascending order; a codepoint
/// takes the flags of the last start at or below it. Bits are llama.cpp's
/// `unicode_cpt_flags` (`NUMBER` `0x02`, `LETTER` `0x04`, `SEPARATOR` `0x08`,
/// `ACCENT_MARK` `0x10`, ...).
pub(super) static RANGES_FLAGS: &[(u32, u16)] = &[";
    const WHITESPACE_HEAD: &str = "];\n\n/// Codepoints of `unicode_set_whitespace` (`\\s`).\npub(super) static WHITESPACE: &[u32] = &[";
    const LOWERCASE_HEAD: &str = "];\n\n/// `(codepoint, lowercase)` pairs of `unicode_map_lowercase`, ascending.\npub(super) static LOWERCASE: &[(u32, u32)] = &[";

    fn workspace() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// The vendored llama.cpp revision the committed tables transcribe.
    const VENDOR_DIR: &str = "llama-cpp-sys-4-0.12.0";
    const UNICODE_SOURCE: &str = "llama.cpp/src/unicode-data.cpp";

    /// `unicode-data.cpp` of the pinned vendored llama.cpp (`VENDOR_DIR`),
    /// when that checkout exists. Pinning matters: fetched scratch may also
    /// hold older vendor dirs (e.g. `llama-cpp-sys-4-0.11.0`) whose
    /// `unicode-data.cpp` must never be picked by first match. A vendor tree
    /// holding only another revision is a loud failure, not a silent skip.
    fn vendored() -> Option<std::io::Result<String>> {
        let dirs: Vec<PathBuf> = std::fs::read_dir(workspace().join("vendor"))
            .ok()?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with("llama-cpp-sys-4-"))
                    && path.join(UNICODE_SOURCE).is_file()
            })
            .collect();
        let pinned = dirs
            .iter()
            .find(|path| path.file_name().is_some_and(|name| name == VENDOR_DIR));
        let names: Vec<_> = dirs
            .iter()
            .map(|path| path.file_name().expect("vendor dir name").to_string_lossy())
            .collect();
        let hint = concat!(
            "vendor/ holds a llama-cpp-sys-4 dir that is not the pinned revision: re-derive ",
            "the unicode tables (ASH_DUMP_UNICODE_TABLES, see unicode_data.rs) and update ",
            "VENDOR_DIR and the fingerprint constants in `committed_tables_match_the_pinned_fingerprint`",
        );
        assert!(
            pinned.is_some() || dirs.is_empty(),
            "{hint}: found {names:?}"
        );
        Some(std::fs::read_to_string(pinned?.join(UNICODE_SOURCE)))
    }

    /// Rows of one C++ initializer list: `{0x.., 0x..},` or a bare `0x..,`.
    fn rows(source: &str, header: &str) -> Vec<Vec<u32>> {
        let body = source.split_once(header).expect("table header").1;
        let body = body.split_once("\n};").expect("table end").0;
        body.lines()
            .filter_map(|line| {
                let line = line.trim();
                if line.is_empty() || line.starts_with("//") {
                    return None;
                }
                let line = line
                    .trim_start_matches('{')
                    .trim_end_matches(',')
                    .trim_end_matches('}');
                Some(
                    line.split(',')
                        .map(|field| {
                            u32::from_str_radix(field.trim().trim_start_matches("0x"), 16)
                                .expect("hex field")
                        })
                        .collect(),
                )
            })
            .collect()
    }

    /// The committed module, rendered from the vendored tables.
    fn render(source: &str) -> String {
        let ranges = rows(source, RANGES_HEADER)
            .iter()
            .map(|row| format!("    (0x{:06x}, 0x{:04x}),", row[0], row[1]))
            .collect::<Vec<_>>()
            .join("\n");
        let whitespace = rows(source, WHITESPACE_HEADER)
            .iter()
            .map(|row| format!("    0x{:06x}_u32,", row[0]))
            .collect::<Vec<_>>()
            .join("\n");
        let lowercase = rows(source, LOWERCASE_HEADER)
            .iter()
            .map(|row| format!("    (0x{:06x}, 0x{:06x}),", row[0], row[1]))
            .collect::<Vec<_>>()
            .join("\n");
        [
            HEAD.to_owned(),
            ranges,
            WHITESPACE_HEAD.to_owned(),
            whitespace,
            LOWERCASE_HEAD.to_owned(),
            lowercase,
            "];\n".to_owned(),
        ]
        .join("\n")
    }

    /// Rewrite `unicode_data.rs` when `ASH_DUMP_UNICODE_TABLES` names a path.
    #[test]
    fn regenerate_unicode_tables() {
        let Some(path) = std::env::var_os(DUMP_ENV) else {
            return;
        };
        let source = vendored()
            .expect("vendored llama.cpp")
            .expect("read unicode-data.cpp");
        std::fs::write(Path::new(&path), render(&source)).expect("write unicode tables");
    }

    /// The committed tables are exactly the vendored ones.
    #[test]
    fn tables_match_the_vendored_source() {
        let Some(Ok(source)) = vendored() else {
            // No vendor checkout (it is fetched scratch): nothing to compare.
            return;
        };
        let committed =
            std::fs::read_to_string(workspace().join(file!()).with_file_name("unicode_data.rs"))
                .expect("committed tables");
        assert_eq!(render(&source), committed);
    }

    /// Entry counts and samples of the committed tables for `VENDOR_DIR`.
    /// Chosen over a sha256 of the table bytes because it needs no dependency
    /// and every expected value is readable straight from `unicode_data.rs`.
    const RANGES_FLAGS_LEN: usize = 3482;
    const WHITESPACE_LEN: usize = 25;
    const LOWERCASE_LEN: usize = 1433;
    const RANGES_FLAGS_SAMPLES: &[(usize, u32, u16)] = &[
        (0, 0x0000_0000, 0x0080),
        (984, 0x0000_0d46, 0x0010),
        (1977, 0x0000_4e00, 0x0004),
        (2484, 0x0001_01a0, 0x0040),
        (RANGES_FLAGS_LEN - 1, 0x0011_0000, 0x0000),
    ];
    const WHITESPACE_SAMPLES: &[(usize, u32)] = &[
        (0, 0x0000_0009),
        (12, 0x0000_2003),
        (WHITESPACE_LEN - 1, 0x0000_3000),
    ];
    const LOWERCASE_SAMPLES: &[(usize, u32, u32)] = &[
        (0, 0x0000_0041, 0x0000_0061),
        (469, 0x0000_10a0, 0x0000_2d00),
        (LOWERCASE_LEN - 1, 0x0001_e921, 0x0001_e943),
    ];

    /// A rev bump of the vendored llama.cpp must fail loudly here instead of
    /// silently passing: the fingerprint pins the consumed tables' sizes and
    /// sampled contents.
    #[test]
    fn committed_tables_match_the_pinned_fingerprint() {
        let hint = concat!(
            "vendored unicode tables changed: if the llama.cpp vendor rev was bumped on ",
            "purpose, re-dump them (ASH_DUMP_UNICODE_TABLES, see unicode_data.rs) and update ",
            "VENDOR_DIR and the fingerprint constants in this test",
        );
        assert_eq!(RANGES_FLAGS.len(), RANGES_FLAGS_LEN, "range count: {hint}");
        assert_eq!(WHITESPACE.len(), WHITESPACE_LEN, "whitespace count: {hint}");
        assert_eq!(LOWERCASE.len(), LOWERCASE_LEN, "lowercase count: {hint}");
        for &(index, first, flags) in RANGES_FLAGS_SAMPLES {
            assert_eq!(
                RANGES_FLAGS[index],
                (first, flags),
                "ranges[{index}]: {hint}"
            );
        }
        for &(index, cpt) in WHITESPACE_SAMPLES {
            assert_eq!(WHITESPACE[index], cpt, "whitespace[{index}]: {hint}");
        }
        for &(index, from, to) in LOWERCASE_SAMPLES {
            assert_eq!(LOWERCASE[index], (from, to), "lowercase[{index}]: {hint}");
        }
    }

    #[test]
    fn codepoint_classes_follow_the_unicode_tables() {
        let of = Flags::of;
        assert!(of(u32::from('a')).is_letter() && !of(u32::from('a')).is_number());
        assert!(of(u32::from('7')).is_number());
        assert!(of(0x0301).is_accent_mark() && !of(0x0301).is_letter());
        assert!(of(u32::from(' ')).is_whitespace());
        // NBSP is a separator category and a whitespace codepoint.
        assert!(of(0x00a0).is_whitespace() && of(0x00a0).is_classified());
        assert!(of(0x4e00).is_letter());
        // An unassigned codepoint still carries the UNDEFINED category.
        assert_eq!(of(0x0378).0, UNDEFINED);
        assert!(!Flags::default().is_classified());
    }

    #[test]
    fn lowercase_mapping_is_ascii_for_ascii() {
        assert_eq!(to_lower(u32::from('S')), u32::from('s'));
        assert_eq!(to_lower(u32::from('\'')), u32::from('\''));
        assert_eq!(to_lower(0x0100), 0x0101);
    }
}
