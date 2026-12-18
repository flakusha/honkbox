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

    /// `unicode-data.cpp` of the pinned vendored llama.cpp
    /// (`llama-cpp-sys-4-0.12.0`, the rev the committed tables transcribe),
    /// when that checkout exists. Pinning matters: fetched scratch may also
    /// hold older vendor dirs (e.g. `llama-cpp-sys-4-0.11.0`) whose
    /// `llama.cpp/src/unicode-data.cpp` must never be picked by first match.
    fn vendored() -> Option<std::io::Result<String>> {
        let dir = std::fs::read_dir(workspace().join("vendor"))
            .ok()?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .is_some_and(|name| name == "llama-cpp-sys-4-0.12.0")
                    && path.join("llama.cpp/src/unicode-data.cpp").is_file()
            })?;
        Some(std::fs::read_to_string(
            dir.join("llama.cpp/src/unicode-data.cpp"),
        ))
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
