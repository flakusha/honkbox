//! `tokenizer.ggml.pre = "qwen35"` pre-tokenizer.
//!
//! A line-for-line port of `unicode_regex_split_custom_qwen35` in the
//! vendored `llama.cpp/src/unicode.cpp` (llama-cpp-sys-4 0.12.0), run the way
//! `unicode_regex_split` runs it: on the codepoints of the text with one
//! window covering the whole input. The regex it stands for is
//! `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
//! Pieces come back as byte ranges that cover the whole input in order.

use super::unicode::{Flags, OUT_OF_RANGE, to_lower};
use std::ops::Range;

const CR: u32 = '\r' as u32;
const LF: u32 = '\n' as u32;
const SPACE: u32 = ' ' as u32;
const APOSTROPHE: u32 = '\'' as u32;

/// Byte ranges of the pre-tokenizer pieces of `text`, in order.
pub(super) fn split(text: &str) -> Vec<Range<usize>> {
    let cpts: Vec<u32> = text.chars().map(u32::from).collect();
    let flags: Vec<Flags> = cpts.iter().map(|&cpt| Flags::of(cpt)).collect();
    let boundaries: Vec<usize> = text
        .char_indices()
        .map(|(at, _)| at)
        .chain(std::iter::once(text.len()))
        .collect();
    split_points(&cpts, &flags)
        .into_iter()
        .map(|range| boundaries[range.start]..boundaries[range.end])
        .collect()
}

/// The splitter over codepoint indices; `flags[i]` classifies `cpts[i]`.
fn split_points(cpts: &[u32], flags: &[Flags]) -> Vec<Range<usize>> {
    let end = cpts.len();
    let cpt_at = |pos: usize| cpts.get(pos).copied().unwrap_or(OUT_OF_RANGE);
    let flags_at = |pos: usize| flags.get(pos).copied().unwrap_or_default();
    let word = |flags: Flags| {
        flags.is_whitespace() || flags.is_letter() || flags.is_accent_mark() || flags.is_number()
    };
    // Every rule leaves the cursor on the end of the piece it just closed,
    // so a piece always starts at the previous end (`_prev_end` upstream).
    let mut pieces = Vec::new();
    let mut prev_end = 0;
    let mut add = |pieces: &mut Vec<Range<usize>>, end: usize| {
        if end > prev_end {
            pieces.push(prev_end..end);
        }
        prev_end = end;
    };
    let mut pos = 0;
    while pos < end {
        let cpt = cpts[pos];
        let current = flags[pos];

        // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == APOSTROPHE && pos + 1 < end {
            let next = char::from_u32(to_lower(cpts[pos + 1])).expect("mapped codepoint");
            if matches!(next, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add(&mut pieces, pos);
                continue;
            }
            if pos + 2 < end {
                let after = char::from_u32(to_lower(cpts[pos + 2])).expect("mapped codepoint");
                if (next == 'r' && after == 'e')
                    || (next == 'v' && after == 'e')
                    || (next == 'l' && after == 'l')
                {
                    pos += 3;
                    add(&mut pieces, pos);
                    continue;
                }
            }
        }

        // regex: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !matches!(cpt, CR | LF)
            && !current.is_number()
            && (current.is_letter()
                || current.is_accent_mark()
                || flags_at(pos + 1).is_accent_mark()
                || flags_at(pos + 1).is_letter())
        {
            pos += 1;
            while flags_at(pos).is_letter() || flags_at(pos).is_accent_mark() {
                pos += 1;
            }
            add(&mut pieces, pos);
            continue;
        }

        // regex: \p{N}
        if current.is_number() {
            pos += 1;
            add(&mut pieces, pos);
            continue;
        }

        // regex: <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let mut scanned = if cpt == SPACE {
            flags_at(pos + 1)
        } else {
            current
        };
        if !word(scanned) && current.is_classified() {
            pos += usize::from(cpt == SPACE);
            while !word(scanned) && scanned.is_classified() {
                pos += 1;
                scanned = flags_at(pos);
            }
            while matches!(cpt_at(pos), CR | LF) {
                pos += 1;
            }
            add(&mut pieces, pos);
            continue;
        }

        let mut whitespaces = 0;
        let mut last_line_break_end = 0;
        while flags_at(pos + whitespaces).is_whitespace() {
            if matches!(cpt_at(pos + whitespaces), CR | LF) {
                last_line_break_end = pos + whitespaces + 1;
            }
            whitespaces += 1;
        }

        // regex: \s*[\r\n]+
        if last_line_break_end > 0 {
            pos = last_line_break_end;
            add(&mut pieces, pos);
        // regex: \s+(?!\S)
        } else if whitespaces > 1 && cpt_at(pos + whitespaces) != OUT_OF_RANGE {
            pos += whitespaces - 1;
            add(&mut pieces, pos);
        // regex: \s+
        } else if whitespaces > 0 {
            pos += whitespaces;
            add(&mut pieces, pos);
        // no matches
        } else {
            pos += 1;
            add(&mut pieces, pos);
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::split;

    fn pieces(text: &str) -> Vec<&str> {
        split(text)
            .iter()
            .map(|range| &text[range.clone()])
            .collect()
    }

    #[test]
    fn words_take_the_leading_space_and_contractions_split() {
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(
            pieces("don't we're I'll you've it's I'd"),
            [
                "don", "'t", " we", "'re", " I", "'ll", " you", "'ve", " it", "'s", " I", "'d"
            ]
        );
        assert_eq!(pieces("CAN'T"), ["CAN", "'T"]);
    }

    #[test]
    fn digits_stay_single_and_punctuation_takes_one_leading_space() {
        // A space joins only a following letter run; digits stay single.
        assert_eq!(pieces("a 12, b."), ["a", " ", "1", "2", ",", " b", "."]);
        assert_eq!(pieces("你好 world"), ["你好", " world"]);
    }

    #[test]
    fn newline_runs_and_trailing_whitespace_follow_the_whitespace_rules() {
        assert_eq!(pieces("a\r\nb"), ["a", "\r\n", "b"]);
        assert_eq!(pieces("a  b"), ["a", " ", " b"]);
        assert_eq!(pieces("  a "), [" ", " a", " "]);
        assert_eq!(pieces("x\n\n\ny"), ["x", "\n\n\n", "y"]);
    }

    #[test]
    fn a_non_letter_joins_the_following_letter_run_and_empty_text_has_no_piece() {
        // The optional `[^\r\n\p{L}\p{N}]` prefix takes any such codepoint,
        // classified or not; one followed by a non-letter joins its own run.
        assert_eq!(pieces("a🙂b"), ["a", "🙂b"]);
        assert_eq!(pieces("a🙂."), ["a", "🙂."]);
        assert_eq!(pieces("").len(), 0);
        assert_eq!(split("").len(), 0);
    }
}
