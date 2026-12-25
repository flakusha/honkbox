//! `tokenizer.ggml.pre = "tekken-num3"` pre-tokenizer.
//!
//! Port of the `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` regex expression in
//! `llama.cpp/src/llama-vocab.cpp` (80ca635e:460-466), evaluated on codepoints
//! with the `unicode_data` flag tables of [`super::unicode`]:
//! `[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
//! Pieces come back as byte ranges covering `text` in order.

use super::unicode::{Flags, OUT_OF_RANGE};
use std::ops::Range;

const CR: u32 = '\r' as u32;
const LF: u32 = '\n' as u32;
const SPACE: u32 = ' ' as u32;
const SLASH: u32 = '/' as u32;

/// Byte ranges of the pre-tokenizer pieces of `text`, in order.
pub(crate) fn split(text: &str) -> Vec<Range<usize>> {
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

/// Longest `upper_like* lower_like+` (or `upper_like+ lower_like*`) match at `from`.
fn longest_case(cpts: &[u32], flags: &[Flags], from: usize, upper_required: bool) -> Option<usize> {
    let upper_like =
        |c: u32, f: Flags| (f.is_letter() || f.is_accent_mark()) && !matches!(c, 0x61..=0x7A);
    let lower_like =
        |c: u32, f: Flags| (f.is_letter() || f.is_accent_mark()) && !matches!(c, 0x41..=0x5A);
    let mut run_end = from;
    while flags
        .get(run_end)
        .is_some_and(|f| f.is_letter() || f.is_accent_mark())
    {
        run_end += 1;
    }
    for end in (from + 1..=run_end).rev() {
        for split in from..=end {
            if upper_required && split == from {
                continue;
            }
            if !upper_required && split == end {
                continue;
            }
            if cpts[from..split]
                .iter()
                .zip(&flags[from..split])
                .all(|(&c, &f)| upper_like(c, f))
                && cpts[split..end]
                    .iter()
                    .zip(&flags[split..end])
                    .all(|(&c, &f)| lower_like(c, f))
            {
                return Some(end);
            }
        }
    }
    None
}

fn split_points(cpts: &[u32], flags: &[Flags]) -> Vec<Range<usize>> {
    let end = cpts.len();
    let cpt_at = |pos: usize| cpts.get(pos).copied().unwrap_or(OUT_OF_RANGE);
    let flags_at = |pos: usize| flags.get(pos).copied().unwrap_or_default();
    let word = |f: Flags| f.is_whitespace() || f.is_letter() || f.is_accent_mark() || f.is_number();
    let leader = |c: u32, f: Flags| c != CR && c != LF && !f.is_letter() && !f.is_number();
    let punct = |c: u32, f: Flags| c != OUT_OF_RANGE && !word(f) && f.is_classified();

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

        // Alternatives 1 & 2: optional leader + case-shaped letter/mark run.
        let mut matched = false;
        for upper_required in [false, true] {
            let with_leader = pos + 1 < end && leader(cpt, current);
            for from in [pos + usize::from(with_leader), pos] {
                if from == pos || with_leader {
                    if let Some(next) = longest_case(cpts, flags, from, upper_required) {
                        pos = next;
                        add(&mut pieces, pos);
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                break;
            }
        }
        if matched {
            continue;
        }

        // Regex alternative 3: `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
        // (right-aligned groups of three digits).
        if current.is_number() {
            let mut run_end = pos;
            while flags_at(run_end).is_number() {
                run_end += 1;
            }
            let group = (run_end - pos) % 3;
            pos += if group == 0 { 3 } else { group };
            add(&mut pieces, pos);
            continue;
        }

        // Regex alternative 5: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        let scan = if cpt == SPACE { pos + 1 } else { pos };
        if punct(cpt_at(scan), flags_at(scan)) {
            pos = scan;
            while punct(cpt_at(pos), flags_at(pos)) {
                pos += 1;
            }
            while matches!(cpt_at(pos), CR | LF | SLASH) {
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
        // Regex alternative 6: `\s*[\r\n]+`
        if last_line_break_end > 0 {
            pos = last_line_break_end;
            add(&mut pieces, pos);
        // Regex alternative 7: `\s+(?!\S)`
        } else if whitespaces > 1 && cpt_at(pos + whitespaces) != OUT_OF_RANGE {
            pos += whitespaces - 1;
            add(&mut pieces, pos);
        // Regex alternative 8: `\s+`
        } else if whitespaces > 0 {
            pos += whitespaces;
            add(&mut pieces, pos);
        } else {
            // Unclassified codepoint: emit one character to guarantee progress.
            pos += 1;
            add(&mut pieces, pos);
        }
    }
    pieces
}

/// Decode the pieces of `text` for the shared byte-level BPE encoder.
pub(super) fn pieces(text: &str) -> Vec<String> {
    split(text)
        .into_iter()
        .map(|range| text[range].to_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(text: &str) -> Vec<String> {
        split(text)
            .into_iter()
            .map(|range| text[range].to_owned())
            .collect()
    }

    #[test]
    fn right_aligned_number_groups() {
        assert_eq!(parts("1234567"), ["1", "234", "567"]);
        assert_eq!(parts("123456"), ["123", "456"]);
        assert_eq!(parts("42"), ["42"]);
        assert_eq!(parts("a12345"), ["a", "12", "345"]);
    }

    #[test]
    fn case_splitting_with_leader() {
        assert_eq!(parts("Hello"), [" Hello"]);
        assert_eq!(parts("HelloWorld"), [" Hello", "World"]);
        assert_eq!(parts("ABCdef"), ["ABCdef"]);
        assert_eq!(parts("camelCase"), ["camel", "Case"]);
    }

    #[test]
    fn punctuation_and_whitespace() {
        assert_eq!(parts("hi, world!"), ["hi", ",", " world", "!"]);
        assert_eq!(parts("a  b"), ["a", " ", " b"]);
        assert_eq!(parts("a\n\nb"), ["a\n\n", "b"]);
    }
}
