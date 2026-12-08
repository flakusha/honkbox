//! GGUF gpt2 byte-BPE vocabulary: the `tokenizer.ggml.*` arrays of a Qwen3.5
//! GGUF on the shared [`ByteBpe`] core.
//!
//! The rules are those of the llama.cpp gpt2 vocabulary loader and tokenizer
//! (`llama-vocab.cpp`, `unicode.cpp` of the vendored llama.cpp, llama-cpp-sys-4
//! 0.12.0). Tokens are ID-ordered and byte-encoded; an empty piece is renamed
//! `[EMPTY_<id>]`; a merge row `"<left> <right>"` splits at the first space
//! after its leading character and ranks its pair by row; a repeated pair
//! keeps its first rank. Raw text is tokenized by partitioning special pieces
//! out first (longest first), splitting what remains with the [`super::qwen35`]
//! pre-tokenizer and applying ranked merges to every piece. A merged symbol
//! missing from the vocabulary resolves to the one-character token of each of
//! its bytes; bytes without one are dropped.

use super::qwen35;
use super::{ByteBpe, TokenizerError, malformed};
use std::collections::HashMap;
use std::ops::Range;

/// GGUF `tokenizer.ggml.token_type` classes (`llama_token_type` 1-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    /// Ordinary vocabulary piece.
    Normal,
    /// Unknown-token placeholder.
    Unknown,
    /// Control token such as `<|im_end|>`: matched only when specials are
    /// parsed and rendered as nothing otherwise.
    Control,
    /// Caller-defined piece matched before ordinary text and rendered verbatim.
    UserDefined,
    /// Piece that must not be produced.
    Unused,
    /// `<0xXX>` byte piece.
    Byte,
}

impl TokenType {
    /// Map a GGUF `token_type` value (`llama_token_type`).
    pub fn from_gguf(id: i32) -> Option<Self> {
        match id {
            1 => Some(Self::Normal),
            2 => Some(Self::Unknown),
            3 => Some(Self::Control),
            4 => Some(Self::UserDefined),
            5 => Some(Self::Unused),
            6 => Some(Self::Byte),
            _ => None,
        }
    }

    /// Whether llama.cpp partitions this piece out of raw text (its special
    /// token cache): control, user-defined and unknown pieces.
    fn matches_text(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined | Self::Unknown)
    }
}

/// Caller-supplied GGUF vocabulary arrays. IDs are positional indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeAsset {
    /// `tokenizer.ggml.tokens`: pieces in ID order, byte-encoded.
    pub tokens: Vec<String>,
    /// `tokenizer.ggml.merges`: rows in rank order.
    pub merges: Vec<String>,
    /// `tokenizer.ggml.token_type`: one class per ID; empty when absent.
    pub token_types: Vec<TokenType>,
}

impl BpeAsset {
    /// A vocabulary whose every token is ordinary.
    pub fn new(tokens: Vec<String>, merges: Vec<String>) -> Self {
        Self {
            tokens,
            merges,
            token_types: Vec::new(),
        }
    }
}

/// One stretch of raw text or one special token inside the input.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Fragment {
    Text(Range<usize>),
    Token(u32, Range<usize>),
}

impl ByteBpe {
    /// Build the core from GGUF arrays (module docs for the rules).
    pub(super) fn from_gguf(asset: BpeAsset) -> Result<Self, TokenizerError> {
        if asset.tokens.is_empty() {
            return Err(malformed("vocab is empty"));
        }
        if !asset.token_types.is_empty() && asset.token_types.len() < asset.tokens.len() {
            return Err(malformed(format!(
                "token_type has {} entries for {} tokens",
                asset.token_types.len(),
                asset.tokens.len()
            )));
        }
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(asset.tokens.len());
        let mut reverse: HashMap<u32, String> = HashMap::with_capacity(asset.tokens.len());
        for (index, token) in asset.tokens.into_iter().enumerate() {
            let id = u32::try_from(index).map_err(|_| malformed("vocab exceeds u32 ids"))?;
            let token = if token.is_empty() {
                format!("[EMPTY_{id}]")
            } else {
                token
            };
            // llama.cpp's `token_to_id[word] = i`: a repeated piece resolves
            // to its last ID.
            vocab.insert(token.clone(), id);
            reverse.insert(id, token);
        }
        let mut ranks: HashMap<(String, String), u32> = HashMap::with_capacity(asset.merges.len());
        for (index, row) in asset.merges.iter().enumerate() {
            let rank = u32::try_from(index).map_err(|_| malformed("too many merge pairs"))?;
            // `llama-vocab.cpp`: `*word ? strchr(word + 1, ' ') : nullptr`.
            // Search bytes after index 0 because a leading multi-byte piece
            // (such as `Ġ`) has no UTF-8 boundary at byte 1; `b' '` itself
            // is always a UTF-8 boundary.
            let pair = match row
                .as_bytes()
                .get(1..)
                .and_then(|rest| rest.iter().position(|&byte| byte == b' '))
                .map(|at| at + 1)
            {
                Some(sep) => (row[..sep].to_owned(), row[sep + 1..].to_owned()),
                None => (String::new(), String::new()),
            };
            ranks.entry(pair).or_insert(rank);
        }
        let mut specials: Vec<(u32, String, TokenType)> = asset
            .token_types
            .iter()
            .enumerate()
            .filter(|(_, kind)| kind.matches_text())
            .filter_map(|(index, kind)| {
                let id = u32::try_from(index).ok()?;
                let text = reverse.get(&id)?.clone();
                Some((id, text, *kind))
            })
            .collect();
        // llama.cpp sorts its special-token cache by descending text length.
        specials.sort_by_key(|(_, text, _)| std::cmp::Reverse(text.len()));
        let alphabet = super::byte_alphabet();
        let byte_tokens: HashMap<char, u32> = alphabet
            .keys()
            .filter_map(|character| {
                vocab
                    .get(&character.to_string())
                    .map(|id| (*character, *id))
            })
            .collect();
        Ok(Self {
            vocab,
            ranks,
            reverse,
            byte_tokens,
            alphabet,
            end_of_word: None,
            kinds: Some(asset.token_types),
            specials: Some(specials),
        })
    }

    /// Whether this core was built from GGUF arrays.
    pub(super) fn is_gguf(&self) -> bool {
        self.kinds.is_some()
    }

    /// Encode raw text the way llama.cpp tokenizes a gpt2 vocabulary.
    ///
    /// Control and unknown pieces are matched only when `parse_control` is
    /// set (llama.cpp `parse_special`); user-defined and byte pieces are
    /// always partitioned out first.
    pub(super) fn encode_typed(
        &self,
        text: &str,
        parse_control: bool,
    ) -> Result<(Vec<u32>, Vec<Range<usize>>), TokenizerError> {
        let mut fragments = vec![Fragment::Text(0..text.len())];
        for (id, special, kind) in self.specials.as_deref().unwrap_or_default() {
            if !parse_control && matches!(kind, TokenType::Control | TokenType::Unknown) {
                continue;
            }
            let mut split = Vec::new();
            for fragment in &fragments {
                match fragment {
                    Fragment::Token(id, span) => split.push(Fragment::Token(*id, span.clone())),
                    Fragment::Text(range) => {
                        let mut base = range.start;
                        let mut rest = &text[range.clone()];
                        while let Some(at) = rest.find(special.as_str()) {
                            if at > 0 {
                                split.push(Fragment::Text(base..base + at));
                            }
                            split.push(Fragment::Token(*id, base + at..base + at + special.len()));
                            base += at + special.len();
                            rest = &rest[at + special.len()..];
                        }
                        if !rest.is_empty() {
                            split.push(Fragment::Text(base..base + rest.len()));
                        }
                    }
                }
            }
            fragments = split;
        }
        let mut ids = Vec::new();
        let mut spans = Vec::new();
        for fragment in &fragments {
            match fragment {
                Fragment::Token(id, span) => {
                    ids.push(*id);
                    spans.push(span.clone());
                }
                Fragment::Text(range) => {
                    let text = &text[range.clone()];
                    for piece in qwen35::split(text) {
                        let mut cursor = 0;
                        for (token, length) in self.bpe(&text[piece.clone()]) {
                            let at = piece.start + cursor;
                            cursor += length;
                            match self.vocab.get(&token) {
                                Some(&id) => {
                                    ids.push(id);
                                    spans.push(range.start + at..range.start + at + length);
                                }
                                None => self.fallback_rows(
                                    &token,
                                    range.start + at,
                                    &mut ids,
                                    &mut spans,
                                ),
                            }
                        }
                    }
                }
            }
        }
        Ok((ids, spans))
    }

    /// llama.cpp `text_to_token` after the merges: a symbol absent from the
    /// vocabulary resolves to the one-character token of each of its
    /// byte-alphabet source bytes; bytes without such a token are dropped.
    /// Every encoded character stands for one source byte, so it keeps that
    /// byte's span.
    fn fallback_rows(
        &self,
        token: &str,
        at: usize,
        ids: &mut Vec<u32>,
        spans: &mut Vec<Range<usize>>,
    ) {
        for (source, character) in token.chars().enumerate() {
            if let Some(&id) = self.byte_tokens.get(&character) {
                ids.push(id);
                spans.push(at + source..at + source + 1);
            }
        }
    }

    fn kind(&self, id: u32) -> Option<TokenType> {
        usize::try_from(id)
            .ok()
            .and_then(|index| self.kinds.as_ref()?.get(index).copied())
    }

    /// llama.cpp `token_to_piece` for a gpt2 vocabulary, specials off: the
    /// pieces of `ids` as the bytes its detokenizer concatenates.
    pub(super) fn decode_typed(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = Vec::new();
        for &id in ids {
            let token = self.reverse.get(&id).ok_or(TokenizerError::UnknownId(id))?;
            match self.kind(id) {
                // Control, unknown and unused pieces render nothing;
                // user-defined pieces render verbatim.
                Some(TokenType::Control | TokenType::Unknown | TokenType::Unused) => {}
                Some(TokenType::UserDefined) => out.extend_from_slice(token.as_bytes()),
                Some(TokenType::Byte) => {
                    let byte = token
                        .get(3..5)
                        .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                        .ok_or_else(|| malformed(format!("byte token is not <0xXX>: {token}")))?;
                    out.push(byte);
                }
                // `llama_decode_text`: each codepoint maps back through the
                // byte alphabet; one outside it renders as `[UNK_BYTE_0x…]`.
                _ => {
                    for character in token.chars() {
                        match self.alphabet.get(&character) {
                            Some(&byte) => out.push(byte),
                            None => {
                                out.extend_from_slice(b"[UNK_BYTE_0x");
                                let mut utf8 = [0; 4];
                                for &byte in character.encode_utf8(&mut utf8).as_bytes() {
                                    out.push(HEX[usize::from(byte >> 4)]);
                                    out.push(HEX[usize::from(byte & 0x0f)]);
                                }
                                out.push(b']');
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{BpeAsset, TokenType};
    use crate::tokenizer::{
        PreTokenizer, SpecialTokenMeta, Tokenizer, TokenizerError, TokenizerMetadata,
    };

    /// Byte-encoded space (GPT-2 byte alphabet).
    const SPACE: &str = "\u{0120}";

    fn tokenizer(
        tokens: &[&str],
        merges: &[&str],
        types: &[TokenType],
        specials: &[(&str, u32)],
    ) -> Tokenizer {
        let asset = BpeAsset {
            tokens: tokens.iter().map(|token| (*token).to_owned()).collect(),
            merges: merges.iter().map(|row| (*row).to_owned()).collect(),
            token_types: types.to_vec(),
        };
        let metadata = TokenizerMetadata {
            specials: specials
                .iter()
                .map(|(name, id)| SpecialTokenMeta {
                    name: (*name).to_owned(),
                    id: *id,
                })
                .collect(),
            ..TokenizerMetadata::default()
        };
        Tokenizer::qwen35_bpe(asset, metadata).expect("gguf byte-BPE tokenizer")
    }

    fn ids(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
        tokenizer.encode(text, 1 << 16).expect("encode").ids
    }

    #[test]
    fn merges_follow_row_rank_then_leftmost_occurrence() {
        let tokenizer = tokenizer(&["a", "b", "c", "ab", "bc"], &["b c", "a b"], &[], &[]);
        // `b c` ranks before `a b`, so the right pair merges first.
        assert_eq!(ids(&tokenizer, "abc"), [0, 4]);
        let encoded = tokenizer.encode("aab", 1 << 16).expect("encode");
        assert_eq!(encoded.ids, [0, 3]);
        assert_eq!(
            encoded
                .spans
                .iter()
                .map(|span| (span.start, span.end))
                .collect::<Vec<_>>(),
            [(0, 1), (1, 3)]
        );
    }

    #[test]
    fn multibyte_leading_merge_rows_split_at_the_ascii_space() {
        let space_a = format!("{SPACE}a");
        let merge = format!("{SPACE} a");
        let tokenizer = tokenizer(&[SPACE, "a", &space_a], &[&merge], &[], &[]);
        assert_eq!(ids(&tokenizer, " a"), [2]);
        assert_eq!(tokenizer.decode(&[2]).expect("decode"), " a");
    }

    #[test]
    fn qwen35_split_keeps_the_leading_space_with_the_word_and_digits_apart() {
        // The byte-encoded space "Ġ" has no token: its bytes drop, and the
        // remaining token keeps the byte span of its digit.
        let digits = tokenizer(&["1", "2", "a", "b"], &[], &[], &[]);
        let encoded = digits.encode("a 1 2", 1 << 16).expect("encode");
        assert_eq!(encoded.ids, [2, 0, 1], "a, then one token per digit");
        assert_eq!(
            encoded
                .spans
                .iter()
                .map(|span| (span.start, span.end))
                .collect::<Vec<_>>(),
            [(0, 1), (2, 3), (4, 5)]
        );
        let space = tokenizer(&[SPACE], &[], &[], &[]);
        assert_eq!(ids(&space, " "), [0]);
        assert_eq!(space.decode(&[0]).expect("decode"), " ");
    }

    #[test]
    fn uncovered_symbols_fall_back_to_one_character_byte_tokens() {
        // A merged symbol absent from the vocab resolves to the byte-alphabet
        // token of each of its source bytes (llama.cpp byte fallback); a byte
        // without such a token is dropped.
        let vocab = tokenizer(&[SPACE, "a"], &[&format!("{SPACE} a")], &[], &[]);
        // " a" pre-splits as one piece and BPE merges Ġ+a into "Ġa", which is
        // not in the vocab; the fallback emits the two base byte tokens.
        let encoded = vocab.encode(" a", 1 << 16).expect("encode");
        assert_eq!(encoded.ids, [0, 1]);
        assert_eq!(
            encoded
                .spans
                .iter()
                .map(|span| (span.start, span.end))
                .collect::<Vec<_>>(),
            [(0, 1), (1, 2)]
        );
        // A byte whose byte-alphabet char is not in the vocab is dropped.
        let partial = tokenizer(&["a"], &[&format!("{SPACE} a")], &[], &[]);
        let encoded = partial.encode(" a", 1 << 16).expect("encode");
        assert_eq!(encoded.ids, [0]);
        assert_eq!(encoded.spans, [1..2]);
    }

    #[test]
    fn specials_are_partitioned_longest_first() {
        let tokenizer = tokenizer(
            &["<e>", "<eos>", "x"],
            &[],
            &[TokenType::Control, TokenType::Control, TokenType::Normal],
            &[("eos", 1)],
        );
        // Control pieces are plain text unless specials are parsed; their
        // uncovered pieces drop.
        assert_eq!(ids(&tokenizer, "x<eos>x<e>"), [2, 2]);
        let parsed = tokenizer
            .encode_with_specials("x<eos>x<e>", 1 << 16)
            .expect("encode with specials");
        assert_eq!(parsed.ids, [2, 1, 2, 0]);
        assert_eq!(
            parsed
                .spans
                .iter()
                .map(|span| span.end - span.start)
                .collect::<Vec<_>>(),
            [1, 5, 1, 3]
        );
        assert_eq!(tokenizer.decode(&[2, 1, 2]).expect("decode"), "xx");
    }

    #[test]
    fn user_defined_pieces_always_match_and_render_verbatim() {
        let tokenizer = tokenizer(
            &["x", "<tool>"],
            &[],
            &[TokenType::Normal, TokenType::UserDefined],
            &[],
        );
        assert_eq!(ids(&tokenizer, "<tool>x"), [1, 0]);
        assert_eq!(tokenizer.decode(&[1]).expect("decode"), "<tool>");
    }

    #[test]
    fn multi_byte_text_round_trips_through_the_byte_alphabet() {
        let tokenizer = tokenizer(&["Ã", "©"], &[], &[], &[]);
        // "é" is 0xC3 0xA9: two byte-encoded symbols, each in the vocabulary.
        assert_eq!(ids(&tokenizer, "é"), [0, 1]);
        // One token alone carries a partial codepoint.
        assert_eq!(tokenizer.decode_bytes(&[0]).expect("decode bytes"), [0xc3]);
        assert_eq!(tokenizer.decode(&[0, 1]).expect("decode"), "é");
    }

    #[test]
    fn a_codepoint_outside_the_byte_alphabet_renders_its_bytes() {
        let tokenizer = tokenizer(&["\u{80}x"], &[], &[], &[]);
        assert_eq!(
            tokenizer.decode(&[0]).expect("decode"),
            "[UNK_BYTE_0xc280]x"
        );
    }

    #[test]
    fn merge_rows_without_a_space_and_repeated_pairs_are_admitted() {
        let merged = tokenizer(&["a", "b", "ab"], &["ab", "a b", "a b"], &[], &[]);
        // The space-less row ranks the empty pair; the first `a b` rank wins.
        assert_eq!(ids(&merged, "ab"), [2]);
        let bare = tokenizer(&["a", "b"], &["ab"], &[], &[]);
        assert_eq!(ids(&bare, "ab"), [0, 1]);
    }

    #[test]
    fn empty_pieces_are_renamed() {
        let tokenizer = tokenizer(&["", "a"], &[], &[], &[]);
        assert_eq!(tokenizer.decode(&[0]).expect("decode"), "[EMPTY_0]");
    }

    #[test]
    fn mistyped_assets_are_named_failures() {
        let short = Tokenizer::qwen35_bpe(
            BpeAsset {
                tokens: vec!["a".to_owned(), "b".to_owned()],
                merges: Vec::new(),
                token_types: vec![TokenType::Normal],
            },
            TokenizerMetadata::default(),
        );
        assert_eq!(
            short.err(),
            Some(TokenizerError::MalformedAsset(
                "token_type has 1 entries for 2 tokens".to_owned()
            ))
        );
        let empty = Tokenizer::qwen35_bpe(
            BpeAsset::new(Vec::new(), Vec::new()),
            TokenizerMetadata::default(),
        );
        assert_eq!(
            empty.err(),
            Some(TokenizerError::MalformedAsset("vocab is empty".to_owned()))
        );
        // llama.cpp maps a repeated piece to its last ID instead of refusing it.
        let repeated = Tokenizer::qwen35_bpe(
            BpeAsset::new(
                vec!["a".to_owned(), "b".to_owned(), "a".to_owned()],
                Vec::new(),
            ),
            TokenizerMetadata::default(),
        )
        .expect("a repeated piece is admitted");
        assert_eq!(ids(&repeated, "a"), [2]);
        assert_eq!(repeated.decode(&[0, 1, 2]).expect("decode"), "aba");
        let mut metadata = TokenizerMetadata::default();
        metadata.pre_tokenizer = Some(PreTokenizer::Unicode);
        let override_rejected =
            Tokenizer::qwen35_bpe(BpeAsset::new(vec!["a".to_owned()], Vec::new()), metadata);
        assert_eq!(
            override_rejected.err(),
            Some(TokenizerError::UnsupportedField("pre_tokenizer".to_owned()))
        );
    }

    #[test]
    fn unknown_ids_and_undeclared_specials_are_named_failures() {
        let tokenizer = tokenizer(&["x"], &[], &[], &[]);
        assert_eq!(
            tokenizer.decode(&[7]).err(),
            Some(TokenizerError::UnknownId(7))
        );
        let mut metadata = TokenizerMetadata::default();
        metadata.specials.push(SpecialTokenMeta {
            name: "eos".to_owned(),
            id: 9,
        });
        let asset = BpeAsset::new(vec!["x".to_owned()], Vec::new());
        assert_eq!(
            Tokenizer::qwen35_bpe(asset, metadata).err(),
            Some(TokenizerError::MismatchedField("eos".to_owned()))
        );
    }
}
