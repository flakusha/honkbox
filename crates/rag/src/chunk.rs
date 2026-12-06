//! Bounded, deterministic chunking: the parser and chunker versions an
//! index records, and the document bounds an ingest enforces.

use serde::{Deserialize, Serialize};

use crate::error::RagError;

/// Parser version: how document text is read before chunking (plain text,
/// no format detection). Part of the pipeline identity an index records.
pub const PARSER_VERSION: &str = "text-v1";

/// Chunker version. Bump it when the chunking algorithm changes, so an
/// existing index is rejected as stale instead of silently mixing two
/// chunkings.
pub const CHUNKER_VERSION: &str = "sentence-v1";

/// Longest chunk, in characters (the exact original substring, including
/// any whitespace inside it).
pub const MAX_CHUNK_CHARS: usize = 1200;

/// Longest document id.
pub const MAX_DOCUMENT_ID_CHARS: usize = 128;

/// Longest source reference.
pub const MAX_SOURCE_CHARS: usize = 1024;

/// Most documents one ingest accepts.
pub const MAX_DOCUMENTS: usize = 256;

/// Most characters one ingest accepts, summed over all documents.
pub const MAX_INGEST_CHARS: usize = 1 << 20;

/// Most chunks one index holds.
pub const MAX_CHUNKS: usize = 4096;

/// One source document handed to ingest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Document {
    /// Stable id, unique within the index; chunk ids are `<id>#<ordinal>`.
    pub id: String,
    /// Where the text came from (a URI, a path, a title): carried verbatim
    /// into every citation.
    pub source: String,
    /// Plain text.
    pub text: String,
}

/// A bounded text span of one document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// `<document id>#<ordinal>`, unique within the index.
    pub id: String,
    /// Id of the document this chunk belongs to.
    pub document_id: String,
    /// Source reference of the document.
    pub source: String,
    /// Position of the chunk within its document, from zero.
    pub ordinal: u32,
    /// Start of the chunk in the document text, in characters.
    pub char_start: usize,
    /// End of the chunk (exclusive), in characters.
    pub char_end: usize,
    /// The exact document substring `char_start..char_end`.
    pub text: String,
}

/// Chunk id of the `ordinal`-th chunk of `document_id`.
#[must_use]
pub fn chunk_id(document_id: &str, ordinal: u32) -> String {
    format!("{document_id}#{ordinal}")
}

/// Validate one document's id, source and text presence (the total text
/// size is bounded per ingest, not per document).
pub(crate) fn validate_document(document: &Document) -> Result<(), RagError> {
    let id = &document.id;
    if id.is_empty()
        || id.len() > MAX_DOCUMENT_ID_CHARS
        || id.contains('#')
        || id != id.trim()
        || id.chars().any(char::is_control)
    {
        return Err(RagError::InvalidDocument(format!(
            "id must be 1..={MAX_DOCUMENT_ID_CHARS} characters without `#`, control characters or surrounding whitespace, got {id:?}"
        )));
    }
    let source = &document.source;
    if source.is_empty() || source.len() > MAX_SOURCE_CHARS || source.chars().any(char::is_control)
    {
        return Err(RagError::InvalidDocument(format!(
            "{id}: source must be 1..={MAX_SOURCE_CHARS} characters without control characters"
        )));
    }
    if document.text.trim().is_empty() {
        return Err(RagError::InvalidDocument(format!(
            "{id}: text is required: at least one non-whitespace character"
        )));
    }
    Ok(())
}

/// Split `document` into chunks of at most [`MAX_CHUNK_CHARS`] characters.
///
/// Sentences end after `.`, `!` or `?` followed by whitespace, after a CJK
/// full stop, or at a line break. Consecutive sentences are packed while the
/// exact original substring stays within the bound; a sentence longer than
/// the bound is first split at whitespace, and a single word longer than the
/// bound is cut at the bound. Chunk text is never normalized or rewritten:
/// `text.char_start..char_end` addresses the document text.
#[must_use]
pub fn chunk_document(document: &Document) -> Vec<Chunk> {
    chunk_with_limit(document, MAX_CHUNK_CHARS)
}

fn chunk_with_limit(document: &Document, max_chars: usize) -> Vec<Chunk> {
    debug_assert!(max_chars > 0, "chunk limit must be positive");
    let text = &document.text;
    let mut merged: Vec<Span> = Vec::new();
    for sentence in sentences(text) {
        for unit in units(text, sentence, max_chars) {
            match merged.last_mut() {
                Some(last) if unit.end - last.start <= max_chars => {
                    last.end = unit.end;
                    last.end_byte = unit.end_byte;
                }
                _ => merged.push(unit),
            }
        }
    }
    merged
        .into_iter()
        .enumerate()
        .map(|(ordinal, span)| Chunk {
            id: chunk_id(&document.id, u32::try_from(ordinal).unwrap_or(u32::MAX)),
            document_id: document.id.clone(),
            source: document.source.clone(),
            ordinal: u32::try_from(ordinal).unwrap_or(u32::MAX),
            char_start: span.start,
            char_end: span.end,
            text: text[span.start_byte..span.end_byte].to_owned(),
        })
        .collect()
}

/// A trimmed span of the document text: `[start, end)` in characters and
/// `[start_byte, end_byte)` in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    start: usize,
    end: usize,
    start_byte: usize,
    end_byte: usize,
}

impl Span {
    fn len(self) -> usize {
        self.end - self.start
    }
}

fn is_terminator(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?')
}

fn is_fullwidth_terminator(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '…')
}

fn is_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

fn close(
    spans: &mut Vec<Span>,
    start: &mut Option<(usize, usize)>,
    end: &mut Option<(usize, usize)>,
) {
    if let (Some((start_char, start_byte)), Some((end_char, end_byte))) = (*start, *end) {
        spans.push(Span {
            start: start_char,
            end: end_char,
            start_byte,
            end_byte,
        });
    }
    *start = None;
    *end = None;
}

/// Sentence spans of `text`, trimmed, in order (empty text yields none).
fn sentences(text: &str) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut start: Option<(usize, usize)> = None;
    let mut end: Option<(usize, usize)> = None;
    let mut after_terminator = false;
    for (index, (byte, ch)) in text.char_indices().enumerate() {
        if ch.is_whitespace() {
            if after_terminator || is_line_break(ch) {
                close(&mut spans, &mut start, &mut end);
            }
            after_terminator = false;
            continue;
        }
        if start.is_none() {
            start = Some((index, byte));
        }
        end = Some((index + 1, byte + ch.len_utf8()));
        after_terminator = is_terminator(ch);
        if is_fullwidth_terminator(ch) {
            close(&mut spans, &mut start, &mut end);
            after_terminator = false;
        }
    }
    close(&mut spans, &mut start, &mut end);
    spans
}

/// Packing units for one sentence: the sentence itself when it fits, else
/// its words, with over-long words cut at `max_chars`.
fn units(text: &str, sentence: Span, max_chars: usize) -> Vec<Span> {
    if sentence.len() <= max_chars {
        return vec![sentence];
    }
    words(text, sentence)
        .into_iter()
        .flat_map(|word| hard_cut(text, word, max_chars))
        .collect()
}

/// Whitespace-separated runs of a span, in order.
fn words(text: &str, span: Span) -> Vec<Span> {
    let mut out = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for (offset, (byte, ch)) in text[span.start_byte..span.end_byte]
        .char_indices()
        .enumerate()
    {
        let absolute = span.start_byte + byte;
        if ch.is_whitespace() {
            if let Some((run_char, run_byte)) = run.take() {
                out.push(Span {
                    start: run_char,
                    end: span.start + offset,
                    start_byte: run_byte,
                    end_byte: absolute,
                });
            }
        } else if run.is_none() {
            run = Some((span.start + offset, absolute));
        }
    }
    if let Some((run_char, run_byte)) = run {
        out.push(Span {
            start: run_char,
            end: span.end,
            start_byte: run_byte,
            end_byte: span.end_byte,
        });
    }
    out
}

/// Cut one word into pieces of exactly `max_chars` characters (the last one
/// may be shorter). Character boundaries are always respected.
fn hard_cut(text: &str, word: Span, max_chars: usize) -> Vec<Span> {
    let mut out = Vec::new();
    let mut start = word.start;
    let mut start_byte = word.start_byte;
    let mut count = 0usize;
    for (byte, ch) in text[word.start_byte..word.end_byte].char_indices() {
        count += 1;
        if count == max_chars {
            let end_byte = word.start_byte + byte + ch.len_utf8();
            out.push(Span {
                start,
                end: start + count,
                start_byte,
                end_byte,
            });
            start += max_chars;
            start_byte = end_byte;
            count = 0;
        }
    }
    if count > 0 {
        out.push(Span {
            start,
            end: word.end,
            start_byte,
            end_byte: word.end_byte,
        });
    }
    out
}

#[cfg(test)]
mod tests;
