//! Chunk determinism, bounds, offsets and the no-normalization rule.

use super::{Document, MAX_CHUNK_CHARS, chunk_document, chunk_with_limit, validate_document};

fn document(text: &str) -> Document {
    Document {
        id: "doc".to_owned(),
        source: "mem://doc".to_owned(),
        text: text.to_owned(),
    }
}

#[test]
fn short_text_is_one_trimmed_chunk() {
    let chunks = chunk_document(&document("  Hello world. Second one.  "));
    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    assert_eq!(chunk.text, "Hello world. Second one.");
    assert_eq!(chunk.char_start, 2);
    assert_eq!(chunk.char_end, 26);
    assert_eq!(chunk.id, "doc#0");
    assert_eq!(chunk.ordinal, 0);
    assert_eq!(chunk.document_id, "doc");
    assert_eq!(chunk.source, "mem://doc");
}

#[test]
fn chunking_is_deterministic() {
    let text =
        "First sentence here. Second one follows! Is this a question? Yes.\nNew line starts.";
    assert_eq!(
        chunk_document(&document(text)),
        chunk_document(&document(text))
    );
}

#[test]
fn no_chunk_exceeds_the_limit_and_text_is_verbatim() {
    let text = format!(
        "{}{} {}",
        "λ is a two-byte letter. ".repeat(400),
        "x".repeat(5000),
        "trailing words after the long word."
    );
    let chars: Vec<char> = text.chars().collect();
    let chunks = chunk_document(&document(&text));
    assert!(chunks.len() > 1);
    for chunk in &chunks {
        assert!(chunk.text.chars().count() <= MAX_CHUNK_CHARS);
        assert!(chunk.text.starts_with(|ch: char| !ch.is_whitespace()));
        assert!(chunk.text.ends_with(|ch: char| !ch.is_whitespace()));
        let original: String = chars[chunk.char_start..chunk.char_end].iter().collect();
        assert_eq!(chunk.text, original);
    }
    let ordinals: Vec<u32> = chunks.iter().map(|chunk| chunk.ordinal).collect();
    let expected: Vec<u32> = (0..chunks.len())
        .map(|position| u32::try_from(position).unwrap())
        .collect();
    assert_eq!(ordinals, expected);
    let ids: Vec<String> = chunks.iter().map(|chunk| chunk.id.clone()).collect();
    let expected: Vec<String> = ordinals
        .iter()
        .map(|ordinal| format!("doc#{ordinal}"))
        .collect();
    assert_eq!(ids, expected);
}

#[test]
fn overlong_word_is_cut_at_the_character_limit() {
    let word = "x".repeat(MAX_CHUNK_CHARS * 2 + 3);
    let chunks = chunk_document(&document(&format!("a {word} b")));
    let sizes: Vec<usize> = chunks
        .iter()
        .map(|chunk| chunk.text.chars().count())
        .collect();
    assert_eq!(sizes, vec![1, MAX_CHUNK_CHARS, MAX_CHUNK_CHARS, 5]);
    assert_eq!(chunks[0].text, "a");
    assert_eq!(chunks[3].text, "xxx b");
}

#[test]
fn multibyte_offsets_count_characters_not_bytes() {
    let text = "日本語のテキスト。二番目の文です。";
    let chunks = chunk_with_limit(&document(text), 12);
    let texts: Vec<&str> = chunks.iter().map(|chunk| chunk.text.as_str()).collect();
    assert_eq!(texts, ["日本語のテキスト。", "二番目の文です。"]);
    assert_eq!(chunks[1].char_start, 9);
    assert_eq!(chunks[1].char_end, 17);
}

#[test]
fn line_breaks_and_cjk_full_stops_end_sentences() {
    let text = "First line\nSecond line\n\nThird。Fourth";
    let texts: Vec<String> = chunk_with_limit(&document(text), 12)
        .into_iter()
        .map(|chunk| chunk.text)
        .collect();
    assert_eq!(texts, ["First line", "Second line", "Third。Fourth"]);
}

#[test]
fn adjacent_sentences_pack_up_to_the_limit() {
    let text = "One two three. Four five six. Seven eight.";
    let texts: Vec<String> = chunk_with_limit(&document(text), 27)
        .into_iter()
        .map(|chunk| chunk.text)
        .collect();
    // 14 + 1 + 14 = 29 > 27: the first two sentences do not fit on one line.
    assert_eq!(texts, ["One two three.", "Four five six. Seven eight."]);
}

#[test]
fn validate_document_enforces_the_ingest_bounds() {
    assert_eq!(validate_document(&document("text")), Ok(()));
    let bad = |id: &str, source: &str, text: &str| Document {
        id: id.to_owned(),
        source: source.to_owned(),
        text: text.to_owned(),
    };
    let code = |document: &Document| validate_document(document).unwrap_err().code();
    assert_eq!(code(&bad("", "mem://a", "text")), "rag_invalid_document");
    assert_eq!(code(&bad("a#b", "mem://a", "text")), "rag_invalid_document");
    assert_eq!(code(&bad(" a", "mem://a", "text")), "rag_invalid_document");
    assert_eq!(
        code(&bad(&"a".repeat(129), "mem://a", "text")),
        "rag_invalid_document"
    );
    assert_eq!(code(&bad("a", "", "text")), "rag_invalid_document");
    assert_eq!(code(&bad("a", "mem://a\n", "text")), "rag_invalid_document");
    assert_eq!(code(&bad("a", "mem://a", " \n\t")), "rag_invalid_document");
}
