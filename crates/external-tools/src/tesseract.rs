//! Bounded `Tesseract` discovery and the pure OCR-engine contract
//! (`TASK-ocr-tesseract-cli-engine`).
//!
//! `Tesseract` stays an operator-provisioned process boundary: honkbox
//! never links the C++ engine, never installs it, and never fetches
//! traineddata. Discovery runs `--version` and `--list-langs` only — it
//! never OCRs. The OCR runs themselves are supervised external processes in
//! the server (`TASK-process-supervisor`); this module is the discovery
//! half plus everything pure the job needs: the language vocabulary, the
//! explicit per-page argv, the TSV parser and the traineddata identity the
//! OCR cache key carries.

use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::{Capability, Status, ToolId, Unavailable, run_tool, status_from_probe};

/// Stable engine id reported in OCR results and job bundles.
pub const ENGINE_ID: &str = "tesseract-cli";

/// Cache-key engine token. The canonical OCR key builder tags the in-process
/// engine `"ocrs"`; this token can never collide with it.
pub const CACHE_ENGINE: &str = "tesseract";

/// `tesseract` resolved on `PATH` when the operator configures no path.
pub const DEFAULT_BINARY: &str = "tesseract";

/// Tesseract's own traineddata-directory override, honored second.
pub const TESSDATA_PREFIX_ENV: &str = "TESSDATA_PREFIX";

/// Prefix of the per-language capability details (`lang:eng`,
/// `lang:chi_sim`): the installed traineddata vocabulary, reported through
/// the same `Detail` channel as the renderer contract.
pub const LANGUAGE_DETAIL_PREFIX: &str = "lang:";

/// Language used when a request carries no language hint.
pub const DEFAULT_LANGUAGE: &str = "eng";

/// Largest number of languages one page is recognized in (`-l a+b+c`).
pub const MAX_LANGUAGES: usize = 8;

/// Page file name inside the per-job work dir (the first argv element).
pub const PAGE_FILE: &str = "page.png";

/// Page-segmentation mode honkbox runs (`3` = fully automatic, with OSD).
pub const PAGE_SEGMENTATION_MODE: &str = "3";

/// Script-only models: valid `-l` values that recognize no text. They are
/// reported as installed languages but never prove the `ocr` capability.
const SCRIPT_ONLY: [&str; 2] = ["osd", "equ"];

/// Conventional tessdata directories, checked in order when neither the
/// operator nor `TESSDATA_PREFIX` names one (Linux distributions and
/// Homebrew). Each must already hold a `*.traineddata` to count.
const DEFAULT_TESSDATA_DIRS: [&str; 7] = [
    "/usr/share/tessdata",
    "/usr/share/tesseract-ocr/5/tessdata",
    "/usr/share/tesseract-ocr/4.00/tessdata",
    "/usr/share/tesseract/5/tessdata",
    "/usr/share/tesseract/4/tessdata",
    "/usr/local/share/tessdata",
    "/opt/homebrew/share/tessdata",
];

/// One recognized word: pixel bbox, text and confidence.
#[derive(Debug, Clone, PartialEq)]
pub struct TsvWord {
    /// `[x_min, y_min, x_max, y_max]` in page pixels.
    pub bbox: [f32; 4],
    /// The word as recognized.
    pub text: String,
    /// Tesseract's word confidence in `0.0..=1.0` (`conf / 100`).
    pub confidence: f32,
}

/// One page of TSV output: the located words and the full text (one line
/// per recognized text line, words joined with a space).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TsvPage {
    /// Full page text in reading order.
    pub text: String,
    /// Located words in reading order; empty when the page held no text.
    pub words: Vec<TsvWord>,
}

/// Why a `Tesseract` job input was refused (hand-rolled, no thiserror).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TesseractError {
    /// The language hint is not a `+`-joined list of Tesseract language
    /// codes.
    InvalidLanguage(String),
    /// The `tsv` stream is not Tesseract's TSV output.
    MalformedTsv {
        /// One-based line number of the offending row.
        line: usize,
        /// What is wrong with it.
        reason: &'static str,
    },
}

impl fmt::Display for TesseractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLanguage(hint) => write!(
                f,
                "language {hint:?} is not a +-joined list of Tesseract language codes"
            ),
            Self::MalformedTsv { line, reason } => {
                write!(f, "tesseract TSV line {line} is malformed: {reason}")
            }
        }
    }
}

impl std::error::Error for TesseractError {}

/// Parse the version token from `tesseract <version>` output (first line; a
/// leading `v` and a `-gdi` build suffix are tolerated).
#[must_use]
pub fn parse_version(output: &str) -> Option<String> {
    let first = output.lines().next()?.trim();
    let rest = first.strip_prefix("tesseract")?;
    rest.split_whitespace()
        .map(|token| token.strip_prefix('v').unwrap_or(token))
        .find(|token| {
            token.chars().next().is_some_and(|c| c.is_ascii_digit())
                && token
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        })
        .map(str::to_owned)
}

/// Parse the language list from `tesseract --list-langs` output: the
/// installed traineddata codes, sorted and deduplicated so the capability
/// order never depends on the tool's directory order.
#[must_use]
pub fn parse_languages(output: &str) -> Vec<String> {
    let mut languages: Vec<String> = output
        .lines()
        .skip_while(|line| !line.starts_with("List of available languages"))
        .skip(1)
        .map(str::trim)
        .filter(|line| is_language_code(line))
        .map(str::to_owned)
        .collect();
    languages.sort();
    languages.dedup();
    languages
}

/// A Tesseract language code: a lowercase letter, then at least two more
/// lowercase letters, digits or `_` (`eng`, `chi_sim`), at most 16 characters.
/// Never a path or a two-letter BCP-47 tag such as `en`.
fn is_language_code(code: &str) -> bool {
    let mut chars = code.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && (3..=16).contains(&code.len())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Validate a language hint into the `-l` vocabulary: `None` selects the
/// default language; otherwise `+`-joined Tesseract codes, deduplicated in
/// request order. Anything else — a path separator, a BCP-47 tag such as
/// `en`, an over-long list — is a named error, never passed to the engine.
pub fn parse_language(hint: Option<&str>) -> Result<Vec<String>, TesseractError> {
    let Some(hint) = hint else {
        return Ok(vec![DEFAULT_LANGUAGE.to_owned()]);
    };
    let mut languages: Vec<String> = Vec::new();
    for code in hint.trim().split('+') {
        if !is_language_code(code) {
            return Err(TesseractError::InvalidLanguage(hint.to_owned()));
        }
        if !languages.iter().any(|seen| seen == code) {
            languages.push(code.to_owned());
        }
    }
    if languages.len() > MAX_LANGUAGES {
        return Err(TesseractError::InvalidLanguage(hint.to_owned()));
    }
    Ok(languages)
}

/// The explicit per-page argv: `<page> stdout -l <langs> --psm 3 tsv`. The
/// TSV lands on stdout; the binary is the supervisor's program, never an
/// argument, and the page file name is relative to the per-job work dir.
#[must_use]
pub fn page_args(languages: &[String]) -> Vec<String> {
    vec![
        PAGE_FILE.to_owned(),
        "stdout".to_owned(),
        "-l".to_owned(),
        languages.join("+"),
        "--psm".to_owned(),
        PAGE_SEGMENTATION_MODE.to_owned(),
        "tsv".to_owned(),
    ]
}

/// The thread cap for one page, as explicit environment: Tesseract reads
/// its OpenMP thread budget from the environment, not from a flag.
#[must_use]
pub fn thread_env(threads: u32) -> Vec<(String, String)> {
    let threads = threads.max(1).to_string();
    vec![
        ("OMP_THREAD_LIMIT".to_owned(), threads.clone()),
        ("OMP_NUM_THREADS".to_owned(), threads),
    ]
}

type WordKey<'a> = (&'a str, &'a str, &'a str, &'a str);

/// Parse Tesseract's TSV output. Level-5 rows are words: they keep their
/// boxes, text and confidence; consecutive words of one text line are
/// joined with a space and lines with a newline, in the engine's reading
/// order. Levels 1-4 only describe the page/block/paragraph/line hierarchy.
/// A page without words is the honest empty page, not an error.
pub fn parse_tsv(tsv: &str) -> Result<TsvPage, TesseractError> {
    let mut page = TsvPage::default();
    let mut lines: Vec<String> = Vec::new();
    // The hierarchy key of the open text line, and where its text lives.
    let mut open: Option<(WordKey<'_>, usize)> = None;
    for (number, raw) in tsv.lines().enumerate() {
        if raw.is_empty() || raw.starts_with("level\t") {
            continue;
        }
        let malformed = |reason: &'static str| TesseractError::MalformedTsv {
            line: number + 1,
            reason,
        };
        let fields: Vec<&str> = raw.split('\t').collect();
        if fields.len() < 11 {
            return Err(malformed("fewer than 11 columns"));
        }
        let (Ok(level), Ok(confidence)) = (fields[0].parse::<u32>(), fields[10].parse::<f32>())
        else {
            return Err(malformed("non-numeric level or confidence"));
        };
        if !(1..=5).contains(&level) || !confidence.is_finite() {
            return Err(malformed("level outside 1..=5 or non-finite confidence"));
        }
        if level != 5 || confidence < 0.0 {
            continue;
        }
        let text = fields[11..].join("\t");
        if text.is_empty() {
            continue;
        }
        let (Ok(left), Ok(top), Ok(width), Ok(height)) = (
            fields[6].parse::<f32>(),
            fields[7].parse::<f32>(),
            fields[8].parse::<f32>(),
            fields[9].parse::<f32>(),
        ) else {
            return Err(malformed("non-numeric box"));
        };
        if [left, top, width, height]
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(malformed("negative or non-finite box"));
        }
        let key = (fields[1], fields[2], fields[3], fields[4]);
        match open {
            Some((current, index)) if current == key => {
                let line = &mut lines[index];
                line.push(' ');
                line.push_str(&text);
            }
            _ => {
                lines.push(text.clone());
                open = Some((key, lines.len() - 1));
            }
        }
        page.words.push(TsvWord {
            bbox: [left, top, left + width, top + height],
            text,
            confidence: (confidence / 100.0).clamp(0.0, 1.0),
        });
    }
    page.text = lines.join("\n");
    Ok(page)
}

/// Probe `Tesseract`: the version first, then the installed languages.
pub fn probe(binary: &Path, timeout: Duration) -> Result<(String, Vec<String>), Unavailable> {
    let stdout = run_tool(binary, &["--version"], timeout)?;
    let version = parse_version(&stdout).ok_or_else(|| {
        Unavailable::ProbeFailed(format!(
            "{}: no Tesseract version in probe output",
            binary.display()
        ))
    })?;
    let listed = run_tool(binary, &["--list-langs"], timeout)?;
    let languages = parse_languages(&listed);
    if !languages
        .iter()
        .any(|language| !SCRIPT_ONLY.contains(&language.as_str()))
    {
        return Err(Unavailable::ProbeFailed(
            "no traineddata language is installed".to_owned(),
        ));
    }
    Ok((version, languages))
}

/// 501-ready status: absent, broken, or available with its version, the
/// `ocr` capability and one `lang:<code>` detail per installed language.
#[must_use]
pub fn status(binary: &Path, timeout: Duration) -> Status {
    status_from_probe(
        ToolId::Tesseract,
        probe(binary, timeout).map(|(version, languages)| {
            let mut capabilities = Vec::with_capacity(1 + languages.len());
            capabilities.push(Capability::Ocr);
            capabilities.extend(languages.iter().map(|language| {
                Capability::detail(&format!("{LANGUAGE_DETAIL_PREFIX}{language}"))
            }));
            (version, capabilities)
        }),
    )
}

/// The installed languages a probed status recorded (`lang:` details).
#[must_use]
pub fn languages(status: &Status) -> Vec<String> {
    status
        .capabilities
        .iter()
        .filter_map(|capability| match capability {
            Capability::Detail(detail) => detail.strip_prefix(LANGUAGE_DETAIL_PREFIX),
            _ => None,
        })
        .map(str::to_owned)
        .collect()
}

/// Where the traineddata lives: the operator-configured directory, then
/// `TESSDATA_PREFIX` (Tesseract's own override), then conventional system
/// locations. A candidate that names the parent (`…/share`) resolves to its
/// `tessdata` child. `None` when no candidate holds a `*.traineddata`.
#[must_use]
pub fn resolve_tessdata_dir(configured: Option<&Path>) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = configured.map(Path::to_path_buf).into_iter().collect();
    if let Some(prefix) = std::env::var_os(TESSDATA_PREFIX_ENV)
        && !prefix.is_empty()
    {
        candidates.push(PathBuf::from(prefix));
    }
    candidates.extend(DEFAULT_TESSDATA_DIRS.iter().map(PathBuf::from));
    candidates
        .into_iter()
        .flat_map(|dir| [dir.join("tessdata"), dir])
        .find(|dir| has_traineddata(dir))
}

/// Whether the directory exists and holds at least one `*.traineddata`.
fn has_traineddata(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|ext| ext == "traineddata")
        })
    })
}

/// The stable identity of the requested languages' traineddata: sha256
/// over `lang\0sha256(<lang>.traineddata)\0` records in sorted language
/// order, so any replaced model file changes the identity and thereby the
/// OCR cache key. `None` when any file cannot be read — the caller must
/// then refuse to cache, never guess.
#[must_use]
pub fn traineddata_identity(dir: &Path, languages: &[String]) -> Option<String> {
    let mut ordered = languages.to_vec();
    ordered.sort();
    let mut aggregate = Sha256::new();
    for language in ordered {
        let bytes = std::fs::read(dir.join(format!("{language}.traineddata"))).ok()?;
        aggregate.update(language.as_bytes());
        aggregate.update([0]);
        aggregate.update(Sha256::digest(&bytes));
        aggregate.update([0]);
    }
    Some(sha256_hex(&aggregate.finalize()))
}

/// Lowercase hex of a sha256 digest.
fn sha256_hex(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
#[path = "tesseract/tests.rs"]
mod tests;
