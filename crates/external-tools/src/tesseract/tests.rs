use super::*;

/// Per-test scratch directory (unique per test tag and process).
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-tesseract-probe-{}-{tag}",
            std::process::id()
        ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

/// Write an executable fake tool and return its path.
#[cfg(unix)]
fn write_fake(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = scratch_dir(tag).join("tesseract");
    std::fs::write(&path, script).expect("fake tool script");
    let mut perms = std::fs::metadata(&path).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).expect("chmod");
    path
}

/// A fake `tesseract` answering the two discovery probes.
#[cfg(unix)]
const FAKE_TESSERACT: &str = "#!/bin/sh
case \"$1\" in
  --version) echo 'tesseract 5.3.0'; echo ' leptonica-1.83.1' ;;
  --list-langs) echo 'List of available languages (3):'; echo 'osd'; echo 'chi_sim'; echo 'eng' ;;
  *) exit 9 ;;
esac
";

/// A fake whose `--version` line carries no version.
#[cfg(unix)]
const GARBAGE_TESSERACT: &str = "#!/bin/sh\necho 'not tesseract at all'\n";

/// A fake with the orientation model only: installed, but it cannot OCR.
#[cfg(unix)]
const OSD_ONLY_TESSERACT: &str = "#!/bin/sh
case \"$1\" in
  --version) echo 'tesseract v5.5.0' ;;
  --list-langs) echo 'List of available languages (1):'; echo 'osd' ;;
esac
";

/// The `tsv` header line, shared by the sample stream and the error cases.
const HEADER: &str = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n";

/// TSV shaped like Tesseract's `tsv` output: hierarchy rows (levels 1-4,
/// eleven columns, confidence -1) and word rows (level 5).
const SAMPLE_TSV: &str = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
1\t1\t0\t0\t0\t0\t0\t0\t0\t0\t-1\n\
2\t1\t1\t0\t0\t0\t10\t20\t200\t40\t-1\n\
3\t1\t1\t1\t0\t0\t10\t20\t200\t40\t-1\n\
4\t1\t1\t1\t1\t0\t10\t20\t200\t18\t-1\n\
5\t1\t1\t1\t1\t1\t10\t20\t40\t18\t96.500000\tHello\n\
5\t1\t1\t1\t1\t2\t55\t20\t50\t18\t95.125000\twide\tworld\n\
5\t1\t1\t1\t2\t1\t10\t42\t35\t18\t88\tsecond\n\
5\t1\t1\t1\t2\t2\t50\t42\t30\t18\t-1\t\n\
5\t2\t1\t1\t1\t1\t10\t20\t40\t18\t50\tother\n";

#[test]
fn parses_version_and_language_list() {
    assert_eq!(
        parse_version("tesseract 5.3.0\n leptonica-1.83.1\n"),
        Some("5.3.0".to_owned())
    );
    assert_eq!(
        parse_version("tesseract v5.3.0.20221214\n"),
        Some("5.3.0.20221214".to_owned())
    );
    assert_eq!(
        parse_version("tesseract-gdi v5.5.0\n"),
        Some("5.5.0".to_owned())
    );
    for output in ["", "not tesseract at all", "tesseract unknown"] {
        assert_eq!(parse_version(output), None, "{output:?}");
    }
    assert_eq!(
        parse_languages("List of available languages (3):\nosd\nchi_sim\neng\n"),
        ["chi_sim", "eng", "osd"]
    );
    // Without the header line nothing is claimed, whatever follows.
    assert_eq!(
        parse_languages("Error opening data directory\neng").len(),
        0
    );
}

#[cfg(unix)]
#[test]
fn probe_reports_version_languages_and_the_ocr_capability() {
    let binary = write_fake("probe-ok", FAKE_TESSERACT);
    let status = status(&binary, Duration::from_secs(5));
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.id, ToolId::Tesseract);
    assert_eq!(status.version.as_deref(), Some("5.3.0"));
    assert_eq!(status.capabilities.first(), Some(&Capability::Ocr));
    assert_eq!(languages(&status), ["chi_sim", "eng", "osd"]);
}

#[cfg(unix)]
#[test]
fn probe_fails_honestly() {
    let missing = scratch_dir("probe-missing").join("tesseract");
    assert_eq!(
        probe(&missing, Duration::from_secs(5)),
        Err(Unavailable::NotInstalled)
    );

    let garbage = write_fake("probe-garbage", GARBAGE_TESSERACT);
    assert_eq!(
        status(&garbage, Duration::from_secs(5)).unavailable,
        Some(Unavailable::ProbeFailed(format!(
            "{}: no Tesseract version in probe output",
            garbage.display()
        )))
    );

    let osd_only = write_fake("probe-osd", OSD_ONLY_TESSERACT);
    assert_eq!(
        status(&osd_only, Duration::from_secs(5)).unavailable,
        Some(Unavailable::ProbeFailed(
            "no traineddata language is installed".to_owned()
        ))
    );
}

#[test]
fn language_hint_is_validated_into_tesseract_codes() {
    assert_eq!(parse_language(None), Ok(vec!["eng".to_owned()]));
    assert_eq!(
        parse_language(Some("deu+eng+deu")),
        Ok(vec!["deu".to_owned(), "eng".to_owned()])
    );
    assert_eq!(
        parse_language(Some("chi_sim")),
        Ok(vec!["chi_sim".to_owned()])
    );
    for hint in [
        "",
        "en",
        "ENG",
        "../eng",
        "eng/",
        "eng+",
        "a+b+c+d+e+f+g+h+i",
        "eng deu",
    ] {
        assert_eq!(
            parse_language(Some(hint)),
            Err(TesseractError::InvalidLanguage(hint.to_owned())),
            "{hint:?}"
        );
    }
}

#[test]
fn page_args_and_thread_env_are_explicit() {
    let languages = ["eng".to_owned(), "deu".to_owned()];
    assert_eq!(
        page_args(&languages),
        ["page.png", "stdout", "-l", "eng+deu", "--psm", "3", "tsv"]
    );
    assert_eq!(
        thread_env(4),
        [
            ("OMP_THREAD_LIMIT".to_owned(), "4".to_owned()),
            ("OMP_NUM_THREADS".to_owned(), "4".to_owned())
        ]
    );
    // A zero cap would disable OpenMP entirely; the smallest cap is one thread.
    assert_eq!(thread_env(0), thread_env(1));
}

#[test]
#[allow(clippy::float_cmp)] // exact TSV parser output; the values are literals, not arithmetic
fn parses_tsv_words_lines_and_confidence() {
    let page = parse_tsv(SAMPLE_TSV).expect("sample TSV parses");
    // Words of one text line join with a space; lines with a newline.
    assert_eq!(page.text, "Hello wide\tworld\nsecond\nother");
    assert_eq!(page.words.len(), 4);
    assert_eq!(page.words[0].bbox, [10.0, 20.0, 50.0, 38.0]);
    assert_eq!(page.words[0].confidence, 96.5_f32 / 100.0);
    assert_eq!(page.words[1].text, "wide\tworld");
    assert_eq!(page.words[1].bbox, [55.0, 20.0, 105.0, 38.0]);
    assert_eq!(page.words[2].confidence, 88.0_f32 / 100.0);
    assert_eq!(page.words[3].bbox, [10.0, 20.0, 50.0, 38.0]);
    // No word rows: the honest empty page, never an error.
    assert_eq!(parse_tsv("").expect("empty stream"), TsvPage::default());
    assert_eq!(
        parse_tsv("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n").expect("header only"),
        TsvPage::default()
    );
}

#[test]
fn malformed_tsv_is_a_named_error() {
    assert_eq!(
        parse_tsv("5\t1\t1\n"),
        Err(TesseractError::MalformedTsv {
            line: 1,
            reason: "fewer than 11 columns",
        })
    );
    assert_eq!(
        parse_tsv("x\t1\t1\t1\t1\t1\t0\t0\t1\t1\t-1\n"),
        Err(TesseractError::MalformedTsv {
            line: 1,
            reason: "non-numeric level or confidence",
        })
    );
    assert_eq!(
        parse_tsv(&format!(
            "{HEADER}5\t1\t1\t1\t1\t1\t-3\t0\t1\t1\t90\tword\n"
        )),
        Err(TesseractError::MalformedTsv {
            line: 2,
            reason: "negative or non-finite box",
        })
    );
}

#[test]
fn traineddata_identity_tracks_file_content_not_request_order() {
    let dir = scratch_dir("identity");
    let eng = dir.join("eng.traineddata");
    std::fs::write(&eng, b"english-v1").expect("eng traineddata");
    std::fs::write(dir.join("deu.traineddata"), b"german-v1").expect("deu traineddata");
    let languages = ["eng".to_owned(), "deu".to_owned()];
    let first = traineddata_identity(&dir, &languages);
    assert_eq!(first.as_deref().map(str::len), Some(64));
    // Request order never changes the identity...
    assert_eq!(
        traineddata_identity(&dir, &["deu".to_owned(), "eng".to_owned()]),
        first
    );
    // ...but a replaced model file does.
    std::fs::write(&eng, b"english-v2").expect("replaced eng traineddata");
    assert_ne!(traineddata_identity(&dir, &languages), first);
    // A language without a readable traineddata file leaves it unknown.
    assert_eq!(traineddata_identity(&dir, &["fra".to_owned()]), None);
    assert_eq!(
        traineddata_identity(&dir, &["eng".to_owned(), "fra".to_owned()]),
        None
    );
}

#[test]
fn tessdata_dir_prefers_the_configured_location() {
    let dir = scratch_dir("tessdata");
    std::fs::write(dir.join("eng.traineddata"), b"weights").expect("traineddata");
    // The configured directory wins over the environment and the defaults.
    assert_eq!(resolve_tessdata_dir(Some(&dir)), Some(dir.clone()));
    // A configured parent name resolves to its `tessdata` child.
    let parent = dir.join("prefix");
    let child = parent.join("tessdata");
    std::fs::create_dir_all(&child).expect("tessdata child");
    std::fs::write(child.join("eng.traineddata"), b"weights").expect("traineddata");
    assert_eq!(resolve_tessdata_dir(Some(&parent)), Some(child));
}
