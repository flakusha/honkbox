//! Fixture licence allowlist + per-fixture licence record contract
//! (TASK-fixture-license-allowlist).
//!
//! Pure functions + checked-in fixture records only: no network, no temp
//! paths, no shared mutable state. The allowlist ships PRESENT BUT EMPTY —
//! the corpus does not exist yet (OD-16), so no admitted source is invented
//! here; the code handles the empty case (an empty list admits nothing).
//!
//! The allowlist module is declared by `catalog.rs` (included here by
//! `#[path]`), so it is compiled once, through the catalog module, which
//! declares it next to `mod licenses;` and consults it during the catalog scan.

#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
// Only the three resolved license knobs are in scope; config parsing and GC
// constants have their own tests and would pull unrelated server modules here.
#[allow(dead_code)]
mod config {
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Config {
        pub territory: String,
        pub commercial: bool,
        pub enforce: bool,
    }

    impl Default for Config {
        fn default() -> Self {
            Self {
                territory: "unknown".to_owned(),
                commercial: true,
                enforce: true,
            }
        }
    }
}

use std::path::{Path, PathBuf};

use catalog::license_allowlist::{FixtureLicenseRecord, LicenseAllowlist};
use catalog::license_gate::{LicenseRefusal, check};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/licenses")
}

fn enforcing() -> config::Config {
    config::Config {
        territory: "unknown".to_owned(),
        commercial: true,
        enforce: true,
    }
}

#[test]
fn allowlist_file_exists_and_admits_nothing() {
    let allowlist = LicenseAllowlist::load(&fixtures_dir().join("allowlist.json"))
        .expect("allowlist file exists and parses");
    // OD-16 is open: the admitted source list is present but empty, and an
    // empty list must admit nothing (fail closed).
    assert!(
        allowlist.admitted_license_ids.is_empty(),
        "no admitted licence id may be invented before OD-16 is answered"
    );
    assert!(
        !allowlist.is_admitted("cc-by-nc-4.0"),
        "an empty allowlist admits nothing"
    );
    // Poly Haven's API ToS is a USE constraint, recorded apart from any
    // licence id.
    assert!(
        allowlist
            .use_constraints
            .iter()
            .any(|constraint| constraint.source.contains("Poly Haven")),
        "use constraints are recorded separately from licences"
    );
}

#[test]
fn every_fixture_record_carries_source_license_and_attribution() {
    let dir = fixtures_dir();
    let mut records = 0usize;
    for entry in std::fs::read_dir(&dir).expect("fixtures dir is readable") {
        let path = entry.expect("dir entry").path();
        if path.file_name().and_then(|name| name.to_str()) == Some("allowlist.json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .expect("fixture file stem");
        let record = FixtureLicenseRecord::load(&dir, stem).expect("fixture record parses");
        assert!(
            !record.source_url.trim().is_empty(),
            "fixture {stem}: source url is required"
        );
        assert!(
            !record.license_id.trim().is_empty(),
            "fixture {stem}: licence id is required"
        );
        assert!(
            !record.attribution.trim().is_empty(),
            "fixture {stem}: attribution is required"
        );
        records += 1;
    }
    assert!(records > 0, "at least one fixture record ships");
}

#[test]
fn nc_fixture_is_refused_by_the_existing_gate() {
    let record = FixtureLicenseRecord::load(&fixtures_dir(), "nc-research-only")
        .expect("NC fixture record parses");
    let refusal = check(
        "fixture/nc-research-only",
        Some(record.to_license_record()),
        &enforcing(),
    )
    .expect_err("an NC fixture is refused");
    assert_eq!(refusal.code(), "model_license_non_commercial");
    assert!(matches!(refusal, LicenseRefusal::NonCommercial { .. }));
}

#[test]
fn catalog_scan_consults_the_allowlist() {
    let snapshot = honkbox_api_types::ModelCatalog {
        object: "list".to_owned(),
        data: Vec::new(),
    };
    let empty = LicenseAllowlist::load(&fixtures_dir().join("allowlist.json"))
        .expect("allowlist file exists and parses");
    // Fail closed: nothing is admitted, so no catalog row is scanned in.
    assert!(
        catalog::build_with_allowlist(&snapshot, None, Some(&empty))
            .data
            .is_empty(),
        "an empty allowlist admits no catalog entry"
    );
    // One admitted licence id keeps exactly the rows that carry it.
    let admitted = catalog::manifest()
        .iter()
        .find(|row| row.license == "apache-2.0")
        .expect("the manifest has an apache-2.0 row")
        .license
        .clone();
    let allowlist = LicenseAllowlist {
        admitted_license_ids: vec![admitted.clone()],
        use_constraints: Vec::new(),
    };
    let list = catalog::build_with_allowlist(&snapshot, None, Some(&allowlist));
    assert!(!list.data.is_empty(), "the admitted licence keeps its rows");
    assert!(
        list.data.iter().all(|entry| entry.license == admitted),
        "only admitted licences are listed"
    );
    // No allowlist: the scan is exactly the plain build.
    assert_eq!(
        catalog::build_with_allowlist(&snapshot, None, None),
        catalog::build(&snapshot, None)
    );
}
