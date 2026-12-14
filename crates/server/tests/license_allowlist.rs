//! Fixture licence allowlist + per-fixture licence record contract
//! (TASK-fixture-license-allowlist).
//!
//! Pure functions + checked-in fixture records only: no network, no temp
//! paths, no shared mutable state. The allowlist ships PRESENT BUT EMPTY —
//! the corpus does not exist yet (OD-16), so no admitted source is invented
//! here; the code handles the empty case (an empty list admits nothing).
//!
//! The new module is reached by `#[path]`, not by a `mod` declaration in a
//! shared file: `catalog.rs` / `main.rs` / `routes.rs` are not touched by
//! this lane.

#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/license_allowlist.rs"]
mod license_allowlist;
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

use catalog::license_gate::{LicenseRefusal, check};
use license_allowlist::{FixtureLicenseRecord, LicenseAllowlist};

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
