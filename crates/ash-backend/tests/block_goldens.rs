//! Block-level goldens for the ash reduced `UNet` (TASK-ash-block-level-goldens).
//!
//! `tests/fixtures/block-goldens.txt` pins, per growth level of the real block
//! plan, the synthetic inputs and the SHA-256 of every planned block output of
//! the CPU stub graph. The gate walks landed levels and goldens in lockstep
//! and fails closed: a landed level without a golden, a golden for an
//! unlanded level, a planned block without a golden entry, or a diverging
//! block (the first one, by name) all fail the test.
//!
//! `ASH_DUMP_BLOCK_HASHES=<path>` writes the candidate golden for
//! bless-then-read; the checked-in file's SHA-256 is [`GOLDEN_SHA256`].
//! Everything here is CPU-only and synthetic: no checkpoint download, network
//! or repository artifact beyond the golden. The real graph on a device is
//! `#[ignore]`.

#[cfg(feature = "ash-sd")]
#[path = "block_goldens/checkpoint.rs"]
mod checkpoint;
#[path = "block_goldens/harness.rs"]
mod harness;
#[cfg(feature = "ash-sd")]
#[path = "block_goldens/reduced.rs"]
mod reduced;
#[path = "block_goldens/stub.rs"]
mod stub;

use harness::BlockGoldens;
#[cfg(feature = "ash-sd")]
use harness::BlockTrace;
#[cfg(feature = "ash-sd")]
use std::path::PathBuf;

/// The checked-in golden: one section per landed growth level.
const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/block-goldens.txt"
);

/// SHA-256 of [`GOLDEN`]. Updated only after regenerating the candidate with
/// [`DUMP_ENV`], reading its diff and copying it over the golden.
const GOLDEN_SHA256: &str = "d64193680cef9f1a7d93bd7d602383a22db6620713c9860d72107e387f26c871";

/// Set to a file path to write the candidate golden (bless-then-read).
const DUMP_ENV: &str = "ASH_DUMP_BLOCK_HASHES";

/// The checked-in golden, verified against its recorded digest and parsed.
fn load_goldens() -> BlockGoldens {
    let bytes =
        std::fs::read(GOLDEN).unwrap_or_else(|error| panic!("cannot read {GOLDEN}: {error}"));
    let actual = harness::bytes_hash(&bytes);
    assert_eq!(
        actual, GOLDEN_SHA256,
        "{GOLDEN} is not the recorded artifact (sha256 {actual}); regenerate it with \
         {DUMP_ENV}=<path>, read the diff, copy the candidate and update GOLDEN_SHA256"
    );
    let text = std::str::from_utf8(&bytes).expect("golden file is UTF-8");
    BlockGoldens::parse(text).unwrap_or_else(|error| panic!("{GOLDEN}: {error}"))
}

/// Where [`DUMP_ENV`] asks for the candidate, if set.
#[cfg(feature = "ash-sd")]
fn dump_path() -> Option<PathBuf> {
    std::env::var_os(DUMP_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Write the candidate golden when [`DUMP_ENV`] is set.
#[cfg(feature = "ash-sd")]
fn dump_candidate(traces: &[(&str, BlockTrace)]) {
    if let Some(path) = dump_path() {
        std::fs::write(&path, harness::candidate(traces))
            .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
        eprintln!("wrote the candidate block golden to {}", path.display());
    }
}

/// The only artifact any test reads is the golden, and it is the recorded one.
#[test]
fn golden_file_is_the_recorded_artifact() {
    assert!(
        !load_goldens().levels.is_empty(),
        "the golden has at least one level"
    );
}
